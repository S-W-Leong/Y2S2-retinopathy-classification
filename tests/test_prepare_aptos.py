import csv
import random

import pytest
from PIL import Image

pytest.importorskip("imagehash", reason="Install the optional data dependency group")
pytest.importorskip("sklearn", reason="Install the optional data dependency group")
pytest.importorskip("skimage", reason="Install the optional data dependency group")


def make_source(tmp_path):
    root = tmp_path / "source"
    folder = root / "colored_images/No_DR"
    folder.mkdir(parents=True)
    pixels = random.Random(4).randbytes(32 * 32 * 3)
    image = Image.frombytes("RGB", (32, 32), pixels)
    image.save(folder / "first.png")
    (folder / "copy.png").write_bytes((folder / "first.png").read_bytes())
    image.save(folder / "reencoded.png", compress_level=0)
    image.putpixel((10, 10), (0, 0, 0))
    image.save(folder / "near.png")
    with (root / "train.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("id_code", "diagnosis"))
        writer.writerows([(name, 0) for name in ("first", "copy", "reencoded", "near")])
    return root


def test_audit_detects_byte_pixel_and_near_duplicate_components(tmp_path):
    from src.data.prepare_aptos import audit_source, duplicate_groups

    root = make_source(tmp_path)
    records = audit_source(root)
    by_id = {record["image_id"]: record for record in records}
    assert by_id["first"]["file_sha256"] == by_id["copy"]["file_sha256"]
    assert by_id["first"]["file_sha256"] != by_id["reencoded"]["file_sha256"]
    assert by_id["first"]["pixel_sha256"] == by_id["reencoded"]["pixel_sha256"]
    groups, pairs = duplicate_groups(records, image_root=root)
    assert len(set(groups.values())) == 1
    assert any(pair["kind"] == "byte_exact" for pair in pairs)
    assert any(pair["kind"] == "pixel_exact" for pair in pairs)
    assert any(pair["kind"] == "near_candidate" for pair in pairs)


def test_hash_collision_is_not_grouped_when_pixels_are_structurally_different(tmp_path):
    from src.data.prepare_aptos import audit_source, duplicate_groups

    root = make_source(tmp_path)
    folder = root / "colored_images/No_DR"
    Image.new("RGB", (32, 32), "black").save(folder / "first.png")
    Image.new("RGB", (32, 32), "white").save(folder / "near.png")
    records = [r for r in audit_source(root) if r["image_id"] in {"first", "near"}]
    groups, pairs = duplicate_groups(records, image_root=root)
    assert len(pairs) == 1
    assert pairs[0]["kind"] == "near_candidate"
    assert pairs[0]["grouped"] is False
    assert pairs[0]["ssim"] < 0.95
    assert groups["first"] != groups["near"]


@pytest.mark.parametrize(
    "problem", ["missing", "extra", "wrong_folder", "corrupt", "duplicate_id", "bad_label"]
)
def test_audit_refuses_inconsistent_source(tmp_path, problem):
    from src.data.prepare_aptos import audit_source

    root = make_source(tmp_path)
    first = root / "colored_images/No_DR/first.png"
    if problem == "missing":
        first.unlink()
    elif problem == "extra":
        (first.parent / "extra.png").write_bytes(first.read_bytes())
    elif problem == "wrong_folder":
        other = root / "colored_images/Mild/first.png"
        other.parent.mkdir()
        first.rename(other)
    elif problem == "corrupt":
        first.write_text("invalid")
    elif problem == "duplicate_id":
        with (root / "train.csv").open("a") as handle:
            handle.write("first,0\n")
    elif problem == "bad_label":
        path = root / "train.csv"
        path.write_text(path.read_text().replace("first,0", "first,5"))
    with pytest.raises(ValueError):
        audit_source(root)


def test_group_assignment_is_stratified_repeatable_and_keeps_links_together():
    from src.data.prepare_aptos import assign_splits

    records = [
        {"image_id": f"c{label}_{i:03}", "label": label} for label in range(5) for i in range(40)
    ]
    groups = {r["image_id"]: r["image_id"] for r in records}
    # Group images in pairs; 20 independent groups per class.
    for label in range(5):
        for i in range(0, 40, 2):
            groups[f"c{label}_{i + 1:03}"] = groups[f"c{label}_{i:03}"]
    result = assign_splits(records, groups, seed=42)
    assert result == assign_splits(list(reversed(records)), groups, seed=42)
    assert set(result) == {r["image_id"] for r in records}
    for label in range(5):
        counts = {
            s: sum(result[f"c{label}_{i:03}"] == s for i in range(40))
            for s in ("train", "val", "test")
        }
        assert counts == {"train": 28, "val": 6, "test": 6}
        for i in range(0, 40, 2):
            assert result[f"c{label}_{i:03}"] == result[f"c{label}_{i + 1:03}"]


def test_prepare_refuses_to_overwrite_an_existing_split_before_loading_inputs(tmp_path):
    from src.data.prepare_aptos import prepare

    path = tmp_path / "aptos_v1.csv"
    path.write_text("keep this established split")
    with pytest.raises(FileExistsError, match="overwrite"):
        prepare(tmp_path / "missing", tmp_path / "aptos_v1", tmp_path / "missing.json")
    assert path.read_text() == "keep this established split"


def test_prepare_rejects_a_label_csv_that_does_not_match_pinned_source(tmp_path):
    from src.data.prepare_aptos import prepare

    root = make_source(tmp_path)
    source = tmp_path / "source.json"
    source.write_text('{"labels_csv_sha256": "incorrect"}')
    with pytest.raises(ValueError, match="Label CSV"):
        prepare(root, tmp_path / "new_split", source)
    assert not (tmp_path / "new_split.csv").exists()
