import csv

import pytest


def write_manifest(tmp_path, rows, header=("image_id", "label", "split")):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


VALID_ROWS = [("001", "0", "train"), ("002", "2", "val"), ("003", "4", "test")]


def test_reads_labels_without_losing_leading_zero_ids(tmp_path):
    from src.data.splits import read_manifest

    samples = read_manifest(write_manifest(tmp_path, VALID_ROWS))
    assert [(s.image_id, s.label, s.split) for s in samples] == [
        ("001", 0, "train"),
        ("002", 2, "val"),
        ("003", 4, "test"),
    ]


@pytest.mark.parametrize("split", ["train", "val"])
def test_rejects_repeated_ids_within_or_across_partitions(tmp_path, split):
    from src.data.splits import read_manifest

    path = write_manifest(tmp_path, VALID_ROWS + [("001", "0", split)])
    with pytest.raises(ValueError, match="Duplicate image_id"):
        read_manifest(path)


@pytest.mark.parametrize(
    "row",
    [
        ("bad", "5", "train"),
        ("bad", "-1", "train"),
        ("bad", "1.5", "train"),
        ("bad", "", "train"),
        ("bad", "0", "validation"),
        ("", "0", "train"),
        ("../escape", "0", "train"),
        ("nested/image", "0", "train"),
        ("nested\\image", "0", "train"),
        ("bad", "0"),
        ("bad", "0", "train", "extra"),
    ],
)
def test_rejects_invalid_manifest_rows(tmp_path, row):
    from src.data.splits import read_manifest

    with pytest.raises(ValueError):
        read_manifest(write_manifest(tmp_path, VALID_ROWS + [row]))


def test_rejects_missing_columns(tmp_path):
    from src.data.splits import read_manifest

    with pytest.raises(ValueError, match="columns"):
        read_manifest(write_manifest(tmp_path, [], header=("image_id", "label")))


@pytest.mark.parametrize("rows", [[], VALID_ROWS[:2]])
def test_rejects_empty_manifest_or_missing_partition(tmp_path, rows):
    from src.data.splits import read_manifest

    with pytest.raises(ValueError, match="partition"):
        read_manifest(write_manifest(tmp_path, rows))


def test_reads_optional_relative_image_paths(tmp_path):
    from src.data.splits import read_manifest

    rows = [(*row, f"colored_images/No_DR/{row[0]}.png") for row in VALID_ROWS]
    samples = read_manifest(
        write_manifest(tmp_path, rows, header=("image_id", "label", "split", "image_path"))
    )
    assert samples[0].image_path == "colored_images/No_DR/001.png"


@pytest.mark.parametrize(
    "image_path",
    ["../001.png", "/001.png", "a/../001.png", "C:/001.png", "a\\001.png", "", "a/other.png"],
)
def test_rejects_unsafe_or_mismatched_image_paths(tmp_path, image_path):
    from src.data.splits import read_manifest

    rows = [
        ("001", "0", "train", image_path),
        ("002", "2", "val", "002.png"),
        ("003", "4", "test", "003.png"),
    ]
    with pytest.raises(ValueError, match="image_path"):
        read_manifest(
            write_manifest(tmp_path, rows, header=("image_id", "label", "split", "image_path"))
        )
