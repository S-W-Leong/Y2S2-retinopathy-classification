"""Audit the pinned APTOS derivative and generate an immutable shared split.

Install the optional data dependency group before using this module.
"""

import argparse
import csv
import hashlib
import json
import platform
import re
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.metrics import structural_similarity
from sklearn.model_selection import StratifiedGroupKFold

from src.data.splits import SPLITS, read_manifest

LABEL_DIRECTORIES = {0: "No_DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferate_DR"}


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_source(root: Path, expected_size: tuple[int, int] | None = None) -> list[dict]:
    """Verify labels, image inventory and decoding; hash every labelled image."""
    root = Path(root)
    labels = {}
    with (root / "train.csv").open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id_code", "diagnosis"]:
            raise ValueError("Expected source CSV columns id_code,diagnosis")
        for row in reader:
            image_id = row.get("id_code", "")
            label = row.get("diagnosis")
            if (
                None in row
                or not re.fullmatch(r"[A-Za-z0-9_-]+", image_id)
                or label not in {"0", "1", "2", "3", "4"}
                or image_id in labels
            ):
                raise ValueError(f"Invalid or repeated source label at line {reader.line_num}")
            labels[image_id] = int(label)
    if not labels:
        raise ValueError("Source labels are empty")
    images = {}
    for path in sorted((root / "colored_images").rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {
            ".png",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
            ".bmp",
        }:
            continue
        if path.stem in images:
            raise ValueError(f"Repeated image filename stem: {path.stem}")
        images[path.stem] = path
    if set(images) != set(labels):
        raise ValueError(
            f"Source image/label mismatch: missing={sorted(set(labels) - set(images))[:5]}, "
            f"unlabelled={sorted(set(images) - set(labels))[:5]}"
        )
    records = []
    for image_id, label in sorted(labels.items()):
        path = images[image_id]
        expected = root / "colored_images" / LABEL_DIRECTORIES[label] / f"{image_id}.png"
        if path != expected:
            raise ValueError(f"Image path disagrees with label {label}: {path}")
        try:
            with Image.open(path) as image:
                source_mode = image.mode
                rgb = image.convert("RGB")
                if expected_size is not None and rgb.size != expected_size:
                    raise ValueError(f"Unexpected image size {rgb.size}: {path}")
                pixels = f"{rgb.width}x{rgb.height}:RGB:".encode() + rgb.tobytes()
                records.append(
                    {
                        "image_id": image_id,
                        "label": label,
                        "image_path": path.relative_to(root).as_posix(),
                        "file_sha256": sha256_file(path),
                        "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                        "phash": str(imagehash.phash(rgb, hash_size=8)),
                        "dhash": str(imagehash.dhash(rgb, hash_size=8)),
                        "width": rgb.width,
                        "height": rgb.height,
                        "source_mode": source_mode,
                    }
                )
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Cannot decode source image: {path}") from error
    return records


def duplicate_groups(
    records: list[dict],
    image_root: Path,
    phash_threshold: int = 4,
    dhash_threshold: int = 4,
    ssim_threshold: float = 0.95,
) -> tuple[dict[str, str], list[dict]]:
    """Group exact copies and hash candidates passing SSIM; retain rejected pairs."""
    if not 0 <= phash_threshold <= 64 or not 0 <= dhash_threshold <= 64:
        raise ValueError("Hash-distance thresholds must be between 0 and 64")
    if not 0 <= ssim_threshold <= 1:
        raise ValueError("ssim_threshold must be between 0 and 1")
    records = sorted(records, key=lambda row: row["image_id"])
    parents = {row["image_id"]: row["image_id"] for row in records}

    def find(image_id):
        while parents[image_id] != image_id:
            parents[image_id] = parents[parents[image_id]]
            image_id = parents[image_id]
        return image_id

    @lru_cache(maxsize=256)
    def grayscale(image_path):
        with Image.open(image_root / image_path) as image:
            return np.asarray(image.convert("L"))

    phashes = [int(row["phash"], 16) for row in records]
    dhashes = [int(row["dhash"], 16) for row in records]
    pairs = []
    for i, first in enumerate(records):
        for j in range(i + 1, len(records)):
            second = records[j]
            phash_distance = (phashes[i] ^ phashes[j]).bit_count()
            dhash_distance = (dhashes[i] ^ dhashes[j]).bit_count()
            if first["file_sha256"] == second["file_sha256"]:
                kind = "byte_exact"
                score = 1.0
            elif first["pixel_sha256"] == second["pixel_sha256"]:
                kind = "pixel_exact"
                score = 1.0
            elif phash_distance <= phash_threshold and dhash_distance <= dhash_threshold:
                kind = "near_candidate"
                score = float(
                    structural_similarity(
                        grayscale(first["image_path"]),
                        grayscale(second["image_path"]),
                        data_range=255,
                    )
                )
            else:
                continue
            grouped = kind != "near_candidate" or score >= ssim_threshold
            if grouped:
                left, right = find(first["image_id"]), find(second["image_id"])
                parents[max(left, right)] = min(left, right)
            pairs.append(
                {
                    "image_id_a": first["image_id"],
                    "image_id_b": second["image_id"],
                    "kind": kind,
                    "phash_distance": phash_distance,
                    "dhash_distance": dhash_distance,
                    "labels_conflict": first["label"] != second["label"],
                    "ssim": score,
                    "grouped": grouped,
                }
            )
    return {image_id: find(image_id) for image_id in parents}, pairs


def assign_splits(records: list[dict], groups: dict[str, str], seed: int = 42) -> dict[str, str]:
    """Use 20 stratified group folds: 14 train, 3 validation, 3 test (approximately)."""
    records = sorted(records, key=lambda row: row["image_id"])
    if len(set(groups.values())) < 20 or min(Counter(r["label"] for r in records).values()) < 20:
        raise ValueError("The 20-fold split requires >=20 groups and >=20 examples per class")
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    assignments = {}
    for fold, (_, indices) in enumerate(
        splitter.split(
            [[0]] * len(records),
            [r["label"] for r in records],
            groups=[groups[r["image_id"]] for r in records],
        )
    ):
        split = "train" if fold < 14 else "val" if fold < 17 else "test"
        for index in indices:
            assignments[records[index]["image_id"]] = split
    group_partitions = defaultdict(set)
    for image_id, split in assignments.items():
        group_partitions[groups[image_id]].add(split)
    if any(len(partitions) != 1 for partitions in group_partitions.values()):
        raise ValueError("A duplicate group crosses partitions")
    for split in SPLITS:
        if {r["label"] for r in records if assignments[r["image_id"]] == split} != set(range(5)):
            raise ValueError(f"Partition {split} does not contain every class")
    return assignments


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(
    root: Path,
    output_prefix: Path,
    source_config: Path,
    archive: Path | None = None,
    seed: int = 42,
    phash_threshold: int = 4,
    dhash_threshold: int = 4,
    ssim_threshold: float = 0.95,
) -> dict:
    """Write a new version only; fail rather than replace an established split."""
    paths = {
        name: Path(f"{output_prefix}{suffix}")
        for name, suffix in (
            ("manifest", ".csv"),
            ("audit", ".audit.csv"),
            ("pairs", ".duplicates.csv"),
            ("metadata", ".metadata.json"),
        )
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing split artifact: {path}")
    source = json.loads(source_config.read_text())
    if sha256_file(root / "train.csv") != source["labels_csv_sha256"]:
        raise ValueError("Label CSV does not match the pinned Kaggle source")
    if archive is not None and sha256_file(archive) != source["archive_sha256"]:
        raise ValueError("Archive does not match the pinned Kaggle source")
    records = audit_source(root, expected_size=(224, 224))
    if len(records) != source["image_count"]:
        raise ValueError("Image count does not match the pinned source")
    groups, pairs = duplicate_groups(
        records, root, phash_threshold, dhash_threshold, ssim_threshold
    )
    assignments = assign_splits(records, groups, seed)
    components = defaultdict(list)
    for record in records:
        components[groups[record["image_id"]]].append(record)
    metadata = {
        "schema_version": 1,
        "source": source,
        "archive_checksum_verified": archive is not None,
        "seed": seed,
        "target_proportions": {"train": 0.7, "val": 0.15, "test": 0.15},
        "method": "StratifiedGroupKFold(20, shuffle=True); folds 0:14 train, 14:17 val, 17:20 test",
        "hash_policy": {
            "phash_bits": 64,
            "dhash_bits": 64,
            "phash_threshold": phash_threshold,
            "dhash_threshold": dhash_threshold,
            "ssim_threshold": ssim_threshold,
            "ssim_policy": (
                "Pillow grayscale uint8; skimage SSIM, data_range=255, default 7x7 window"
            ),
            "near_rule": "both hash distances <= threshold AND SSIM >= threshold",
        },
        "class_counts": {
            split: {
                str(label): sum(
                    r["label"] == label and assignments[r["image_id"]] == split for r in records
                )
                for label in range(5)
            }
            for split in SPLITS
        },
        "split_counts": dict(Counter(assignments.values())),
        "duplicate_pairs_by_kind": dict(Counter(pair["kind"] for pair in pairs)),
        "grouped_pairs_by_kind": dict(Counter(pair["kind"] for pair in pairs if pair["grouped"])),
        "rejected_hash_candidates": sum(not pair["grouped"] for pair in pairs),
        "duplicate_groups": [
            {
                "group_id": group,
                "image_ids": [r["image_id"] for r in members],
                "labels": sorted({r["label"] for r in members}),
                "split": assignments[members[0]["image_id"]],
            }
            for group, members in sorted(components.items())
            if len(members) > 1
        ],
        "group_count": len(components),
        "cross_split_duplicate_links": 0,
        "policy": (
            "Keep all source images and labels; place linked components together; no relabelling"
        ),
        "limitations": [
            "No patient identifiers: patient-level independence cannot be established.",
            "Near hashes are heuristics; false positives and missed related images are possible.",
            "Duplicates remain within partitions; image-level metrics weight repeated images.",
            "Some duplicate groups may have conflicting source labels; labels are unchanged.",
            "Audit covers this resized derivative, not the original full-resolution images.",
        ],
        "tool_versions": {
            name: version(name)
            for name in ("Pillow", "ImageHash", "numpy", "scipy", "scikit-learn", "scikit-image")
        },
        "python_version": platform.python_version(),
        "generator_sha256": sha256_file(Path(__file__)),
    }
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "image_id": r["image_id"],
            "label": r["label"],
            "split": assignments[r["image_id"]],
            "image_path": r["image_path"],
        }
        for r in records
    ]
    write_csv(paths["manifest"], rows, ["image_id", "label", "split", "image_path"])
    read_manifest(paths["manifest"])
    audit_rows = [
        {**r, "group_id": groups[r["image_id"]], "split": assignments[r["image_id"]]}
        for r in records
    ]
    write_csv(paths["audit"], audit_rows, list(audit_rows[0]))
    write_csv(
        paths["pairs"],
        pairs,
        [
            "image_id_a",
            "image_id_b",
            "kind",
            "phash_distance",
            "dhash_distance",
            "labels_conflict",
            "ssim",
            "grouped",
        ],
    )
    metadata["artifact_sha256"] = {
        name: sha256_file(paths[name]) for name in ("manifest", "audit", "pairs")
    }
    metadata["image_inventory_sha256"] = hashlib.sha256(
        "\n".join(f"{r['image_path']}\t{r['file_sha256']}" for r in records).encode()
    ).hexdigest()
    with paths["metadata"].open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--output-prefix", default=Path("splits/aptos_v1"), type=Path)
    parser.add_argument("--source-config", default=Path("configs/aptos224-v4.json"), type=Path)
    parser.add_argument(
        "--archive", type=Path, help="Optionally verify the downloaded ZIP checksum"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--dhash-threshold", type=int, default=4)
    parser.add_argument("--ssim-threshold", type=float, default=0.95)
    args = parser.parse_args()
    try:
        result = prepare(
            args.image_root,
            args.output_prefix,
            args.source_config,
            args.archive,
            args.seed,
            args.phash_threshold,
            args.dhash_threshold,
            args.ssim_threshold,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "split_counts",
                    "class_counts",
                    "duplicate_pairs_by_kind",
                    "group_count",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
