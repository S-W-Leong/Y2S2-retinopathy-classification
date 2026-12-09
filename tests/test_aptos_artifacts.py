"""Validate the frozen split without requiring a dataset download or data tools."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.data.splits import read_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_artifact_checksum_and_class_counts_match_metadata():
    cv_metadata = json.loads((ROOT / "splits/aptos_cv67.metadata.json").read_text())
    manifest = ROOT / "splits/aptos_cv67.csv"
    with manifest.open("rb") as handle:
        assert (
            hashlib.file_digest(handle, "sha256").hexdigest()
            == cv_metadata["artifact_sha256"]["manifest"]
        )
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    source = json.loads((ROOT / "configs/aptos224-v4.json").read_text())
    assert len(rows) == source["image_count"]
    assert Counter(row["label"] for row in rows) == source["label_counts"]
    for split, expected in cv_metadata["class_counts"].items():
        assert Counter(row["label"] for row in rows if row["split"] == split) == expected


def test_cv_rotates_development_images_and_holds_test_membership_fixed():
    manifest = ROOT / "splits/aptos_cv67.csv"
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    holdout = {row["image_id"] for row in rows if row["split"] == "test"}
    assert len(holdout) == 549
    for fold in "ABCDE":
        samples = read_manifest(manifest, fold=fold)
        assert {s.image_id for s in samples if s.split == "test"} == holdout
        assert {s.image_id for s in samples if s.split == "val"} == {
            row["image_id"] for row in rows if row["split"] == fold
        }
        assert {s.image_id for s in samples if s.split == "train"} == {
            row["image_id"] for row in rows if row["split"] not in (fold, "test")
        }
