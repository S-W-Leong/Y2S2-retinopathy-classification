"""Freeze five development folds for APTOS v4 using the original duplicate audit."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from src.data.splits import FOLDS

SEED = 67


def prepare(audit: Path, output_prefix: Path) -> None:
    source_metadata = audit.with_name(audit.name.removesuffix(".audit.csv") + ".metadata.json")
    provenance = json.loads(source_metadata.read_text(encoding="utf-8"))
    audit_sha256 = hashlib.sha256(audit.read_bytes()).hexdigest()
    if audit_sha256 != provenance["artifact_sha256"]["audit"]:
        raise ValueError(f"Audit does not match its provenance metadata: {audit}")
    with audit.open(newline="", encoding="utf-8") as handle:
        images = sorted(csv.DictReader(handle), key=lambda row: row["image_id"])

    development = [row for row in images if row["split"] != "test"]
    holdout = [row for row in images if row["split"] == "test"]
    if {row["group_id"] for row in development} & {row["group_id"] for row in holdout}:
        raise ValueError("A duplicate group crosses into the test set")

    labels = [int(row["label"]) for row in development]
    groups = [row["group_id"] for row in development]
    splitter = StratifiedGroupKFold(n_splits=len(FOLDS), shuffle=True, random_state=SEED)
    for fold, (_, validation) in zip(FOLDS, splitter.split(labels, labels, groups), strict=True):
        for index in validation:
            development[index]["split"] = fold

    manifest = output_prefix.with_suffix(".csv")
    metadata = output_prefix.with_suffix(".metadata.json")
    if metadata.exists():
        raise FileExistsError(metadata)
    columns = ("image_id", "label", "split", "image_path")
    with manifest.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(images)

    counts = {}
    for partition in (*FOLDS, "test"):
        counts[partition] = dict(
            sorted(Counter(row["label"] for row in images if row["split"] == partition).items())
        )
    record = {
        "source": provenance["source"],
        "seed": SEED,
        "method": "StratifiedGroupKFold(5, shuffle=True) on v1 train and val; retain v1 test",
        "scikit_learn_version": sklearn.__version__,
        "input_audit": audit.name,
        "input_audit_sha256": audit_sha256,
        "class_counts": counts,
        "artifact_sha256": {"manifest": hashlib.sha256(manifest.read_bytes()).hexdigest()},
    }
    with metadata.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output-prefix", default=Path("splits/aptos_cv67"), type=Path)
    args = parser.parse_args()
    try:
        prepare(args.audit, args.output_prefix)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
