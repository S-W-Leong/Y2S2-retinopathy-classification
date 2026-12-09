"""Read versioned split assignments without generating new partitions."""

import csv
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SPLITS = ("train", "val", "test")
FOLDS = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class Sample:
    image_id: str
    label: int
    split: str
    image_path: str | None = None


def read_manifest(path: str | Path, *, fold: str | None = None) -> list[Sample]:
    """Validate the whole CSV before any model selects a subset of its rows.

    IDs are filename stems, not paths. Extra named columns are allowed for
    provenance, but required values and row widths must be valid.
    With a fold selected, its rows become validation and the other development
    folds become training. Test rows retain their partition.
    """
    if fold is not None and fold not in FOLDS:
        raise ValueError(f"Validation fold must be one of {', '.join(FOLDS)}")
    expected = (*FOLDS, "test") if fold is not None else SPLITS
    samples = []
    seen = set()
    partitions = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if not {"image_id", "label", "split"}.issubset(columns) or len(columns) != len(
            set(columns)
        ):
            raise ValueError("Manifest requires unique image_id,label,split columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Invalid column count at manifest line {reader.line_num}")
            image_id, label, split = (row[key].strip() for key in ("image_id", "label", "split"))
            if (
                not image_id
                or image_id in {".", ".."}
                or any(char in image_id for char in ("/", "\\", "\x00", ":"))
            ):
                raise ValueError(f"Invalid image_id at manifest line {reader.line_num}")
            if image_id in seen:
                raise ValueError(f"Duplicate image_id: {image_id}")
            if label not in {"0", "1", "2", "3", "4"}:
                raise ValueError(f"Label must be an integer 0–4 for {image_id}")
            if split in FOLDS and fold is None:
                raise ValueError("A cross-validation manifest requires a validation fold (A–E)")
            if split not in expected:
                raise ValueError(f"Unknown split {split!r} for {image_id}")
            partitions.add(split)
            if fold is not None and split != "test":
                split = "val" if split == fold else "train"
            seen.add(image_id)
            image_path = row.get("image_path")
            if image_path is not None:
                image_path = image_path.strip()
                if (
                    not image_path
                    or any(part in {"", ".", ".."} for part in image_path.split("/"))
                    or any(char in image_path for char in ("\\", "\x00", ":"))
                    or PurePosixPath(image_path).stem != image_id
                ):
                    raise ValueError(f"Invalid image_path for {image_id}: {image_path!r}")
            samples.append(Sample(image_id, int(label), split, image_path))
    missing = set(expected) - partitions
    if missing:
        raise ValueError(f"Manifest has empty partitions: {', '.join(sorted(missing))}")
    return samples
