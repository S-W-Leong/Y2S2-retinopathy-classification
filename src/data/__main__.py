"""Check the complete data path without training or downloading anything."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from src.data.loaders import DataConfig, build_dataloaders, load_data_config
from src.data.splits import FOLDS, SPLITS


def inspect_batches(
    config: DataConfig, image_root: Path | None = None, *, fold: str | None = None
) -> dict:
    report = {}
    for split, loader in build_dataloaders(config, image_root, fold=fold).items():
        images, labels = next(iter(loader))
        if images.shape[1:] != (3, config.image_size, config.image_size):
            raise ValueError(f"Unexpected image shape in {split}: {tuple(images.shape)}")
        if not torch.isfinite(images).all():
            raise ValueError(f"Non-finite image values in {split}")
        report[split] = {
            "count": len(loader.dataset),
            "batch_shape": list(images.shape),
            "labels": labels.tolist(),
            "dtype": str(images.dtype),
        }
    return report


def synthetic_config(config: DataConfig, directory: Path) -> DataConfig:
    """Create disposable fixture images, explicitly separate from real splits."""
    root = directory / "images"
    root.mkdir()
    manifest = directory / "synthetic.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "label", "split"))
        for split in SPLITS:
            for label in range(5):
                image_id = f"synthetic_{split}_{label}"
                Image.new("RGB", (48, 32), (label * 50, 100, 150)).save(root / f"{image_id}.png")
                writer.writerow((image_id, label, split))
    return replace(config, manifest_path=manifest, image_root=root, image_suffix=".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Data YAML (default: configs/data.yaml)")
    parser.add_argument("--image-root", type=Path, help="Runtime image directory override")
    parser.add_argument("--fold", choices=FOLDS, help="Development fold used for validation")
    parser.add_argument("--synthetic", action="store_true", help="Use temporary fixture images")
    args = parser.parse_args()
    if args.synthetic and args.image_root is not None:
        parser.error("--synthetic cannot be combined with --image-root")
    if args.synthetic and args.fold is not None:
        parser.error("--synthetic cannot be combined with --fold")
    try:
        if args.synthetic:
            config = (
                load_data_config(args.config) if args.config else DataConfig(Path("unused.csv"))
            )
            with TemporaryDirectory(prefix="dr-data-smoke-") as directory:
                report = inspect_batches(synthetic_config(config, Path(directory)))
        else:
            config = load_data_config(args.config or Path("configs/data.yaml"))
            report = inspect_batches(config, args.image_root, fold=args.fold)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"synthetic": args.synthetic, "splits": report}, indent=2))


if __name__ == "__main__":
    main()
