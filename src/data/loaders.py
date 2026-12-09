"""Portable YAML configuration and reproducible DataLoader construction."""

import math
import random
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import RetinalDataset
from src.data.splits import SPLITS, read_manifest
from src.data.transforms import EXTRA_AUGMENTATIONS, get_transforms


@dataclass(frozen=True)
class DataConfig:
    manifest_path: Path
    image_root: Path | None = None
    image_suffix: str = ".png"
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 0
    seed: int = 42
    horizontal_flip: float = 0.5
    vertical_flip: float = 0.5
    rotation_degrees: float = 15.0
    extra_augmentation: str = "none"
    brightness_jitter: float = 0.0
    # Extra training augmentation. 0 means off, which keeps the shared baseline unchanged.
    brightness: float = 0.0
    contrast: float = 0.0
    zoom: float = 0.0

    def __post_init__(self):
        for name in ("manifest_path", "image_root"):
            value = getattr(self, name)
            if name == "image_root" and value is None:
                continue
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{name} must be a nonempty path")
            object.__setattr__(self, name, Path(value).expanduser())
        for name, minimum in (
            ("image_size", 1),
            ("batch_size", 1),
            ("num_workers", 0),
            ("seed", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**64:
            raise ValueError("seed must be less than 2**64")
        for name, maximum in (
            ("horizontal_flip", 1),
            ("vertical_flip", 1),
            ("rotation_degrees", 180),
            ("brightness_jitter", 1),
            ("brightness", 1),
            ("contrast", 1),
            ("zoom", 1),
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= maximum
            ):
                raise ValueError(f"{name} must be a finite number between 0 and {maximum}")
        if self.extra_augmentation not in EXTRA_AUGMENTATIONS:
            raise ValueError(f"extra_augmentation must be one of {', '.join(EXTRA_AUGMENTATIONS)}")
        if (
            not isinstance(self.image_suffix, str)
            or len(self.image_suffix) < 2
            or not self.image_suffix.startswith(".")
            or any(char in self.image_suffix for char in ("/", "\\", "\x00", ":"))
        ):
            raise ValueError("image_suffix must be an extension such as .png")


def load_data_config(path: str | Path) -> DataConfig:
    """Load shared policy; relative paths are anchored to the YAML directory."""
    path = Path(path).resolve()
    try:
        with path.open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Data configuration must be a YAML mapping")
    unknown = set(values) - {field.name for field in fields(DataConfig)}
    if unknown:
        raise ValueError(f"Unknown data configuration fields: {', '.join(map(str, unknown))}")
    try:
        config = DataConfig(**values)
    except TypeError as error:
        raise ValueError(f"Invalid data configuration: {error}") from error
    # Values are type-checked by DataConfig before being used as paths.
    values["manifest_path"] = (path.parent / config.manifest_path).resolve()
    if config.image_root is not None:
        values["image_root"] = (path.parent / config.image_root).resolve()
    return DataConfig(**values)


def seed_worker(_worker_id: int) -> None:
    """PyTorch seeds each worker's torch RNG; align Python's RNG with it."""
    random.seed(torch.initial_seed())


def build_dataloaders(
    config: DataConfig, image_root: str | Path | None = None, *, fold: str | None = None
) -> dict[str, DataLoader]:
    """Build all partitions and seed the main process for a fresh run.

    Call once at run initialization. Rebuilding resets Python and torch RNGs;
    normal epoch iteration advances the existing generators. For num_workers > 0,
    scripts must use an ``if __name__ == '__main__'`` guard for spawn workers.
    """
    root = image_root if image_root is not None else config.image_root
    if root is None:
        raise ValueError("Set image_root in YAML or pass the image_root runtime override")
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    samples = read_manifest(config.manifest_path, fold=fold)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    loaders = {}
    for offset, split in enumerate(SPLITS):
        transform = get_transforms(
            train=split == "train",
            image_size=config.image_size,
            horizontal_flip=config.horizontal_flip,
            vertical_flip=config.vertical_flip,
            rotation_degrees=config.rotation_degrees,
            extra_augmentation=config.extra_augmentation,
            brightness_jitter=config.brightness_jitter,
            brightness=config.brightness,
            contrast=config.contrast,
            zoom=config.zoom,
        )
        dataset = RetinalDataset(samples, root, split, transform, config.image_suffix)
        generator = torch.Generator().manual_seed((config.seed + offset) % 2**64)
        loaders[split] = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.num_workers,
            drop_last=False,
            generator=generator,
            worker_init_fn=seed_worker,
            multiprocessing_context="spawn" if config.num_workers else None,
        )
    return loaders
