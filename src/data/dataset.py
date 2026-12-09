"""A single image Dataset used by every model."""

from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torch import Tensor
from torch.utils.data import Dataset

from src.data.splits import SPLITS, Sample


class RetinalDataset(Dataset):
    """Load one partition of a validated manifest as RGB tensors and class IDs."""

    def __init__(
        self,
        samples: Sequence[Sample],
        image_root: str | Path,
        split: str,
        transform: Callable[[Image.Image], Tensor],
        suffix: str = ".png",
    ):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.samples = tuple(sample for sample in samples if sample.split == split)
        if not self.samples:
            raise ValueError(f"Requested split {split} is empty")
        self.image_root = Path(image_root)
        self.transform = transform
        self.suffix = suffix

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample = self.samples[index]
        path = self.image_root / (sample.image_path or f"{sample.image_id}{self.suffix}")
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing retinal image: {path}") from error
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Cannot read retinal image: {path}") from error
        return self.transform(image), sample.label
