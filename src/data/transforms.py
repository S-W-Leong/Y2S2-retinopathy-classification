"""Shared controlled baseline; evaluation never performs random augmentation."""

import torch
from torchvision.transforms import InterpolationMode, v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EXTRA_AUGMENTATIONS = ("none", "color_jitter", "augmix", "mobilenet_augmix")


def get_transforms(
    train: bool,
    image_size: int = 224,
    horizontal_flip: float = 0.5,
    vertical_flip: float = 0.5,
    rotation_degrees: float = 15.0,
    extra_augmentation: str = "none",
    brightness_jitter: float = 0.0,
    brightness: float = 0.0,
    contrast: float = 0.0,
    zoom: float = 0.0,
) -> v2.Compose:
    """Resize uint8 RGB inputs, augment training, then scale and normalize."""
    operations = [
        v2.ToImage(),
        v2.Resize(
            (image_size, image_size), interpolation=InterpolationMode.BILINEAR, antialias=True
        ),
    ]
    # Preserve the sampling order of the original geometric augmentation trials.
    if train and (horizontal_flip or vertical_flip or rotation_degrees):
        operations.extend(
            [
                v2.RandomHorizontalFlip(horizontal_flip),
                v2.RandomVerticalFlip(vertical_flip),
                v2.RandomRotation(rotation_degrees, interpolation=InterpolationMode.BILINEAR),
            ]
        )
    if train:
        if brightness_jitter:
            operations.append(v2.ColorJitter(brightness=brightness_jitter))
        if extra_augmentation == "color_jitter":
            operations.append(
                v2.RandomApply([v2.ColorJitter(brightness=0.10, contrast=0.10)], p=0.5)
            )
        elif extra_augmentation == "augmix":
            augmix = v2.AugMix(
                severity=2,
                mixture_width=2,
                chain_depth=1,
                alpha=1.0,
                all_ops=False,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            operations.append(v2.RandomApply([augmix], p=0.5))
        elif extra_augmentation == "mobilenet_augmix":
            operations.append(
                v2.AugMix(
                    severity=1,
                    mixture_width=3,
                    chain_depth=-1,
                    alpha=1.0,
                    all_ops=True,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )
            )
        # Only add the extra steps when they are switched on, so runs with the
        # shared baseline settings use exactly the same transforms as before.
        if brightness or contrast:
            # Multiply brightness and contrast by a random factor in [1 - value, 1 + value].
            operations.append(v2.ColorJitter(brightness=brightness, contrast=contrast))
        if zoom:
            # Zoom in around the centre by a random 0 to `zoom` fraction.
            operations.append(
                v2.RandomAffine(
                    degrees=0,
                    scale=(1.0, 1.0 + zoom),
                    interpolation=InterpolationMode.BILINEAR,
                )
            )
    operations.extend(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            v2.ToPureTensor(),
        ]
    )
    return v2.Compose(operations)
