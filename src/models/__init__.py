"""Common factory for the project's retinal grading models."""

import math

import torch
from torch import nn
from torchvision import models

_TORCHVISION_WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
}
DEIT_WEIGHTS = {
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",
    "deit_tiny_distilled": "deit_tiny_distilled_patch16_224.fb_in1k",
}
PRETRAINED_WEIGHTS = {
    **{name: str(weights) for name, weights in _TORCHVISION_WEIGHTS.items()},
    **DEIT_WEIGHTS,
}
DEFAULT_GEM_P = 3.0


def validate_pooling(name: str, pooling: str, gem_p_init: float | None) -> None:
    if pooling not in ("avg", "gem"):
        raise ValueError("pooling must be avg or gem")
    if pooling == "gem" and name != "efficientnet_b0":
        raise ValueError("gem pooling requires efficientnet_b0")
    if gem_p_init is not None:
        if pooling != "gem":
            raise ValueError("gem_p_init requires gem pooling")
        if type(gem_p_init) not in (int, float) or not math.isfinite(gem_p_init) or gem_p_init < 1:
            raise ValueError("gem_p_init must be a finite number >= 1")


class GeMPool2d(nn.Module):
    """Pool each feature map with a trainable generalized mean."""

    def __init__(self, p_init: float) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p_init, dtype=torch.float32))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp_min(1.0)
        positive = features.clamp_min(1e-6)
        # Scaling before taking powers avoids overflow for strong activations.
        scale = positive.amax(dim=(-2, -1), keepdim=True)
        mean_power = (positive / scale).pow(p).mean(dim=(-2, -1), keepdim=True)
        return scale * mean_power.pow(p.reciprocal())


def build_model(
    name: str,
    *,
    pretrained: bool,
    num_outputs: int = 5,
    head_dropout: float = 0.0,
    classifier_dropout: float | None = None,
    pooling: str = "avg",
    gem_p_init: float | None = None,
) -> nn.Module:
    """Build a model with a new output projection and optional ImageNet weights."""
    if name not in PRETRAINED_WEIGHTS:
        raise ValueError(f"Unknown model: {name!r}")
    if type(pretrained) is not bool:
        raise ValueError("pretrained must be a boolean")
    if type(num_outputs) is not int or num_outputs < 1:
        raise ValueError("num_outputs must be a positive integer")
    if classifier_dropout is not None:
        if name not in ("efficientnet_b0", "mobilenet_v3_small"):
            raise ValueError("classifier_dropout requires efficientnet_b0 or mobilenet_v3_small")
        if type(classifier_dropout) not in (int, float) or not 0 <= classifier_dropout < 1:
            raise ValueError("classifier_dropout must be a number in [0, 1)")
    validate_pooling(name, pooling, gem_p_init)

    if name in DEIT_WEIGHTS:
        from timm import create_model

        # The distilled variant averages both heads for supervised fine-tuning.
        return create_model(
            DEIT_WEIGHTS[name],
            pretrained=pretrained,
            num_classes=num_outputs,
            drop_rate=head_dropout,
        )

    if head_dropout:
        raise ValueError("head_dropout is supported only for DeiT-Tiny variants")
    weights = _TORCHVISION_WEIGHTS[name] if pretrained else None
    options = {} if classifier_dropout is None else {"dropout": classifier_dropout}
    model = models.get_model(name, weights=weights, **options)
    if pooling == "gem":
        model.avgpool = GeMPool2d(DEFAULT_GEM_P if gem_p_init is None else gem_p_init)
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_outputs)
    return model
