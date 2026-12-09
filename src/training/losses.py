"""Build the training loss.

Class weights make rare grades count more in the loss. They are always
worked out from the training images only, never from validation or test.

Options for `class_weights` in the experiment YAML:

- none:     every image counts the same (the baseline).
- balanced: weight = N / (5 * count). Every grade counts the same in total.
- sqrt:     the square root of the balanced weight. A softer middle option.
"""

import math
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from src.metrics import GRADES

SMOOTH_L1_BETA = 1.0
CLASS_WEIGHT_OPTIONS = ("none", "balanced", "sqrt")


def count_grades(labels: list[int]) -> list[int]:
    """Count how many training images there are for each grade 0-4."""
    counts = Counter(labels)
    unknown = set(counts) - set(GRADES)
    if unknown:
        raise ValueError(f"Training labels must be grades 0-4; found {sorted(unknown)}")
    missing = [grade for grade in GRADES if counts[grade] == 0]
    if missing:
        raise ValueError(f"class_weights needs every grade in training; missing {missing}")
    return [counts[grade] for grade in GRADES]


def make_class_weights(option: str, labels: list[int]) -> list[float] | None:
    """Turn a class_weights option into one weight per grade (or None for no weights)."""
    if option == "none":
        return None
    counts = count_grades(labels)
    total = len(labels)
    balanced = [total / (len(GRADES) * count) for count in counts]
    if option == "balanced":
        return balanced
    if option == "sqrt":
        return [math.sqrt(weight) for weight in balanced]
    raise ValueError(f"class_weights must be one of {', '.join(CLASS_WEIGHT_OPTIONS)}")


def build_criterion(objective: str, class_weights: list[float] | None = None) -> nn.Module:
    """Return the loss for the objective, using class weights if given."""
    if objective == "regression":
        if class_weights is not None:
            raise ValueError("class_weights only works with the classification objective")
        return nn.SmoothL1Loss(beta=SMOOTH_L1_BETA)
    if objective != "classification":
        raise ValueError(f"Unsupported objective: {objective!r}")
    if class_weights is None:
        return nn.CrossEntropyLoss()
    return nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))


class FocalLoss(nn.Module):
    """Downweight confident classification predictions during training."""

    def __init__(
        self,
        gamma: float,
        *,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        losses = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        probability = logits.softmax(dim=1).gather(1, targets[:, None]).squeeze(1)
        losses = (1 - probability).pow(self.gamma) * losses
        if self.weight is None:
            return losses.mean()
        return losses.sum() / self.weight[targets].sum()


class OrdinalCrossEntropyLoss(nn.CrossEntropyLoss):
    """Add an expected squared grade-distance penalty to cross-entropy."""

    def __init__(
        self,
        ordinal_loss_weight: float,
        *,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(weight=weight, label_smoothing=label_smoothing)
        self.ordinal_loss_weight = ordinal_loss_weight
        grades = torch.tensor(GRADES, dtype=torch.float32)
        grade_range = GRADES[-1] - GRADES[0]
        self.register_buffer("distance_costs", ((grades[:, None] - grades) / grade_range).square())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = super().forward(logits, targets)
        penalties = (logits.softmax(dim=1) * self.distance_costs[targets]).sum(dim=1)
        if self.weight is None:
            penalty = penalties.mean()
        else:
            weights = self.weight[targets]
            penalty = (penalties * weights).sum() / weights.sum()
        return cross_entropy + self.ordinal_loss_weight * penalty
