"""Conditional ordinal regression for the five ordered APTOS grades."""

import torch
from torch import nn
from torch.nn import functional as F

from src.metrics import GRADES

CORN_OUTPUTS = len(GRADES) - 1


def corn_target_count(labels: torch.Tensor, weights: torch.Tensor | None = None) -> float:
    """Sum the weights of all eligible threshold answers in a batch."""
    counts = labels.clamp(max=CORN_OUTPUTS - 1) + 1
    if weights is not None:
        counts = counts * weights[labels]
    return counts.sum().item()


class CornLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        thresholds = torch.arange(CORN_OUTPUTS, device=labels.device)
        eligible = labels[:, None] >= thresholds
        answers = labels[:, None] > thresholds
        targets = answers[eligible].to(logits.dtype)
        if self.weight is None:
            return F.binary_cross_entropy_with_logits(logits[eligible], targets)
        term_weights = self.weight[labels, None].expand_as(logits)[eligible]
        total = F.binary_cross_entropy_with_logits(
            logits[eligible], targets, weight=term_weights, reduction="sum"
        )
        return total / term_weights.sum()


def corn_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Recover exact-grade probabilities from cumulative threshold probabilities."""
    survival = logits.sigmoid().cumprod(dim=1)
    # Append P(grade >= 0) and P(grade >= 5) at the ends of the chain.
    return F.pad(survival, (1, 0), value=1) - F.pad(survival, (0, 1), value=0)
