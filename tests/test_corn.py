import math

import pytest
import torch

from src.training.corn import CornLoss, corn_probabilities, corn_target_count


def test_weighted_corn_normalizes_over_eligible_terms():
    labels = torch.tensor([0, 4])
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 3.0])
    logits = torch.tensor([[2.0, 4.0, 4.0, 4.0], [1.0, 1.0, 1.0, 1.0]], requires_grad=True)
    loss = CornLoss(weights)(logits, labels)
    assert corn_target_count(labels, weights) == 13
    assert loss.item() == pytest.approx(
        (math.log1p(math.exp(2)) + 12 * math.log1p(math.exp(-1))) / 13
    )
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 1:]) == 0


def test_corn_uses_only_eligible_thresholds_and_recovers_grade_probabilities():
    conditional = torch.tensor([[0.9, 0.8, 0.4, 0.75]], dtype=torch.float64)
    logits = conditional.logit().requires_grad_()
    labels = torch.tensor([2])

    loss = CornLoss()(logits, labels)
    assert corn_target_count(labels) == 3
    assert loss.item() == pytest.approx(-math.log(0.432) / 3)
    loss.backward()
    assert logits.grad[0, 3] == 0
    torch.testing.assert_close(
        corn_probabilities(logits.detach()),
        torch.tensor([[0.1, 0.18, 0.432, 0.072, 0.216]], dtype=torch.float64),
    )
