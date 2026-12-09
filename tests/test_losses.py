import math

import pytest
import torch
from torch import nn

from src.training.losses import SMOOTH_L1_BETA, FocalLoss, build_criterion, make_class_weights

# 15 labels: six 0s, three 1s, two 2s, one 3, three 4s.
LABELS = [0] * 6 + [1] * 3 + [2] * 2 + [3] * 1 + [4] * 3


def test_no_class_weights_means_none():
    assert make_class_weights("none", LABELS) is None


def test_balanced_weights_give_every_grade_the_same_total_weight():
    weights = make_class_weights("balanced", LABELS)
    assert weights == pytest.approx([0.5, 1.0, 1.5, 3.0, 1.0])
    totals = [weights[grade] * LABELS.count(grade) for grade in range(5)]
    assert totals == pytest.approx([len(LABELS) / 5] * 5)


def test_sqrt_weights_are_the_square_root_of_balanced():
    weights = make_class_weights("sqrt", LABELS)
    assert weights == pytest.approx([math.sqrt(w) for w in [0.5, 1.0, 1.5, 3.0, 1.0]])


def test_weights_need_every_grade_in_training():
    with pytest.raises(ValueError, match="class_weights"):
        make_class_weights("balanced", [0, 0, 1, 2, 4])


def test_weights_reject_unknown_grades():
    with pytest.raises(ValueError, match="grades"):
        make_class_weights("balanced", [0, 1, 2, 3, 4, 5])


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError, match="class_weights"):
        make_class_weights("inverse", LABELS)


def test_unweighted_criterion_matches_the_baseline():
    criterion = build_criterion("classification")
    assert isinstance(criterion, nn.CrossEntropyLoss)
    assert criterion.weight is None


def test_weighted_criterion_stores_float_weights():
    criterion = build_criterion("classification", [0.5, 1.0, 1.5, 3.0, 1.0])
    assert criterion.weight.dtype == torch.float32
    assert criterion.weight.tolist() == pytest.approx([0.5, 1.0, 1.5, 3.0, 1.0])


def test_regression_uses_smooth_l1_and_rejects_class_weights():
    criterion = build_criterion("regression")
    assert isinstance(criterion, nn.SmoothL1Loss)
    assert criterion.beta == SMOOTH_L1_BETA == 1.0
    with pytest.raises(ValueError, match="class_weights"):
        build_criterion("regression", [1.0] * 5)


def test_unknown_objective_is_rejected():
    with pytest.raises(ValueError, match="objective"):
        build_criterion("ordinal")


def test_focal_loss_matches_cross_entropy_at_zero_gamma():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
    targets = torch.tensor([0, 2])
    weights = torch.tensor([0.5, 1.0, 2.0])
    reference = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)(logits, targets)
    result = FocalLoss(0.0, weight=weights, label_smoothing=0.1)(logits, targets)
    torch.testing.assert_close(result, reference)
    assert FocalLoss(2.0, weight=weights)(logits, targets) < reference
