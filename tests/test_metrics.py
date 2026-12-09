import math
from pathlib import Path

import pytest
import torch
from torch import nn

from src.data.__main__ import synthetic_config
from src.data.loaders import DataConfig, build_dataloaders
from src.evaluate import predict_partition
from src.metrics import score_grades


def test_qwk_for_perfect_and_reversed_grades():
    grades = [0, 1, 2, 3, 4]
    perfect = score_grades(grades, grades)
    assert perfect["qwk"] == perfect["macro_f1"] == perfect["accuracy"] == 1
    assert score_grades(grades, grades[::-1])["qwk"] == pytest.approx(-1)


def test_metrics_keep_grades_missing_from_truth_or_predictions():
    scores = score_grades([0, 0, 1], [0, 2, 0])
    assert scores["accuracy"] == pytest.approx(1 / 3)
    assert scores["macro_f1"] == pytest.approx(0.1)
    assert scores["confusion_matrix"] == [
        [1, 0, 1, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    assert scores["per_class"][0] == {
        "grade": 0,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "support": 2,
    }
    for grade, support in enumerate([1, 0, 0, 0], start=1):
        assert scores["per_class"][grade] == {
            "grade": grade,
            "precision": 0,
            "recall": 0,
            "f1": 0,
            "support": support,
        }


def test_undefined_qwk_is_none():
    assert score_grades([2, 2], [2, 2])["qwk"] is None
    assert score_grades([2, 2], [1, 1])["qwk"] == 0


class FixedLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, images):
        assert not self.training and not torch.is_grad_enabled()
        self.batch_sizes.append(len(images))
        return torch.arange(5, dtype=torch.float32).repeat(len(images), 1)


def test_predict_partition_keeps_manifest_order_and_partial_batch(tmp_path):
    config = synthetic_config(DataConfig(Path("unused"), batch_size=2, image_size=16), tmp_path)
    loader = build_dataloaders(config)["val"]
    model = FixedLogits()
    rows = predict_partition(model, loader, device="cpu", objective="classification")

    assert model.batch_sizes == [2, 2, 1]
    assert [row["image_id"] for row in rows] == [f"synthetic_val_{grade}" for grade in range(5)]
    assert [row["label"] for row in rows] == list(range(5))
    for row in rows:
        assert row["prediction"] == 4
        assert math.fsum(row[f"p{grade}"] for grade in range(5)) == pytest.approx(1)
    scores = score_grades([row["label"] for row in rows], [row["prediction"] for row in rows])
    assert scores["accuracy"] == pytest.approx(0.2)
    assert scores["qwk"] == 0
