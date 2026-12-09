"""Run ordered inference through the shared validation or test loader."""

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

from src.data.dataset import RetinalDataset
from src.metrics import GRADES
from src.training.corn import CORN_OUTPUTS, corn_probabilities, corn_target_count

_ROW_KEYS = ("image_id", "label", "prediction")
PROBABILITY_COLUMNS = tuple(f"p{grade}" for grade in GRADES)
PREDICTION_COLUMNS = (*_ROW_KEYS, *PROBABILITY_COLUMNS)
REGRESSION_COLUMNS = (*_ROW_KEYS, "score")
REGRESSION_BOUNDARIES = (0.5, 1.5, 2.5, 3.5)
# How a classifier's five probabilities become one grade:
# argmax         = the single most likely grade.
# expected_grade = 0*p0 + 1*p1 + 2*p2 + 3*p3 + 4*p4, cut at 0.5 / 1.5 / 2.5 / 3.5.
DECODE_OPTIONS = ("argmax", "expected_grade")


def decode_regression(scores: torch.Tensor) -> torch.Tensor:
    """Count the boundaries reached by each finite score to produce grades 0–4."""
    if not torch.isfinite(scores).all():
        raise ValueError("Expected finite regression scores")
    boundaries = scores.new_tensor(REGRESSION_BOUNDARIES, dtype=torch.float32)
    return (scores.unsqueeze(-1) >= boundaries).sum(dim=-1)


def decode_expected_grade(probabilities: Sequence[float]) -> int:
    """Round the probability-weighted grade to the nearest grade, with half ties up."""
    score = math.fsum(grade * p for grade, p in zip(GRADES, probabilities, strict=True))
    return sum(score >= boundary for boundary in REGRESSION_BOUNDARIES)


def _decode_expected_grade_tensor(probabilities: torch.Tensor) -> torch.Tensor:
    """Average the grades weighted by their probabilities, then cut like a regression score."""
    grades = probabilities.new_tensor(GRADES, dtype=torch.float32)
    expected = (probabilities * grades).sum(dim=-1)
    return decode_regression(expected)


def predict_partition(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device,
    objective: str,
    prediction_rule: str = "argmax",
    decode: str = "argmax",
) -> list[dict]:
    """Return classification probabilities or a raw regression score per sample."""
    rows, _ = evaluate_partition(
        model,
        loader,
        device=device,
        objective=objective,
        prediction_rule=prediction_rule,
        decode=decode,
    )
    return rows


@torch.inference_mode()
def evaluate_partition(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device,
    objective: str,
    criterion: nn.Module | None = None,
    prediction_rule: str = "argmax",
    decode: str = "argmax",
) -> tuple[list[dict], float | None]:
    """Return ordered predictions and optional loss averaged over criterion targets."""
    if objective not in ("classification", "regression", "corn"):
        raise ValueError(f"Unsupported objective: {objective!r}")
    if decode not in DECODE_OPTIONS:
        raise ValueError(f"decode must be one of {', '.join(DECODE_OPTIONS)}")
    if decode != "argmax" and prediction_rule != "argmax":
        raise ValueError("Choose either decode or prediction_rule")
    if decode != "argmax" and objective != "classification":
        raise ValueError("decode only applies to the classification objective")
    regression = objective == "regression"
    corn = objective == "corn"
    if prediction_rule not in ("argmax", "expected_grade"):
        raise ValueError(f"Unsupported prediction rule: {prediction_rule!r}")
    if regression and prediction_rule == "expected_grade":
        raise ValueError("Expected-grade decoding requires class probabilities")
    columns = REGRESSION_COLUMNS if regression else PREDICTION_COLUMNS
    dataset = loader.dataset
    if (
        not isinstance(dataset, RetinalDataset)
        or dataset.samples[0].split not in ("val", "test")
        or not isinstance(loader.sampler, SequentialSampler)
        or not loader.in_order
        or loader.drop_last
    ):
        raise ValueError("Prediction requires a complete, ordered validation or test loader")

    model.eval()
    samples = iter(dataset.samples)
    rows = []
    loss_sum = 0.0
    loss_count = 0
    for images, labels in loader:
        outputs = model(images.to(device))
        if regression:
            if outputs.shape != (len(labels), 1):
                raise ValueError("Expected one regression score per image")
            predictions = decode_regression(outputs.squeeze(1)).tolist()
            values = outputs.tolist()
        else:
            logit_count = CORN_OUTPUTS if corn else len(GRADES)
            if outputs.shape != (len(labels), logit_count) or not torch.isfinite(outputs).all():
                raise ValueError(f"Expected {logit_count} finite {objective} logits per image")
            probabilities = corn_probabilities(outputs) if corn else outputs.softmax(dim=1)
            values = probabilities.tolist()
            if decode == "expected_grade":
                predictions = _decode_expected_grade_tensor(probabilities).tolist()
            elif prediction_rule == "expected_grade":
                predictions = [decode_expected_grade(row) for row in values]
            else:
                predictions = (probabilities if corn else outputs).argmax(dim=1).tolist()
        if criterion is not None:
            targets = labels.to(device)
            if regression:
                outputs = outputs.squeeze(1)
                targets = targets.to(dtype=outputs.dtype)
            loss = criterion(outputs, targets).item()
            if not math.isfinite(loss):
                raise ValueError("Non-finite evaluation loss")
            count = corn_target_count(labels) if corn else len(labels)
            loss_sum += loss * count
            loss_count += count
        for label, prediction, scores in zip(labels.tolist(), predictions, values, strict=True):
            sample = next(samples, None)
            if sample is None or sample.label != label:
                raise ValueError("Prediction order does not match the dataset")
            rows.append(
                dict(
                    zip(
                        columns,
                        (sample.image_id, label, prediction, *scores),
                        strict=True,
                    )
                )
            )
    if len(rows) != len(dataset):
        raise ValueError("Prediction did not cover the full dataset")
    return rows, loss_sum / loss_count if criterion is not None else None


def ensemble_predictions(members: Sequence[Sequence[dict]]) -> list[dict]:
    """Average two or four classifiers' probabilities in the first member's image order."""
    if len(members) not in (2, 4) or any(not member for member in members):
        raise ValueError("Expected two or four nonempty classifier prediction sets")

    indexed = []
    for member in members:
        by_id = {}
        for row in member:
            image_id = row["image_id"]
            if image_id in by_id:
                raise ValueError(f"Repeated image ID in ensemble member: {image_id!r}")
            by_id[image_id] = row
        indexed.append(by_id)

    reference = indexed[0]
    for by_id in indexed[1:]:
        if by_id.keys() != reference.keys():
            raise ValueError("Ensemble members must contain the same image IDs")
        for image_id, row in reference.items():
            if by_id[image_id]["label"] != row["label"]:
                raise ValueError(f"Ensemble members disagree on the label for {image_id!r}")

    rows = []
    for image_id, row in reference.items():
        probabilities = []
        for column in PROBABILITY_COLUMNS:
            values = [member[image_id].get(column) for member in indexed]
            if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
                raise ValueError(f"Invalid ensemble probability {column} for {image_id!r}")
            probabilities.append(math.fsum(values) / len(indexed))
        prediction = max(GRADES, key=probabilities.__getitem__)
        rows.append(
            dict(
                zip(
                    PREDICTION_COLUMNS,
                    (image_id, row["label"], prediction, *probabilities),
                    strict=True,
                )
            )
        )
    return rows
