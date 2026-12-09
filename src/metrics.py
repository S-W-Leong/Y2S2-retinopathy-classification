"""Grade-ordered metrics shared by training validation and final evaluation."""

import math
from collections.abc import Sequence
from numbers import Integral

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

GRADES = (0, 1, 2, 3, 4)


def score_grades(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Score a complete partition using the same five grades for every metric."""
    if not len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Grade sequences must have the same nonzero length")
    for grades in (y_true, y_pred):
        if any(
            isinstance(grade, bool) or not isinstance(grade, Integral) or grade not in GRADES
            for grade in grades
        ):
            raise ValueError("Grades must be integers from 0 to 4")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=GRADES, zero_division=0
    )
    # Kappa's expected disagreement is zero when both sides use the same single grade.
    qwk = None
    if len(set(y_true).union(y_pred)) > 1:
        value = float(cohen_kappa_score(y_true, y_pred, labels=GRADES, weights="quadratic"))
        if math.isfinite(value):
            qwk = value
    return {
        "qwk": qwk,
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=GRADES).tolist(),
        "per_class": [
            {
                "grade": grade,
                "precision": float(precision[grade]),
                "recall": float(recall[grade]),
                "f1": float(f1[grade]),
                "support": int(support[grade]),
            }
            for grade in GRADES
        ],
    }
