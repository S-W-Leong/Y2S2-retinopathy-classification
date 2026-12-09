import pytest
import torch
from torch import nn

from src import evaluate
from src.data.loaders import DataConfig, build_dataloaders


def test_decode_regression_assigns_exact_boundaries_to_higher_grade():
    scores = torch.tensor([0.49, 0.5, 1.49, 1.5, 2.49, 2.5, 3.49, 3.5])
    assert evaluate.decode_regression(scores).tolist() == [0, 1, 1, 2, 2, 3, 3, 4]


def test_decode_regression_bounds_out_of_range_scores():
    assert evaluate.decode_regression(torch.tensor([-12.0, 11.0])).tolist() == [0, 4]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_decode_regression_rejects_nonfinite_scores(score):
    with pytest.raises(ValueError, match="finite"):
        evaluate.decode_regression(torch.tensor([score]))


def test_regression_inference_retains_order_labels_and_raw_scores(image_data):
    root, manifest = image_data
    loader = build_dataloaders(DataConfig(manifest_path=manifest, batch_size=2), root)["val"]

    class FixedRegressor(nn.Module):
        def forward(self, images):
            return torch.tensor([[2.5], [5.0]])

    assert evaluate.predict_partition(
        FixedRegressor(), loader, device="cpu", objective="regression"
    ) == [
        {"image_id": "val_0", "label": 3, "prediction": 3, "score": 2.5},
        {"image_id": "val_1", "label": 4, "prediction": 4, "score": 5.0},
    ]


def classification_row(image_id, label, probabilities):
    return dict(
        zip(
            evaluate.PREDICTION_COLUMNS,
            (image_id, label, probabilities.index(max(probabilities)), *probabilities),
            strict=True,
        )
    )


@pytest.fixture
def members():
    first = [
        classification_row("a", 1, [0.6, 0.4, 0.0, 0.0, 0.0]),
        classification_row("b", 2, [0.0, 0.0, 1.0, 0.0, 0.0]),
    ]
    second = [
        classification_row("b", 2, [0.0, 0.0, 0.0, 0.0, 1.0]),
        classification_row("a", 1, [0.0, 1.0, 0.0, 0.0, 0.0]),
    ]
    return [first, second, first, first]


def test_ensemble_averages_probabilities_by_id_in_first_members_order(members):
    rows = evaluate.ensemble_predictions(members)
    assert rows == evaluate.ensemble_predictions([members[0], members[1][::-1], *members[2:]])
    assert [row["image_id"] for row in rows] == ["a", "b"]
    assert [row["label"] for row in rows] == [1, 2]
    assert [row["prediction"] for row in rows] == [1, 2]
    assert [rows[0]["p0"], rows[0]["p1"]] == pytest.approx([0.45, 0.55])
    assert [rows[1]["p2"], rows[1]["p4"]] == pytest.approx([0.75, 0.25])


def test_frozen_pair_uses_equal_weights_and_breaks_probability_ties_down(members):
    rows = evaluate.ensemble_predictions(members[:2])
    assert [row["image_id"] for row in rows] == ["a", "b"]
    assert [row["prediction"] for row in rows] == [1, 2]
    assert [rows[1]["p2"], rows[1]["p4"]] == [0.5, 0.5]


def test_final_expected_grade_breaks_half_ties_up():
    from src.final_evaluation import decode

    probabilities = [0.5, 0.5, 0.0, 0.0, 0.0]
    assert decode(probabilities, expected_grade=True) == 1
    assert decode(probabilities, expected_grade=False) == 0


@pytest.mark.parametrize("member_index", [0, 1])
@pytest.mark.parametrize("problem", ["missing", "extra", "duplicate", "label"])
def test_ensemble_rejects_mismatched_ids_and_labels(members, member_index, problem):
    member = members[member_index].copy()
    if problem == "missing":
        member.pop()
    elif problem == "extra":
        member.append({**member[0], "image_id": "c"})
    elif problem == "duplicate":
        member.append(member[0])
    else:
        member[0] = {**member[0], "label": 4}
    members[member_index] = member
    with pytest.raises(ValueError, match="image ID|label"):
        evaluate.ensemble_predictions(members)


def test_expected_grade_weights_each_grade_by_its_probability():
    probabilities = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],  # expected 0.0 -> grade 0
            [0.0, 0.0, 0.5, 0.0, 0.5],  # expected 3.0 -> grade 3 (argmax would say 2)
            [0.0, 0.0, 0.5, 0.5, 0.0],  # expected 2.5 -> grade 3 (ties go up)
            [0.0, 0.0, 0.0, 0.1, 0.9],  # expected 3.9 -> grade 4
        ]
    )
    assert evaluate._decode_expected_grade_tensor(probabilities).tolist() == [0, 3, 3, 4]


def test_classification_inference_can_use_expected_grade(image_data):
    root, manifest = image_data
    loader = build_dataloaders(DataConfig(manifest_path=manifest, batch_size=2), root)["val"]

    class FixedClassifier(nn.Module):
        def forward(self, images):
            # Grades 2 and 4 equally likely: argmax picks 2, expected grade is 3.
            logits = torch.full((len(images), 5), -1000.0)
            logits[:, 2] = logits[:, 4] = 0.0
            return logits

    def predictions(decode):
        rows = evaluate.predict_partition(
            FixedClassifier(), loader, device="cpu", objective="classification", decode=decode
        )
        return [row["prediction"] for row in rows]

    assert predictions("argmax") == [2, 2]
    assert predictions("expected_grade") == [3, 3]


def test_expected_grade_is_rejected_for_regression(image_data):
    root, manifest = image_data
    loader = build_dataloaders(DataConfig(manifest_path=manifest, batch_size=2), root)["val"]
    with pytest.raises(ValueError, match="decode"):
        evaluate.predict_partition(
            nn.Identity(), loader, device="cpu", objective="regression", decode="expected_grade"
        )
