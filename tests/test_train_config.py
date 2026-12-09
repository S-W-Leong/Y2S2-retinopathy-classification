from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from src.data.loaders import load_data_config
from src.training.config import load_train_config

EXPERIMENTS = Path(__file__).resolve().parents[1] / "configs" / "experiments"


@pytest.mark.parametrize(
    "model", ["resnet18", "mobilenet_v3_small", "efficientnet_b0", "deit_tiny"]
)
def test_scratch_and_transfer_recipes_for_each_architecture(model):
    config = load_train_config(EXPERIMENTS / f"{model}.yaml")
    assert config.data_config == EXPERIMENTS.parent / "data_transfer.yaml"
    assert config.model == model
    assert config.pretrained is True
    assert config.objective == "classification"
    assert "class_weighting" not in config.run_settings()
    assert "gradient_clip_max_norm" not in config.run_settings()
    assert config.epochs == 20
    assert config.learning_rate == config.weight_decay == 1e-4
    scratch = load_train_config(EXPERIMENTS / f"{model}_scratch.yaml")
    assert scratch == replace(
        config, pretrained=False, data_config=EXPERIMENTS.parent / "data.yaml"
    )
    transfer_data = load_data_config(config.data_config)
    assert (
        transfer_data.horizontal_flip,
        transfer_data.vertical_flip,
        transfer_data.rotation_degrees,
    ) == (0.5, 0.5, 15.0)
    assert load_data_config(scratch.data_config) == replace(
        transfer_data, horizontal_flip=0, vertical_flip=0, rotation_degrees=0
    )


def test_distilled_expected_grade_matches_the_argmax_training_recipe():
    control = load_train_config(EXPERIMENTS / "deit_tiny_distilled_corn.yaml")
    config = load_train_config(EXPERIMENTS / "deit_tiny_distilled_corn_expected_grade.yaml")
    assert control.prediction_rule == "argmax"
    assert config == replace(control, prediction_rule="expected_grade")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("unknown", 1),
        ("data_config", None),
        ("model", "unknown"),
        ("pretrained", "false"),
        ("objective", "ordinal"),
        ("prediction_rule", "invalid"),
        ("class_weighting", "inverse_count"),
        ("epochs", True),
        ("epochs", 0),
        ("learning_rate", 0),
        ("learning_rate", float("nan")),
        ("weight_decay", -0.1),
        ("gradient_clip_max_norm", 0.0),
        ("gradient_clip_max_norm", float("inf")),
        ("gradient_clip_max_norm", True),
        ("head_dropout", -0.1),
        ("head_dropout", 1.0),
        ("head_dropout", 0.1),
        ("class_weights", "inverse"),
        ("class_weights", None),
        ("decode", "rounded"),
    ],
)
def test_invalid_train_config(tmp_path, key, value):
    config = yaml.safe_load((EXPERIMENTS / "resnet18.yaml").read_text())
    config[key] = value
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=key):
        load_train_config(path)


def test_class_weighting_requires_classification(tmp_path):
    config = yaml.safe_load((EXPERIMENTS / "resnet18.yaml").read_text())
    config.update(objective="regression", class_weighting="inverse_sqrt")
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="class_weighting requires the classification objective"):
        load_train_config(path)


def test_baselines_default_to_unweighted_loss():
    assert load_train_config(EXPERIMENTS / "resnet18.yaml").class_weights == "none"


def test_class_weights_require_classification(tmp_path):
    config = yaml.safe_load((EXPERIMENTS / "resnet18.yaml").read_text())
    config.update(objective="regression", class_weights="balanced")
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="only works with objective"):
        load_train_config(path)


@pytest.mark.parametrize(
    ("name", "option"),
    [("resnet18_class_weighted", "balanced"), ("resnet18_class_weighted_sqrt", "sqrt")],
)
def test_class_weighted_refinements_change_only_the_loss(name, option):
    baseline = asdict(load_train_config(EXPERIMENTS / "resnet18.yaml"))
    refined = asdict(load_train_config(EXPERIMENTS / f"{name}.yaml"))
    assert baseline.pop("class_weights") == "none"
    assert refined.pop("class_weights") == option
    assert refined == baseline


def test_regression_refinement_changes_only_the_objective():
    baseline = asdict(load_train_config(EXPERIMENTS / "resnet18.yaml"))
    refined = asdict(load_train_config(EXPERIMENTS / "resnet18_regression.yaml"))
    assert baseline.pop("objective") == "classification"
    assert refined.pop("objective") == "regression"
    assert refined == baseline


def test_baselines_default_to_argmax_decoding():
    assert load_train_config(EXPERIMENTS / "resnet18.yaml").decode == "argmax"


def test_expected_grade_requires_classification(tmp_path):
    config = yaml.safe_load((EXPERIMENTS / "resnet18.yaml").read_text())
    config.update(objective="regression", decode="expected_grade")
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="decode only works"):
        load_train_config(path)


def test_expected_grade_refinement_changes_only_the_decoding():
    sqrt = asdict(load_train_config(EXPERIMENTS / "resnet18_class_weighted_sqrt.yaml"))
    refined = asdict(load_train_config(EXPERIMENTS / "resnet18_sqrt_expected_grade.yaml"))
    assert sqrt.pop("decode") == "argmax"
    assert refined.pop("decode") == "expected_grade"
    assert refined == sqrt


def test_augmentation_refinement_changes_only_the_training_augmentation():
    best = asdict(load_train_config(EXPERIMENTS / "resnet18_sqrt_expected_grade.yaml"))
    refined = asdict(load_train_config(EXPERIMENTS / "resnet18_sqrt_expected_grade_aug.yaml"))
    assert refined.pop("data_config").name == "data_aug.yaml"
    best.pop("data_config")
    assert refined == best

    shared = asdict(load_data_config(EXPERIMENTS.parent / "data_transfer.yaml"))
    augmented = asdict(load_data_config(EXPERIMENTS.parent / "data_aug.yaml"))
    changed = {key: augmented[key] for key in augmented if augmented[key] != shared[key]}
    assert changed == {"brightness": 0.2, "contrast": 0.2, "zoom": 0.1}
