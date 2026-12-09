"""Validate a named experiment before building its loaders or model."""

import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import yaml

from src.evaluate import DECODE_OPTIONS
from src.models import DEFAULT_GEM_P, DEIT_WEIGHTS, PRETRAINED_WEIGHTS, validate_pooling
from src.training.losses import CLASS_WEIGHT_OPTIONS

FINAL_LEARNING_RATE = 1e-6


@dataclass(frozen=True)
class TrainConfig:
    data_config: Path
    model: str
    pretrained: bool = True
    objective: str = "classification"
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    head_dropout: float = 0.0
    prediction_rule: str = "argmax"
    class_weighting: str | None = None
    classifier_dropout: float | None = None
    label_smoothing: float = 0.0
    pooling: str = "avg"
    gem_p_init: float | None = None
    backbone_learning_rate: float | None = None
    ordinal_loss_weight: float = 0.0
    gradient_clip_max_norm: float | None = None
    class_weights: str = "none"
    decode: str = "argmax"
    focal_gamma: float = 0.0

    def __post_init__(self):
        if not isinstance(self.data_config, (str, Path)) or not str(self.data_config).strip():
            raise ValueError("data_config must be a nonempty path")
        if not isinstance(self.model, str) or self.model not in PRETRAINED_WEIGHTS:
            raise ValueError(f"Unknown model: {self.model!r}")
        if type(self.pretrained) is not bool:
            raise ValueError("pretrained must be a boolean")
        if self.objective not in ("classification", "regression", "corn"):
            raise ValueError("objective must be classification, regression, or corn")
        if self.prediction_rule not in ("argmax", "expected_grade"):
            raise ValueError("prediction_rule must be argmax or expected_grade")
        if self.objective == "regression" and self.prediction_rule == "expected_grade":
            raise ValueError("prediction_rule expected_grade requires classification or CORN")
        if self.class_weighting not in (None, "inverse_sqrt", "balanced"):
            raise ValueError("class_weighting must be null, inverse_sqrt, or balanced")
        if self.class_weighting is not None and self.objective != "classification":
            raise ValueError("class_weighting requires the classification objective")
        if type(self.label_smoothing) not in (int, float) or not 0 <= self.label_smoothing <= 1:
            raise ValueError("label_smoothing must be a number in [0, 1]")
        if self.label_smoothing and self.objective != "classification":
            raise ValueError("label_smoothing requires the classification objective")
        if self.ordinal_loss_weight and self.objective != "classification":
            raise ValueError("ordinal_loss_weight requires the classification objective")
        if (
            type(self.focal_gamma) not in (int, float)
            or not math.isfinite(self.focal_gamma)
            or self.focal_gamma < 0
        ):
            raise ValueError("focal_gamma must be a finite number >= 0")
        if self.focal_gamma and self.objective != "classification":
            raise ValueError("focal_gamma requires the classification objective")
        if self.focal_gamma and self.ordinal_loss_weight:
            raise ValueError("Choose either focal_gamma or ordinal_loss_weight")
        validate_pooling(self.model, self.pooling, self.gem_p_init)
        if self.classifier_dropout is not None:
            if self.model not in ("efficientnet_b0", "mobilenet_v3_small"):
                raise ValueError(
                    "classifier_dropout requires efficientnet_b0 or mobilenet_v3_small"
                )
            if (
                type(self.classifier_dropout) not in (int, float)
                or not 0 <= self.classifier_dropout < 1
            ):
                raise ValueError("classifier_dropout must be a number in [0, 1)")
        if self.class_weights not in CLASS_WEIGHT_OPTIONS:
            raise ValueError("class_weights must be none, balanced or sqrt")
        if self.class_weights != "none" and self.class_weighting is not None:
            raise ValueError("Choose either class_weights or class_weighting")
        if self.class_weights != "none" and self.objective == "regression":
            raise ValueError("class_weights only works with objective: classification or corn")
        if self.decode not in DECODE_OPTIONS:
            raise ValueError("decode must be argmax or expected_grade")
        if self.decode != "argmax" and self.prediction_rule != "argmax":
            raise ValueError("Choose either decode or prediction_rule")
        if self.decode != "argmax" and self.objective != "classification":
            raise ValueError("decode only works with objective: classification")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if self.gradient_clip_max_norm is not None and (
            type(self.gradient_clip_max_norm) not in (int, float)
            or not math.isfinite(self.gradient_clip_max_norm)
            or self.gradient_clip_max_norm <= 0
        ):
            raise ValueError("gradient_clip_max_norm must be a positive finite number")
        if self.backbone_learning_rate is not None:
            if self.model != "efficientnet_b0":
                raise ValueError("backbone_learning_rate requires efficientnet_b0")
            if (
                type(self.backbone_learning_rate) not in (int, float)
                or not math.isfinite(self.backbone_learning_rate)
                or self.backbone_learning_rate <= 0
            ):
                raise ValueError("backbone_learning_rate must be a positive finite number")
        for name, minimum in (
            ("learning_rate", FINAL_LEARNING_RATE),
            ("weight_decay", 0.0),
            ("ordinal_loss_weight", 0.0),
            ("head_dropout", 0.0),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                raise ValueError(f"{name} must be a finite number >= {minimum}")
        if self.head_dropout >= 1:
            raise ValueError("head_dropout must be less than 1")
        if self.head_dropout and self.model not in DEIT_WEIGHTS:
            raise ValueError("head_dropout is supported only for DeiT-Tiny variants")
        object.__setattr__(self, "data_config", Path(self.data_config).expanduser())

    def run_settings(self) -> dict:
        """Serialize settings, preserving the format of unweighted checkpoints."""
        settings = asdict(self)
        settings["data_config"] = str(self.data_config)
        if self.backbone_learning_rate is None:
            del settings["backbone_learning_rate"]
        if self.class_weights == "none":
            del settings["class_weights"]
        if self.decode == "argmax":
            del settings["decode"]
        if self.class_weighting is None:
            del settings["class_weighting"]
        if self.classifier_dropout is None:
            del settings["classifier_dropout"]
        if self.label_smoothing == 0:
            del settings["label_smoothing"]
        if self.focal_gamma == 0:
            del settings["focal_gamma"]
        if self.ordinal_loss_weight == 0:
            del settings["ordinal_loss_weight"]
        if self.gradient_clip_max_norm is None:
            del settings["gradient_clip_max_norm"]
        if self.pooling == "avg":
            del settings["pooling"]
            del settings["gem_p_init"]
        elif self.gem_p_init is None:
            settings["gem_p_init"] = DEFAULT_GEM_P
        return settings


def load_train_config(path: str | Path) -> TrainConfig:
    """Resolve the shared data YAML relative to the experiment YAML."""
    path = Path(path).expanduser().resolve()
    try:
        with path.open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Training configuration must be a YAML mapping")
    unknown = set(values) - {field.name for field in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown training configuration fields: {', '.join(map(str, unknown))}")
    try:
        config = TrainConfig(**values)
    except TypeError as error:
        raise ValueError(f"Invalid training configuration: {error}") from error
    return replace(config, data_config=(path.parent / config.data_config).resolve())
