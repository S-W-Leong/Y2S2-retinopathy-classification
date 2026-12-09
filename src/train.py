"""Train a named grading experiment and select its checkpoint on validation QWK."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from filelock import FileLock, Timeout
from timm.scheduler import CosineLRScheduler
from torch import nn
from torch.utils.data import DataLoader

from src.data.loaders import DataConfig, build_dataloaders, load_data_config
from src.data.splits import FOLDS
from src.evaluate import REGRESSION_BOUNDARIES, evaluate_partition
from src.metrics import GRADES, score_grades
from src.models import DEIT_WEIGHTS, PRETRAINED_WEIGHTS, build_model
from src.training.checkpoints import (
    SCHEMA_VERSION,
    capture_rng,
    restore_rng,
    save_best,
    save_checkpoint,
    write_run_reports,
)
from src.training.config import FINAL_LEARNING_RATE, TrainConfig, load_train_config
from src.training.corn import CORN_OUTPUTS, CornLoss, corn_target_count
from src.training.losses import (
    SMOOTH_L1_BETA,
    FocalLoss,
    OrdinalCrossEntropyLoss,
    build_criterion,
    count_grades,
    make_class_weights,
)

ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1e-8
WARMUP_START_FRACTION = 0.1


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.AdamW,
    scheduler: CosineLRScheduler,
    device: torch.device,
    global_step: int,
    *,
    objective: str,
    criterion: nn.Module,
    class_weights: torch.Tensor | None = None,
    gradient_clip_max_norm: float | None = None,
) -> dict:
    model.train()
    regression = objective == "regression"
    corn = objective == "corn"
    loss_sum = 0.0
    weight_sum = 0.0
    first_lr = None
    for images, labels in loader:
        if corn:
            batch_weight = corn_target_count(labels, class_weights)
        elif class_weights is not None:
            batch_weight = class_weights[labels].sum().item()
        else:
            batch_weight = len(labels)
        scheduler.step_update(global_step)
        if first_lr is None:
            first_lr = optimizer.param_groups[0]["lr"]
        global_step += 1
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        if regression:
            outputs = outputs.squeeze(1)
            labels = labels.to(dtype=outputs.dtype)
        loss = criterion(outputs, labels)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError(f"Non-finite training loss at optimizer update {global_step}")
        loss.backward()
        if gradient_clip_max_norm is not None:
            nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip_max_norm, error_if_nonfinite=True
            )
        optimizer.step()
        loss_sum += value * batch_weight
        weight_sum += batch_weight
    return {
        "global_step": global_step,
        "first_lr": first_lr,
        "last_lr": optimizer.param_groups[0]["lr"],
        "train_loss": loss_sum / weight_sum,
    }


def _resolve_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Device {name!r} is unavailable (choose cpu, mps, or cuda)")


def _manifest_record(path: Path) -> dict:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    dataset = split_version = None
    metadata_path = path.with_suffix(".metadata.json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("artifact_sha256", {}).get("manifest") != digest:
            raise ValueError(f"Manifest does not match its provenance metadata: {path}")
        source = metadata["source"]
        dataset = {"id": source["kaggle_handle"], "version": source["version"]}
        split_version = path.stem
    return {"path": str(path), "sha256": digest, "split_version": split_version, "dataset": dataset}


def _git_metadata() -> dict:
    def git(*args):
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _run_metadata(
    config_path: Path,
    config: TrainConfig,
    data: DataConfig,
    device: torch.device,
    output_dir: Path,
    manifest: dict,
    updates_per_epoch: int,
) -> dict:
    packages = [
        "torch",
        "torchvision",
        "Pillow",
        "PyYAML",
        "scikit-learn",
        "numpy",
        "scipy",
        "filelock",
        "timm",
    ]
    if config.model in DEIT_WEIGHTS:
        packages.extend(["huggingface-hub", "safetensors"])
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
    regression = config.objective == "regression"
    data_settings = asdict(data)
    for option in ("brightness_jitter", "brightness", "contrast", "zoom"):
        if not data_settings[option]:
            del data_settings[option]
    return {
        "run_id": output_dir.name,
        "config_path": str(config_path),
        "settings": {
            "experiment": config.run_settings(),
            "data": {
                **data_settings,
                "manifest_path": str(data.manifest_path),
                "image_root": str(data.image_root),
            },
            "optimizer": {"name": "AdamW", "betas": list(ADAMW_BETAS), "eps": ADAMW_EPS},
            "schedule": {
                "name": "linear_warmup_cosine",
                "warmup_epochs": 1,
                "warmup_start_fraction": WARMUP_START_FRACTION,
                "final_lr": FINAL_LEARNING_RATE,
            },
            "loss": {
                "classification": "cross_entropy",
                "regression": "smooth_l1",
                "corn": "corn",
            }[config.objective],
            **({"loss_beta": SMOOTH_L1_BETA} if regression else {}),
            "precision": "float32",
        },
        "manifest": manifest,
        "weights": PRETRAINED_WEIGHTS[config.model] if config.pretrained else None,
        "prediction_rule": _prediction_rule(config),
        "git": _git_metadata(),
        "device": str(device),
        "hardware": hardware,
        "platform": platform.platform(),
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in packages},
        },
        "updates_per_epoch": updates_per_epoch,
    }


def _prediction_rule(config: TrainConfig) -> str | dict:
    """Describe how model outputs became grades, for run.json."""
    if config.objective != "regression" and config.decode == "argmax":
        return config.prediction_rule
    # Regression scores and expected grades are both cut at the same boundaries.
    name = "thresholds" if config.objective == "regression" else "expected_grade"
    return {
        "name": name,
        "boundaries": list(REGRESSION_BOUNDARIES),
        "boundary_tie": "higher_grade",
    }


def _validate_resume(state: dict, run: dict, output_dir: Path) -> None:
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported training checkpoint format")
    previous = state["run"]
    if previous["manifest"] != run["manifest"]:
        raise ValueError("Cannot resume with a changed manifest or dataset identity")
    if previous["git"]["commit"] != run["git"]["commit"]:
        raise ValueError("Cannot resume after changing the Git revision")
    # Only DeiT runs recorded timm before it became the shared scheduler.
    versions = {"timm": run["versions"]["timm"], **previous["versions"]}
    if versions != run["versions"]:
        raise ValueError("Cannot resume with an incompatible configuration (versions)")
    # Older checkpoints stored defaults for these settings implicitly.
    settings = previous["settings"]
    previous = {
        **previous,
        "settings": {
            **settings,
            "experiment": {
                "head_dropout": 0.0,
                "prediction_rule": "argmax",
                **settings["experiment"],
            },
            "data": {"extra_augmentation": "none", **settings["data"]},
        },
    }
    for key in ("settings", "weights", "device", "updates_per_epoch"):
        if previous[key] != run[key]:
            raise ValueError(f"Cannot resume with an incompatible configuration ({key})")
    if state["global_step"] != state["epoch"] * previous["updates_per_epoch"]:
        raise ValueError("Checkpoint update does not match its saved epoch")
    best = state["best"]
    if best and any(
        not (output_dir / best[key]).is_file() for key in ("checkpoint", "predictions")
    ):
        raise ValueError("The selected checkpoint or its validation predictions are missing")


def train_run(
    config_path: str | Path,
    *,
    output_dir: str | Path,
    image_root: str | Path | None = None,
    device: str = "cpu",
    seed: int | None = None,
    fold: str | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    head_dropout: float | None = None,
    epochs: int | None = None,
    resume: bool = False,
    on_epoch: Callable[[dict], None] | None = None,
) -> dict:
    """Run or resume the training budget, reporting each newly saved epoch to on_epoch."""
    config_path = Path(config_path).expanduser().resolve()
    config = load_train_config(config_path)
    overrides = {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "head_dropout": head_dropout,
    }
    config = replace(
        config, **{key: value for key, value in overrides.items() if value is not None}
    )
    data = load_data_config(config.data_config)
    if config.model in DEIT_WEIGHTS and data.image_size != 224:
        raise ValueError(f"{config.model} requires image_size: 224")
    if seed is not None:
        data = replace(data, seed=seed)
    if image_root is not None:
        data = replace(data, image_root=Path(image_root).expanduser().resolve())
    device = _resolve_device(device)
    manifest = _manifest_record(data.manifest_path)
    if fold is not None:
        manifest["validation_fold"] = fold
    output_dir = Path(output_dir).expanduser().resolve()
    if not resume:
        output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "last.pt"
    lock_path = output_dir / ".run.lock"
    if resume and not latest_path.is_file():
        raise ValueError("Cannot resume without last.pt in the run directory")

    try:
        with FileLock(lock_path, timeout=0):
            if not resume and any(path != lock_path for path in output_dir.iterdir()):
                raise ValueError("Use an empty output directory or pass --resume")
            loaders = build_dataloaders(data, fold=fold)
            run = _run_metadata(
                config_path,
                config,
                data,
                device,
                output_dir,
                manifest,
                len(loaders["train"]),
            )
            if config.class_weights != "none":
                train_labels = [sample.label for sample in loaders["train"].dataset.samples]
                run["settings"].update(
                    loss="weighted_corn"
                    if config.objective == "corn"
                    else "weighted_cross_entropy",
                    training_grade_counts=count_grades(train_labels),
                    class_weights=make_class_weights(config.class_weights, train_labels),
                )
            elif config.class_weighting is not None:
                counts = Counter(sample.label for sample in loaders["train"].dataset.samples)
                grade_counts = [counts[grade] for grade in GRADES]
                if config.class_weighting == "balanced":
                    samples_per_grade = sum(grade_counts) / len(GRADES)
                    weights = [
                        samples_per_grade / count if count else 0.0 for count in grade_counts
                    ]
                else:
                    largest = max(grade_counts)
                    weights = [
                        math.sqrt(largest / count) if count else 0.0 for count in grade_counts
                    ]
                run["settings"].update(
                    loss="weighted_cross_entropy",
                    training_grade_counts=grade_counts,
                    class_weights=weights,
                )
            if config.ordinal_loss_weight:
                run["settings"]["loss"] += "_with_ordinal_penalty"
            if config.focal_gamma:
                run["settings"].update(loss="focal", validation_loss="cross_entropy")
            return _fit(config, device, loaders, output_dir, run, resume, on_epoch)
    except Timeout as error:
        raise ValueError(f"A training process already owns {output_dir}") from error


def _fit(
    config: TrainConfig,
    device: torch.device,
    loaders: dict[str, DataLoader],
    output_dir: Path,
    run: dict,
    resume: bool,
    on_epoch: Callable[[dict], None] | None,
) -> dict:
    latest_path = output_dir / "last.pt"
    if resume:
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        _validate_resume(state, run, output_dir)
    else:
        state = {
            "epoch": 0,
            "global_step": 0,
            "history": [],
            "best": None,
            "val_metrics": None,
            "run": run,
        }

    if config.objective == "corn":
        num_outputs, val_criterion = CORN_OUTPUTS, CornLoss()
    elif config.objective == "regression":
        num_outputs, val_criterion = 1, build_criterion(config.objective)
    else:
        num_outputs, val_criterion = len(GRADES), build_criterion(config.objective)
    class_weights = None
    train_criterion = val_criterion
    if "class_weights" in run["settings"]:
        class_weights = torch.tensor(run["settings"]["class_weights"], dtype=torch.float32)
    if config.objective == "corn" and class_weights is not None:
        train_criterion = CornLoss(class_weights).to(device)
    elif config.focal_gamma:
        train_criterion = FocalLoss(
            config.focal_gamma, weight=class_weights, label_smoothing=config.label_smoothing
        ).to(device)
    elif class_weights is not None or config.label_smoothing or config.ordinal_loss_weight:
        loss_options = {"weight": class_weights, "label_smoothing": config.label_smoothing}
        if config.ordinal_loss_weight:
            train_criterion = OrdinalCrossEntropyLoss(config.ordinal_loss_weight, **loss_options)
        else:
            train_criterion = nn.CrossEntropyLoss(**loss_options)
        train_criterion = train_criterion.to(device)
    model = build_model(
        config.model,
        pretrained=config.pretrained and not resume,
        num_outputs=num_outputs,
        head_dropout=config.head_dropout,
        classifier_dropout=config.classifier_dropout,
        pooling=config.pooling,
        gem_p_init=config.gem_p_init,
    ).to(device)
    parameters = model.parameters()
    if config.backbone_learning_rate is not None:
        classifier_parameters = list(model.classifier.parameters())
        classifier_ids = {id(parameter) for parameter in classifier_parameters}
        backbone_parameters = [
            parameter for parameter in model.parameters() if id(parameter) not in classifier_ids
        ]
        # timm applies lr_scale throughout warmup and cosine decay.
        parameters = [
            {"params": classifier_parameters, "name": "classifier"},
            {
                "params": backbone_parameters,
                "name": "backbone",
                "lr_scale": config.backbone_learning_rate / config.learning_rate,
            },
        ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=ADAMW_BETAS,
        eps=ADAMW_EPS,
    )
    steps_per_epoch = len(loaders["train"])
    decay_updates = (config.epochs - 1) * steps_per_epoch
    # The last update of epoch one is both the warm-up endpoint and cosine index zero.
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=decay_updates or 2,
        lr_min=FINAL_LEARNING_RATE,
        warmup_t=steps_per_epoch - 1,
        warmup_lr_init=config.learning_rate * WARMUP_START_FRACTION,
        warmup_prefix=True,
        t_in_epochs=False,
    )
    if resume:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        restore_rng(state["rng"], device, loaders)
    report = write_run_reports(output_dir, state)

    for epoch in range(state["epoch"] + 1, config.epochs + 1):
        started = perf_counter()
        updates = _train_epoch(
            model,
            loaders["train"],
            optimizer,
            scheduler,
            device,
            state["global_step"],
            objective=config.objective,
            criterion=train_criterion,
            class_weights=class_weights,
            gradient_clip_max_norm=config.gradient_clip_max_norm,
        )
        rows, val_loss = evaluate_partition(
            model,
            loaders["val"],
            device=device,
            objective=config.objective,
            criterion=val_criterion,
            prediction_rule=config.prediction_rule,
            decode=config.decode,
        )
        metrics = score_grades([row["label"] for row in rows], [row["prediction"] for row in rows])
        history_row = {
            "epoch": epoch,
            **updates,
            "val_loss": val_loss,
            "val_qwk": metrics["qwk"],
            "val_macro_f1": metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"],
            "duration_seconds": perf_counter() - started,
        }
        checkpoint = {
            "schema_version": SCHEMA_VERSION,
            "epoch": epoch,
            "model": config.model,
            "objective": config.objective,
            "num_outputs": num_outputs,
            "model_state_dict": model.state_dict(),
        }
        best = state["best"]
        if metrics["qwk"] is not None and (best is None or metrics["qwk"] > best["qwk"]):
            best = save_best(output_dir, checkpoint, rows, metrics)
        state = {
            **checkpoint,
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": updates["global_step"],
            "rng": capture_rng(device, loaders),
            "history": [*state["history"], history_row],
            "best": best,
            "val_metrics": metrics,
            "run": state["run"],
        }
        # last.pt commits the epoch and identifies its durable best pair.
        save_checkpoint(latest_path, state)
        report = write_run_reports(output_dir, state)
        if on_epoch is not None:
            on_epoch(history_row.copy())
        print(
            f"Epoch {epoch}/{config.epochs}  train loss {updates['train_loss']:.5f}"
            f"  validation QWK {metrics['qwk']}",
            flush=True,
        )

    if state["best"] is None:
        raise ValueError("No epoch produced a finite validation QWK")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", required=True, type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold", choices=FOLDS, help="Development fold used for validation")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--head-dropout", type=float, help="DeiT-Tiny classifier dropout rate")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    try:
        report = train_run(**vars(parser.parse_args()))
    except KeyboardInterrupt:
        parser.exit(130, "Training interrupted. Use --resume if an epoch was saved.\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report["best"], allow_nan=False))


if __name__ == "__main__":
    main()
