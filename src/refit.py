"""Refit a selected CV recipe for a fixed budget on every development fold."""

import argparse
import json
import platform
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
import wandb
from filelock import FileLock
from timm.scheduler import CosineLRScheduler
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import RetinalDataset
from src.data.splits import FOLDS, read_manifest
from src.data.transforms import get_transforms
from src.metrics import GRADES
from src.models import build_model
from src.train import (
    ADAMW_BETAS,
    ADAMW_EPS,
    WARMUP_START_FRACTION,
    _git_metadata,
    _manifest_record,
    _resolve_device,
    _train_epoch,
)
from src.training.checkpoints import (
    SCHEMA_VERSION,
    atomic_output,
    capture_rng,
    restore_rng,
    save_checkpoint,
    write_csv,
)
from src.training.config import FINAL_LEARNING_RATE
from src.training.corn import CORN_OUTPUTS, CornLoss
from src.training.losses import FocalLoss, make_class_weights


def _selected_settings(cv_dir: Path) -> tuple[dict, dict]:
    cv = json.loads((cv_dir / "cv.json").read_text(encoding="utf-8"))
    runs = [
        json.loads((cv_dir / f"fold-{fold.lower()}" / "run.json").read_text(encoding="utf-8"))
        for fold in FOLDS
    ]
    first = runs[0]
    for run in runs[1:]:
        for key in ("experiment", "data", "optimizer", "schedule"):
            if run["settings"].get(key) != first["settings"].get(key):
                raise ValueError(f"Selected CV folds disagree on {key}")
        if run["prediction_rule"] != first["prediction_rule"]:
            raise ValueError("Selected CV folds disagree on their prediction rule")
    return cv, first


def _build_loss(
    objective: str,
    weight_rule: str | None,
    labels: list[int],
    device: torch.device,
    *,
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.0,
):
    if objective not in ("classification", "corn"):
        raise ValueError(f"Unsupported refit loss: {objective}, class weights {weight_rule}")
    weights = make_class_weights(weight_rule or "none", labels)
    tensor = torch.tensor(weights, dtype=torch.float32, device=device) if weights else None
    if objective == "corn":
        return CornLoss(tensor), CORN_OUTPUTS, weights
    if focal_gamma:
        loss = FocalLoss(focal_gamma, weight=tensor, label_smoothing=label_smoothing)
    else:
        loss = nn.CrossEntropyLoss(weight=tensor, label_smoothing=label_smoothing)
    return loss, len(GRADES), weights


def _write_report(output_dir: Path, state: dict, *, complete: bool) -> dict:
    history = state["history"]
    report = {
        **state["run"],
        "epochs_completed": state["epoch"],
        "global_step": state["global_step"],
        "duration_seconds": sum(row["duration_seconds"] for row in history),
        "latest_checkpoint": "last.pt",
        "final_checkpoint": "final.pt" if complete else None,
    }
    write_csv(output_dir / "history.csv", tuple(history[0]), history)
    with atomic_output(output_dir / "run.json") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def train_refit(
    cv_dir: Path,
    manifest_path: Path,
    image_root: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    resume: bool = False,
    on_epoch: Callable[[dict], None] | None = None,
) -> dict:
    """Use the effective recipe recorded by the CV run and save its final epoch."""
    cv, selected = _selected_settings(cv_dir)
    manifest = _manifest_record(manifest_path)
    if cv["manifest_sha256"] != manifest["sha256"]:
        raise ValueError("Refit manifest differs from the selected CV manifest")

    # The shared parser validates fold assignments. Either development partition
    # it returns belongs in training here, and the held-out rows are discarded.
    samples = [
        replace(sample, split="train")
        for sample in read_manifest(manifest_path, fold=FOLDS[0])
        if sample.split != "test"
    ]
    settings = selected["settings"]
    recipe = settings["experiment"]
    data = settings["data"]
    seed = data["seed"]
    epochs = recipe["epochs"]
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Refit requires a positive fixed epoch budget")
    device = _resolve_device(device)
    random.seed(seed)
    torch.manual_seed(seed)
    transform = get_transforms(
        train=True,
        image_size=data["image_size"],
        horizontal_flip=data.get("horizontal_flip", 0.5),
        vertical_flip=data.get("vertical_flip", 0.5),
        rotation_degrees=data.get("rotation_degrees", 15.0),
        extra_augmentation=data.get("extra_augmentation", "none"),
    )
    loader = DataLoader(
        RetinalDataset(samples, image_root, "train", transform, data["image_suffix"]),
        batch_size=data["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    objective = recipe["objective"]
    focal_gamma = recipe.get("focal_gamma", 0.0)
    criterion, num_outputs, class_weights = _build_loss(
        objective,
        recipe.get("class_weights"),
        [sample.label for sample in samples],
        device,
        focal_gamma=focal_gamma,
        label_smoothing=recipe.get("label_smoothing", 0.0)
        if focal_gamma or recipe["model"] == "mobilenet_v3_small"
        else 0.0,
    )
    run = {
        "source_cv": str(cv_dir),
        "source_cv_mean_qwk": cv.get("mean_val_qwk"),
        "source_cv_commit": cv.get("git_commit"),
        "settings": {
            key: settings[key]
            for key in ("experiment", "data", "optimizer", "schedule")
            if key in settings
        },
        "manifest": {**manifest, "development_folds": list(FOLDS)},
        "train_images": len(samples),
        "image_root": str(image_root),
        "class_weights": class_weights,
        "prediction_rule": selected["prediction_rule"],
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.machine(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "initial_weights": selected.get("weights"),
        "git": _git_metadata(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".run.lock"
    latest = output_dir / "last.pt"
    with FileLock(lock, timeout=0):
        if resume:
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["run"] != run:
                raise ValueError("Refit resume requires the same settings, data, code and device")
        else:
            if any(path != lock for path in output_dir.iterdir()):
                raise ValueError("Use an empty output directory or pass --resume")
            state = {"epoch": 0, "global_step": 0, "history": [], "run": run}
        model = build_model(
            name=recipe["model"],
            pretrained=recipe["pretrained"] and not resume,
            num_outputs=num_outputs,
            head_dropout=recipe.get("head_dropout", 0.0),
            classifier_dropout=recipe.get("classifier_dropout", recipe.get("dropout")),
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=recipe["learning_rate"],
            weight_decay=recipe["weight_decay"],
            betas=ADAMW_BETAS,
            eps=ADAMW_EPS,
        )
        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=(epochs - 1) * len(loader) or 2,
            lr_min=FINAL_LEARNING_RATE,
            warmup_t=len(loader) - 1,
            warmup_lr_init=recipe["learning_rate"] * WARMUP_START_FRACTION,
            warmup_prefix=True,
            t_in_epochs=False,
        )
        if resume:
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            restore_rng(state["rng"], device, {"train": loader})

        print(
            f"{recipe['model']}: {len(samples)} development images, {epochs} epochs on {device}",
            flush=True,
        )
        for epoch in range(state["epoch"] + 1, epochs + 1):
            started = perf_counter()
            updates = _train_epoch(
                model,
                loader,
                optimizer,
                scheduler,
                device,
                state["global_step"],
                objective=objective,
                criterion=criterion,
                class_weights=torch.tensor(class_weights) if class_weights else None,
            )
            row = {"epoch": epoch, **updates, "duration_seconds": perf_counter() - started}
            state = {
                "schema_version": SCHEMA_VERSION,
                "epoch": epoch,
                "model": recipe["model"],
                "objective": objective,
                "num_outputs": num_outputs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "rng": capture_rng(device, {"train": loader}),
                "run": run,
                "global_step": updates["global_step"],
                "history": [*state["history"], row],
            }
            save_checkpoint(latest, state)
            _write_report(output_dir, state, complete=False)
            print(f"Epoch {epoch}/{epochs}  train loss {row['train_loss']:.5f}", flush=True)
            if on_epoch is not None:
                on_epoch(row.copy())

        keys = ("schema_version", "epoch", "model", "objective", "num_outputs", "model_state_dict")
        save_checkpoint(output_dir / "final.pt", {key: state[key] for key in keys})
        return _write_report(output_dir, state, complete=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-dir", type=Path, required=True)
    parser.add_argument("--manifest", dest="manifest_path", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with wandb.init(
        name=args.output_dir.name,
        job_type="development-refit",
        config={"source_cv": str(args.cv_dir), "device": args.device},
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    ) as run:
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        report = train_refit(**vars(args), on_epoch=run.log)
        run.config.update({"refit_settings": report["settings"], "manifest": report["manifest"]})


if __name__ == "__main__":
    main()
