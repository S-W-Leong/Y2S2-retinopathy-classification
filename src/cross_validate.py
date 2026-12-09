"""Track one five-fold development experiment in W&B."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import mean

import wandb

from src.data.loaders import load_data_config
from src.data.splits import FOLDS
from src.train import train_run
from src.training.checkpoints import atomic_output
from src.training.config import load_train_config


def _log_fold_epoch(run: wandb.Run, prefix: str, row: dict) -> None:
    run.log(
        {
            f"{prefix}/{name}": row[name]
            for name in (
                "epoch",
                "train_loss",
                "val_loss",
                "val_qwk",
                "val_macro_f1",
                "val_accuracy",
            )
        }
        | {f"{prefix}/learning_rate": row["last_lr"]}
    )


def cross_validate(
    config_path: str | Path,
    *,
    output_dir: str | Path,
    resume: bool = False,
    wandb_run: wandb.Run | None = None,
    **training_options,
) -> dict:
    """Compare fold checkpoints using the unweighted mean of their validation QWKs."""
    output_dir = Path(output_dir).expanduser().resolve()
    reports = {}
    for fold in FOLDS:
        fold_dir = output_dir / f"fold-{fold.lower()}"
        on_epoch = None
        if wandb_run is not None:
            prefix = f"fold_{fold.lower()}"
            wandb_run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/epoch")
            on_epoch = partial(_log_fold_epoch, wandb_run, prefix)
        reports[fold] = train_run(
            config_path,
            fold=fold,
            output_dir=fold_dir,
            resume=resume and (fold_dir / "last.pt").is_file(),
            on_epoch=on_epoch,
            **training_options,
        )
        settings = reports[fold]["settings"]
        if wandb_run is not None and "class_weights" in settings:
            wandb_run.config.update(
                {
                    f"{prefix}_{key}": settings[key]
                    for key in ("training_grade_counts", "class_weights")
                }
            )

    fold_qwk = {fold: run["best"]["qwk"] for fold, run in reports.items()}
    first_run = reports[FOLDS[0]]
    manifest = first_run["manifest"]
    report = {
        "fold_qwk": fold_qwk,
        "mean_val_qwk": mean(fold_qwk.values()),
        "duration_seconds": sum(run["duration_seconds"] for run in reports.values()),
        "git_commit": first_run["git"]["commit"],
        "dataset": manifest["dataset"],
        "split_version": manifest["split_version"],
        "manifest_sha256": manifest["sha256"],
    }
    with atomic_output(output_dir / "cv.json") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def _track_experiment(options: dict) -> dict:
    experiment = load_train_config(options["config_path"])
    if (head_dropout := options.get("head_dropout")) is not None:
        experiment = replace(experiment, head_dropout=head_dropout)
    data = load_data_config(experiment.data_config)
    settings = experiment.run_settings()
    settings.pop("data_config")
    if options["epochs"] is not None:
        settings["epochs"] = options["epochs"]
    seed = options["seed"]
    settings["seed"] = data.seed if seed is None else seed
    settings["horizontal_flip"] = data.horizontal_flip
    settings["vertical_flip"] = data.vertical_flip
    settings["rotation_degrees"] = data.rotation_degrees
    settings["extra_augmentation"] = data.extra_augmentation
    for option in ("brightness_jitter", "brightness", "contrast", "zoom"):
        if value := getattr(data, option):
            settings[option] = value
    with wandb.init(
        config=settings,
        group=experiment.model,
        job_type="cross-validation",
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    ) as run:
        # A sweep supplies optimizer settings through run.config.
        options["learning_rate"] = run.config.learning_rate
        options["weight_decay"] = run.config.weight_decay
        options["output_dir"] = options["output_dir"] or Path("outputs/cv") / run.id
        report = cross_validate(**options, wandb_run=run)
        provenance = ("git_commit", "dataset", "split_version", "manifest_sha256")
        run.config.update({key: report[key] for key in provenance})
        run.log(
            {
                "mean_val_qwk": report["mean_val_qwk"],
                "duration_seconds": report["duration_seconds"],
                **{f"fold_{fold.lower()}_qwk": qwk for fold, qwk in report["fold_qwk"].items()},
            }
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", required=True, type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--head-dropout", type=float, help="DeiT-Tiny classifier dropout rate")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    options = vars(parser.parse_args())
    if options["resume"] and options["output_dir"] is None:
        parser.error("Specify the original --output-dir when resuming an experiment")
    try:
        report = _track_experiment(options)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
