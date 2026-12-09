"""Predict a finished run's validation folds again from its saved checkpoints.

Nothing is trained. Use it to check that the saved checkpoints reproduce the recorded
validation scores, or to collect a run's predictions from its best or last checkpoints.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch

from src.data.loaders import DataConfig, build_dataloaders
from src.data.splits import FOLDS
from src.evaluate import PREDICTION_COLUMNS, REGRESSION_COLUMNS, predict_partition
from src.metrics import score_grades
from src.models import build_model
from src.train import _git_metadata
from src.training.checkpoints import atomic_output, write_csv

# best = the epoch the run selected (highest validation QWK); last = the final epoch.
CHECKPOINT_OPTIONS = ("best", "last")


def predict_fold(
    fold_dir: str | Path,
    *,
    checkpoint: str = "best",
    image_root: str | Path | None = None,
    device: str = "cpu",
) -> tuple[list[dict], dict]:
    """Predict one training run's validation images again with its best or last checkpoint."""
    if checkpoint not in CHECKPOINT_OPTIONS:
        raise ValueError(f"checkpoint must be one of {', '.join(CHECKPOINT_OPTIONS)}")
    fold_dir = Path(fold_dir)
    run = json.loads((fold_dir / "run.json").read_text(encoding="utf-8"))

    # Rebuild the validation loader with the data settings the run recorded.
    data = DataConfig(**run["settings"]["data"])
    if image_root is not None:
        data = replace(data, image_root=Path(image_root).expanduser().resolve())
    if hashlib.sha256(data.manifest_path.read_bytes()).hexdigest() != run["manifest"]["sha256"]:
        raise ValueError("The split manifest has changed since this run was trained")
    loader = build_dataloaders(data, fold=run["manifest"].get("validation_fold"))["val"]

    name = run["best"]["checkpoint"] if checkpoint == "best" else "last.pt"
    saved = torch.load(fold_dir / name, map_location="cpu", weights_only=True)
    recipe = run["settings"]["experiment"]
    model = build_model(
        saved["model"],
        pretrained=False,
        num_outputs=saved["num_outputs"],
        head_dropout=recipe.get("head_dropout", 0.0),
        classifier_dropout=recipe.get("classifier_dropout", recipe.get("dropout")),
        pooling=recipe.get("pooling", "avg"),
        gem_p_init=recipe.get("gem_p_init"),
    )
    model.load_state_dict(saved["model_state_dict"])
    rows = predict_partition(
        model.to(device),
        loader,
        device=device,
        objective=saved["objective"],
        prediction_rule=recipe.get("prediction_rule", recipe.get("decoder", "argmax")),
        decode=recipe.get("decode", "argmax"),
    )
    metrics = score_grades([row["label"] for row in rows], [row["prediction"] for row in rows])
    return rows, {"epoch": saved["epoch"], **metrics}


def predict_run(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    checkpoint: str = "best",
    image_root: str | Path | None = None,
    device: str = "cpu",
) -> dict:
    """Predict every fold of a five-fold run; write one CSV per fold and summary.json."""
    run_dir = Path(run_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Use an empty output directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_qwk, fold_epoch = {}, {}
    for fold in FOLDS:
        rows, metrics = predict_fold(
            run_dir / f"fold-{fold.lower()}",
            checkpoint=checkpoint,
            image_root=image_root,
            device=device,
        )
        columns = REGRESSION_COLUMNS if "score" in rows[0] else PREDICTION_COLUMNS
        write_csv(output_dir / f"fold-{fold.lower()}.csv", columns, rows)
        fold_qwk[fold] = metrics["qwk"]
        fold_epoch[fold] = metrics["epoch"]
        print(f"Fold {fold}: epoch {metrics['epoch']}  validation QWK {metrics['qwk']}", flush=True)

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": checkpoint,
        "git": _git_metadata(),
        "fold_epoch": fold_epoch,
        "fold_qwk": fold_qwk,
        "mean_val_qwk": mean(fold_qwk.values()),
    }
    with atomic_output(output_dir / "summary.json") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Folder with fold-a … fold-e")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", choices=CHECKPOINT_OPTIONS, default="best")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        summary = predict_run(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
