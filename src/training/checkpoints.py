"""Epoch snapshots and reports for one training run."""

import csv
import json
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch

from src.evaluate import PREDICTION_COLUMNS, REGRESSION_COLUMNS

SCHEMA_VERSION = 1
HISTORY_COLUMNS = (
    "epoch",
    "global_step",
    "first_lr",
    "last_lr",
    "train_loss",
    "val_loss",
    "val_qwk",
    "val_macro_f1",
    "val_accuracy",
    "duration_seconds",
)


@contextmanager
def atomic_output(path: Path, *, binary: bool = False):
    """Replace one artifact only after its temporary file has closed."""
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": ""}
    handle = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False, **options
    )
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path: Path, state: dict) -> None:
    with atomic_output(path, binary=True) as handle:
        torch.save(state, handle)


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with atomic_output(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def capture_rng(device: torch.device, loaders: dict) -> dict:
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "loaders": {name: loader.generator.get_state() for name, loader in loaders.items()},
    }
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, device: torch.device, loaders: dict) -> None:
    for name, loader in loaders.items():
        loader.generator.set_state(state["loaders"][name])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])


def save_best(output_dir: Path, checkpoint: dict, rows: list[dict], metrics: dict) -> dict:
    epoch = checkpoint["epoch"]
    best = {
        "epoch": epoch,
        "qwk": metrics["qwk"],
        "checkpoint": f"best-epoch-{epoch}.pt",
        "predictions": f"val-epoch-{epoch}.csv",
    }
    save_checkpoint(output_dir / best["checkpoint"], {**checkpoint, "val_metrics": metrics})
    columns = REGRESSION_COLUMNS if checkpoint["objective"] == "regression" else PREDICTION_COLUMNS
    write_csv(output_dir / best["predictions"], columns, rows)
    return best


def write_run_reports(output_dir: Path, state: dict) -> dict:
    """Build the reports exclusively from committed epoch state."""
    history = state["history"]
    write_csv(output_dir / "history.csv", HISTORY_COLUMNS, history)
    report = {
        **state["run"],
        "epochs_completed": state["epoch"],
        "global_step": state["global_step"],
        "duration_seconds": sum(row["duration_seconds"] for row in history),
        "best": state["best"],
        "latest_validation": state["val_metrics"],
        "latest_checkpoint": "last.pt" if history else None,
    }
    with atomic_output(output_dir / "run.json") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report
