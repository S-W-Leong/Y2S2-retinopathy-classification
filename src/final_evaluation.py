"""Score the four final refits and time single-image inference."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import torch
import wandb

from src.data.loaders import build_dataloaders, load_data_config
from src.evaluate import (
    PREDICTION_COLUMNS,
    PROBABILITY_COLUMNS,
    REGRESSION_BOUNDARIES,
    decode_expected_grade,
    ensemble_predictions,
    predict_partition,
)
from src.metrics import GRADES, score_grades
from src.models import build_model
from src.train import _git_metadata, _resolve_device
from src.training.checkpoints import atomic_output, write_csv
from src.training.corn import CORN_OUTPUTS, corn_probabilities

MODELS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0", "deit_tiny")
ENSEMBLES = {"two_model": ("resnet18", "efficientnet_b0"), "four_model": MODELS}


@dataclass(frozen=True)
class Refit:
    model: torch.nn.Module
    objective: str
    image_size: int
    rule: str


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode(probabilities, expected_grade):
    if expected_grade:
        return decode_expected_grade(probabilities)
    return max(GRADES, key=probabilities.__getitem__)


def load_refit(directory, name, manifest_hash, device) -> Refit:
    report = json.loads((directory / "run.json").read_text())
    recipe = report["settings"]["experiment"]
    data = report["settings"]["data"]
    rule = report["prediction_rule"]
    if isinstance(rule, dict):
        if rule != {
            "name": "expected_grade",
            "boundaries": list(REGRESSION_BOUNDARIES),
            "boundary_tie": "higher_grade",
        }:
            raise ValueError(f"Unexpected decoder for {name}: {rule}")
        rule = rule["name"]
    objective = recipe["objective"]
    if objective not in ("corn", "classification") or rule not in ("expected_grade", "argmax"):
        raise ValueError(f"Unsupported objective or decoder for {name}")
    outputs = CORN_OUTPUTS if objective == "corn" else len(GRADES)
    checkpoint = torch.load(directory / "final.pt", map_location="cpu", weights_only=True)
    if not (
        report["manifest"]["sha256"] == manifest_hash
        and report["final_checkpoint"] == "final.pt"
        and report["train_images"] == 3113
        and data["seed"] == 67
        and type(data["image_size"]) is int
        and data["image_size"] > 0
        and recipe["epochs"] == report["epochs_completed"] == checkpoint["epoch"] == 20
        and recipe["model"] == checkpoint["model"] == name
        and checkpoint["objective"] == objective
        and checkpoint["num_outputs"] == outputs
    ):
        raise ValueError(f"Refit {name} does not match the frozen recipe")
    model = build_model(
        name,
        pretrained=False,
        num_outputs=outputs,
        head_dropout=recipe.get("head_dropout", 0.0),
        classifier_dropout=recipe.get("classifier_dropout"),
        pooling=recipe.get("pooling", "avg"),
        gem_p_init=recipe.get("gem_p_init"),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return Refit(model.eval().to(device), objective, data["image_size"], rule)


@torch.inference_mode()
def benchmark(refits, device):
    # Time ready-to-use tensors at each model's recorded input resolution.
    # Transferring probabilities to Python also synchronizes accelerator execution.
    sizes = {refit.image_size for refit in refits.values()}
    images = {size: torch.zeros(1, 3, size, size, device=device) for size in sizes}
    times = {}
    for name, members in {**{n: (n,) for n in MODELS}, **ENSEMBLES}.items():
        measured = []
        for iteration in range(110):
            started = perf_counter_ns()
            values = []
            for member in members:
                refit = refits[member]
                logits = refit.model(images[refit.image_size])
                probs = (
                    corn_probabilities(logits)
                    if refit.objective == "corn"
                    else logits.softmax(dim=1)
                )
                values.append(probs[0].tolist())
            average = [math.fsum(ps) / len(members) for ps in zip(*values, strict=True)]
            decode(average, name in refits and refits[name].rule == "expected_grade")
            elapsed_ms = (perf_counter_ns() - started) / 1_000_000
            if iteration >= 10:
                measured.append(elapsed_ms)
        times[name] = {
            "median_ms": median(measured),
            "p95_ms": quantiles(measured, n=100, method="inclusive")[94],
            "samples_ms": measured,
        }
    return times


def run(args):
    config = load_data_config(args.data_config)
    manifest_hash = sha256(config.manifest_path)
    protocol = json.loads((args.refit_dir / "protocol.json").read_text())
    if manifest_hash != protocol["manifest_sha256"]:
        raise ValueError("Use the frozen refit manifest")
    checkpoint_hashes = {n: sha256(args.refit_dir / n / "final.pt") for n in MODELS}
    if protocol.get("checkpoint_sha256", checkpoint_hashes) != checkpoint_hashes:
        raise ValueError("Checkpoint hashes differ from protocol.json")
    device = _resolve_device(args.device)
    refits = {n: load_refit(args.refit_dir / n, n, manifest_hash, device) for n in MODELS}
    loaders = {
        size: build_dataloaders(replace(config, image_size=size), args.image_root, fold="A")["test"]
        for size in {refit.image_size for refit in refits.values()}
    }
    if any(len(loader.dataset) != 549 for loader in loaders.values()):
        raise ValueError("Expected the frozen 549-image test partition")

    # Claim a new directory so a later invocation cannot replace the recorded test results.
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "started_utc": datetime.now(UTC).isoformat(),
        "git": _git_metadata(),
        "evaluator_sha256": sha256(Path(__file__)),
        "refit_protocol": protocol,
        "checkpoint_sha256": checkpoint_hashes,
        "ensembles": ENSEMBLES,
        "test_images": 549,
        "hardware": args.hardware,
        "device": str(device),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "precision": "float32",
        "cpu_threads": torch.get_num_threads(),
        "test_batch_size": config.batch_size,
        "input_sizes": {name: refit.image_size for name, refit in refits.items()},
        "prediction_rules": {name: refit.rule for name, refit in refits.items()},
        "metrics": {},
    }
    saved = {}
    for name, refit in refits.items():
        rows = predict_partition(
            refit.model, loaders[refit.image_size], device=device, objective=refit.objective
        )
        for row in rows:
            probs = [row[key] for key in PROBABILITY_COLUMNS]
            if not math.isclose(sum(probs), 1, abs_tol=1e-6):
                raise ValueError(f"Invalid probability sum for {row['image_id']}")
            row["prediction"] = decode(probs, refit.rule == "expected_grade")
        write_csv(out / f"{name}.csv", PREDICTION_COLUMNS, rows)
        saved[name] = rows

    for name, members in ENSEMBLES.items():
        rows = ensemble_predictions([saved[n] for n in members])
        write_csv(out / f"{name}.csv", PREDICTION_COLUMNS, rows)
    for name in (*MODELS, *ENSEMBLES):
        with (out / f"{name}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = [int(row["label"]) for row in rows]
        predictions = [int(row["prediction"]) for row in rows]
        metrics = score_grades(labels, predictions)
        metrics["errors_2plus"] = sum(
            abs(a - b) >= 2 for a, b in zip(labels, predictions, strict=True)
        )
        metrics["predictions_sha256"] = sha256(out / f"{name}.csv")
        summary["metrics"][name] = metrics
    summary["latency"] = benchmark(refits, device)
    with atomic_output(out / "summary.json") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    with wandb.init(
        project=os.getenv("WANDB_PROJECT", "DR-ML-CW"),
        name=out.name,
        dir=str(out),
        mode=os.getenv("WANDB_MODE", "offline"),
        job_type="held-out-evaluation",
        config={k: v for k, v in summary.items() if k not in ("metrics", "latency")},
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    ) as tracking:
        for name, result in summary["metrics"].items():
            for key in ("qwk", "accuracy", "macro_f1", "errors_2plus"):
                tracking.summary[f"{name}/{key}"] = result[key]
            tracking.summary[f"{name}/median_latency_ms"] = summary["latency"][name]["median_ms"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--hardware", required=True, help="Device model for the timing record")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
