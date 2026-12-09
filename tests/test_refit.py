import csv
import hashlib
import json

import torch
from PIL import Image
from torch import nn

from src import refit


def test_refit_trains_on_every_dev_fold_without_loading_test(tmp_path, monkeypatch):
    image_root = tmp_path / "images"
    image_root.mkdir()
    manifest = tmp_path / "split.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "label", "split"))
        for grade, fold in enumerate("ABCDE"):
            writer.writerow((fold, grade, fold))
            Image.new("RGB", (16, 16), color=(grade * 20, 0, 0)).save(image_root / f"{fold}.png")
        writer.writerow(("missing_test_image", 0, "test"))

    source = tmp_path / "selected-cv"
    source.mkdir()
    cv = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (source / "cv.json").write_text(json.dumps(cv))
    settings = {
        "experiment": {
            "model": "resnet18",
            "objective": "classification",
            "pretrained": False,
            "epochs": 1,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "class_weights": "sqrt",
        },
        "data": {"seed": 67, "image_size": 16, "batch_size": 2, "image_suffix": ".png"},
    }
    for fold in "abcde":
        folder = source / f"fold-{fold}"
        folder.mkdir()
        (folder / "run.json").write_text(
            json.dumps({"settings": settings, "prediction_rule": "expected_grade"})
        )
    monkeypatch.setattr(
        refit, "build_model", lambda **_: nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 5))
    )

    destination = tmp_path / "refit"
    report = refit.train_refit(source, manifest, image_root, destination)

    assert report["epochs_completed"] == 1
    assert report["train_images"] == 5
    assert report["global_step"] == 3
    assert report["class_weights"] == [1.0] * 5
    assert report["prediction_rule"] == "expected_grade"
    checkpoint = torch.load(destination / "final.pt", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert "model_state_dict" in checkpoint
    assert refit.train_refit(source, manifest, image_root, destination, resume=True) == report
