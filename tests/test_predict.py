import csv
import json

import pytest
import yaml

from src import predict, train


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def trained_run(tmp_path, image_data, request):
    """A tiny one-epoch ResNet-18 run on the synthetic images (validation split 'val')."""
    image_root, manifest = image_data
    data_path = tmp_path / "data.yaml"
    recipe = {
        "data_config": data_path.name,
        "model": "resnet18",
        "pretrained": False,
        "epochs": 1,
        **getattr(request, "param", {}),
    }
    data_path.write_text(
        yaml.safe_dump({"manifest_path": manifest.name, "image_size": 64, "batch_size": 3})
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(recipe))
    output_dir = tmp_path / "run"
    train.train_run(config_path, image_root=image_root, output_dir=output_dir)
    return output_dir, manifest


@pytest.mark.parametrize(
    "trained_run",
    [
        {},
        {"decode": "expected_grade", "class_weights": "sqrt"},
        {"model": "efficientnet_b0", "pooling": "gem", "gem_p_init": 2.0},
        {"objective": "corn", "prediction_rule": "expected_grade"},
    ],
    indirect=True,
)
def test_predicting_again_reproduces_the_saved_best_predictions(trained_run):
    run_dir, _ = trained_run
    run = json.loads((run_dir / "run.json").read_text())
    rows, metrics = predict.predict_fold(run_dir)
    saved = read_rows(run_dir / run["best"]["predictions"])
    assert [row["image_id"] for row in rows] == [row["image_id"] for row in saved]
    assert [str(row["prediction"]) for row in rows] == [row["prediction"] for row in saved]
    for row, expected in zip(rows, saved, strict=True):
        for grade in range(5):
            assert row[f"p{grade}"] == pytest.approx(float(expected[f"p{grade}"]))
    assert metrics["epoch"] == run["best"]["epoch"]
    assert metrics["qwk"] == run["best"]["qwk"]


def test_last_checkpoint_gives_valid_probabilities(trained_run):
    run_dir, _ = trained_run
    rows, metrics = predict.predict_fold(run_dir, checkpoint="last")
    assert metrics["epoch"] == 1
    assert [row["image_id"] for row in rows] == ["val_0", "val_1"]
    for row in rows:
        assert sum(row[f"p{grade}"] for grade in range(5)) == pytest.approx(1.0)


def test_a_changed_split_manifest_is_refused(trained_run):
    run_dir, manifest = trained_run
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest"):
        predict.predict_fold(run_dir)


def test_unknown_checkpoint_choice_is_refused(trained_run):
    run_dir, _ = trained_run
    with pytest.raises(ValueError, match="checkpoint"):
        predict.predict_fold(run_dir, checkpoint="middle")


def test_predict_run_writes_each_fold_and_the_mean(tmp_path, monkeypatch):
    fold_qwk = {"a": 0.8, "b": 0.9, "c": 0.7, "d": 0.6, "e": 1.0}
    calls = []

    def fake_predict_fold(fold_dir, **options):
        calls.append((fold_dir.name, options))
        letter = fold_dir.name[-1]
        row = {"image_id": f"{letter}_0", "label": 1, "prediction": 1}
        row.update({f"p{grade}": float(grade == 1) for grade in range(5)})
        return [row], {"epoch": 3, "qwk": fold_qwk[letter]}

    monkeypatch.setattr(predict, "predict_fold", fake_predict_fold)
    output_dir = tmp_path / "out"
    summary = predict.predict_run(tmp_path / "run", output_dir, checkpoint="last")

    assert summary["fold_qwk"] == {"A": 0.8, "B": 0.9, "C": 0.7, "D": 0.6, "E": 1.0}
    assert summary["mean_val_qwk"] == pytest.approx(0.8)
    assert summary["fold_epoch"] == {fold: 3 for fold in "ABCDE"}
    assert summary["checkpoint"] == "last"
    assert json.loads((output_dir / "summary.json").read_text()) == summary
    assert read_rows(output_dir / "fold-c.csv")[0]["image_id"] == "c_0"
    assert calls[0] == (
        "fold-a",
        {"checkpoint": "last", "image_root": None, "device": "cpu"},
    )


def test_predict_run_refuses_a_nonempty_output_directory(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "old.csv").write_text("x")
    with pytest.raises(ValueError, match="empty"):
        predict.predict_run(tmp_path / "run", output_dir)
