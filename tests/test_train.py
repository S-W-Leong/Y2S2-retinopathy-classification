import csv
import json
import math
import random
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from torch import nn

from src import train
from src.data.loaders import build_dataloaders, load_data_config
from src.evaluate import predict_partition
from src.models import build_model
from src.training.losses import FocalLoss, OrdinalCrossEntropyLoss


@pytest.fixture
def experiment(tmp_path, image_data):
    image_root, manifest = image_data
    (image_root / "test_0.png").unlink()
    data_path = tmp_path / "data.yaml"
    data_path.write_text(
        yaml.safe_dump({"manifest_path": manifest.name, "image_size": 64, "batch_size": 3})
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"data_config": data_path.name, "model": "resnet18", "pretrained": False, "epochs": 2}
        )
    )
    return config_path, image_root, manifest


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    ("label_smoothing", "ordinal_loss_weight"), [(0.0, 0.0), (0.05, 0.0), (0.0, 0.10)]
)
def test_offline_resnet_cpu_cli_updates_weights_and_saves_reloadable_checkpoint(
    experiment, tmp_path, monkeypatch, label_smoothing, ordinal_loss_weight
):
    config_path, image_root, _ = experiment
    if label_smoothing or ordinal_loss_weight:
        config = yaml.safe_load(config_path.read_text())
        config.update(label_smoothing=label_smoothing, ordinal_loss_weight=ordinal_loss_weight)
        config_path.write_text(yaml.safe_dump(config))

    cross_entropy = nn.CrossEntropyLoss.forward

    def check_loss(criterion, logits, targets):
        evaluating = torch.is_inference_mode_enabled()
        expected = 0.0 if evaluating else label_smoothing
        assert criterion.label_smoothing == expected
        assert isinstance(criterion, OrdinalCrossEntropyLoss) == (
            bool(ordinal_loss_weight) and not evaluating
        )
        return cross_entropy(criterion, logits, targets)

    monkeypatch.setattr(nn.CrossEntropyLoss, "forward", check_loss)
    output_dir = tmp_path / "run"
    monkeypatch.setattr(
        "sys.argv",
        [
            "src.train",
            "--config",
            str(config_path),
            "--image-root",
            str(image_root),
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--seed",
            "43",
            "--learning-rate",
            "0.0002",
            "--weight-decay",
            "0.0003",
        ],
    )
    train.main()

    run = json.loads((output_dir / "run.json").read_text())
    assert run["settings"]["data"]["seed"] == 43
    assert run["settings"]["experiment"]["epochs"] == 1
    assert run["settings"]["experiment"]["learning_rate"] == 0.0002
    assert run["settings"]["experiment"]["weight_decay"] == 0.0003
    assert run["settings"]["experiment"].get("label_smoothing", 0.0) == label_smoothing
    assert run["settings"]["experiment"].get("ordinal_loss_weight", 0.0) == ordinal_loss_weight
    assert run["best"]["epoch"] == 1
    assert -1 <= run["best"]["qwk"] <= 1
    assert float(read_rows(output_dir / "history.csv")[0]["train_loss"]) > 0
    assert run["prediction_rule"] == "argmax"
    assert run["weights"] is None
    assert run["settings"].get("class_weights") is None
    saved = torch.load(output_dir / run["best"]["checkpoint"], weights_only=True)
    assert saved["model"] == "resnet18"
    assert saved["num_outputs"] == 5

    torch.manual_seed(43)
    model = build_model(saved["model"], pretrained=False, num_outputs=saved["num_outputs"])
    assert not torch.equal(model.fc.weight, saved["model_state_dict"]["fc.weight"])
    model.load_state_dict(saved["model_state_dict"])
    data = load_data_config(config_path.parent / "data.yaml")
    loader = build_dataloaders(data, image_root)["val"]
    rows = predict_partition(model, loader, device="cpu", objective="classification")
    recorded = read_rows(output_dir / run["best"]["predictions"])
    assert [row["image_id"] for row in recorded] == ["val_0", "val_1"]
    expected_loss = -sum(math.log(row[f"p{row['label']}"]) for row in rows) / len(rows)
    assert float(read_rows(output_dir / "history.csv")[0]["val_loss"]) == pytest.approx(
        expected_loss
    )
    for actual, expected in zip(rows, recorded, strict=True):
        for key, value in actual.items():
            if key.startswith("p") and key != "prediction":
                assert value == pytest.approx(float(expected[key]))
            else:
                assert str(value) == expected[key]


def test_ordinal_penalty_costs_more_for_farther_predictions():
    # True-grade probability is the same. Move 0.8 probability from grade 3 to grade 2.
    probabilities = torch.tensor(
        [[0.025, 0.025, 0.025, 0.825, 0.1], [0.025, 0.025, 0.825, 0.025, 0.1]]
    )
    nearby_logits, distant_logits = probabilities.log().split(1)
    targets = torch.tensor([4])
    criterion = OrdinalCrossEntropyLoss(0.10)
    difference = criterion(distant_logits, targets) - criterion(nearby_logits, targets)
    assert difference.item() == pytest.approx(0.10 * 0.8 * (4 - 1) / 16, abs=1e-6)


def test_efficientnet_gem_trains_and_reloads_checkpoint(experiment, tmp_path):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    options.update(model="efficientnet_b0", pooling="gem", gem_p_init=3.0)
    config_path.write_text(yaml.safe_dump(options))
    output_dir = tmp_path / "gem"
    result = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)
    settings = result["settings"]["experiment"]
    assert settings["pooling"] == "gem" and settings["gem_p_init"] == 3.0
    checkpoint = torch.load(output_dir / result["best"]["checkpoint"], weights_only=True)
    model = build_model(
        settings["model"],
        pretrained=False,
        pooling=settings["pooling"],
        gem_p_init=settings["gem_p_init"],
    ).eval()
    initial_p = model.avgpool.p.item()
    model.load_state_dict(checkpoint["model_state_dict"])
    assert math.isfinite(model.avgpool.p.item()) and model.avgpool.p.item() != initial_p
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 64, 64))
        assert logits.shape == (2, 5) and torch.isfinite(logits).all()


def test_efficientnet_backbone_learning_rate_scales_the_schedule(experiment, tmp_path, monkeypatch):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    options.update(model="efficientnet_b0", learning_rate=0.001, backbone_learning_rate=0.0005)
    config_path.write_text(yaml.safe_dump(options))
    rates = []
    optimizer_step = torch.optim.AdamW.step

    def record_rates(optimizer, *args, **kwargs):
        classifier, backbone = optimizer.param_groups
        assert (classifier["name"], backbone["name"]) == ("classifier", "backbone")
        rates.append((classifier["lr"], backbone["lr"]))
        return optimizer_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record_rates)
    result = train.train_run(config_path, image_root=image_root, output_dir=tmp_path / "split_lr")
    assert result["settings"]["experiment"]["backbone_learning_rate"] == 0.0005
    steps = result["updates_per_epoch"]
    assert len(rates) == 2 * steps
    assert rates[0] == pytest.approx((0.0001, 0.00005))
    assert rates[steps - 1] == pytest.approx((0.001, 0.0005))
    assert rates[-1] == pytest.approx((0.000001, 0.0000005))
    assert all(backbone == pytest.approx(classifier / 2) for classifier, backbone in rates)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.25)
        self.head = nn.Linear(3, 5)

    def forward(self, images):
        features = images.mean(dim=(2, 3))
        if self.training:
            features = self.dropout(features) * random.random()
        return self.head(features)


def test_gradient_clipping_runs_before_optimizer_step(experiment, tmp_path, monkeypatch):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    max_norm = 0.001
    options.update(epochs=1, gradient_clip_max_norm=max_norm)
    config_path.write_text(yaml.safe_dump(options))
    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: TinyClassifier())
    optimizer_step = torch.optim.AdamW.step
    norms = []

    def record_norm(optimizer, *args, **kwargs):
        norms.append(
            math.sqrt(
                sum(
                    parameter.grad.square().sum().item()
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                    if parameter.grad is not None
                )
            )
        )
        return optimizer_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record_norm)
    result = train.train_run(config_path, image_root=image_root, output_dir=tmp_path / "clipped")
    assert result["settings"]["experiment"]["gradient_clip_max_norm"] == max_norm
    assert len(norms) == result["updates_per_epoch"]
    assert all(0 < norm <= max_norm * 1.00001 for norm in norms)


@pytest.mark.parametrize(("tracked", "weighted"), [(False, False), (True, False), (True, True)])
def test_cross_validation_reports_the_mean_of_all_folds(
    experiment, tmp_path, monkeypatch, tracked, weighted
):
    from src import cross_validate as cv

    config_path, image_root, manifest = experiment
    if weighted:
        config = yaml.safe_load(config_path.read_text())
        config_path.write_text(yaml.safe_dump({**config, "class_weighting": "inverse_sqrt"}))
    rows = read_rows(manifest)
    for row, fold in zip(rows[:-1], "AABBCCDDE", strict=True):
        row["split"] = fold
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: TinyClassifier())
    qwk = iter([0.1, 0.5, 0.3, 0.7, 0.9])
    score_grades = train.score_grades
    monkeypatch.setattr(
        train, "score_grades", lambda *args: {**score_grades(*args), "qwk": next(qwk)}
    )
    output_dir = tmp_path / "cv"
    options = {
        "config_path": config_path,
        "image_root": image_root,
        "output_dir": output_dir,
        "epochs": 1,
        "seed": None,
    }
    if tracked:
        data_path = config_path.parent / "data.yaml"
        options_data = yaml.safe_load(data_path.read_text())
        options_data["extra_augmentation"] = "color_jitter"
        data_path.write_text(yaml.safe_dump(options_data))
        init = MagicMock()
        wandb_run = init.return_value.__enter__.return_value
        wandb_run.config.learning_rate = 0.0001
        wandb_run.config.weight_decay = 0.0001
        monkeypatch.setattr(cv.wandb, "init", init)
        report = cv._track_experiment(options.copy())
        init.assert_called_once()
        assert init.call_args.kwargs["config"]["extra_augmentation"] == "color_jitter"
        logs = [call.args[0] for call in wandb_run.log.call_args_list]
        assert len(logs) == 6
        assert logs[-1]["mean_val_qwk"] == pytest.approx(0.5)
    else:
        report = cv.cross_validate(**options)

    assert report["fold_qwk"] == {"A": 0.1, "B": 0.5, "C": 0.3, "D": 0.7, "E": 0.9}
    assert report["mean_val_qwk"] == pytest.approx(0.5)
    assert json.loads((output_dir / "cv.json").read_text()) == report
    for index, (fold, members) in enumerate(
        zip("ABCDE", [rows[:2], rows[2:4], rows[4:6], rows[6:8], rows[8:9]], strict=True)
    ):
        fold_dir = output_dir / f"fold-{fold.lower()}"
        run = json.loads((fold_dir / "run.json").read_text())
        assert run["manifest"]["validation_fold"] == fold
        predictions = read_rows(fold_dir / run["best"]["predictions"])
        assert [row["image_id"] for row in predictions] == [row["image_id"] for row in members]
        if tracked:
            prefix = f"fold_{fold.lower()}"
            if weighted:
                settings = run["settings"]
                wandb_run.config.update.assert_any_call(
                    {
                        f"{prefix}_training_grade_counts": settings["training_grade_counts"],
                        f"{prefix}_class_weights": settings["class_weights"],
                    }
                )
            wandb_run.define_metric.assert_any_call(f"{prefix}/*", step_metric=f"{prefix}/epoch")
            history = read_rows(fold_dir / "history.csv")[0]
            assert logs[index] == {
                f"{prefix}/epoch": 1,
                **{
                    f"{prefix}/{key}": pytest.approx(float(history[key]))
                    for key in ("train_loss", "val_loss", "val_qwk", "val_macro_f1", "val_accuracy")
                },
                f"{prefix}/learning_rate": pytest.approx(float(history["last_lr"])),
            }

    if not tracked:
        assert cv.cross_validate(**options, resume=True) == report


@pytest.mark.parametrize(
    ("weighting", "expected_weights"),
    [
        ("inverse_sqrt", [1.0, 1.0, math.sqrt(2), math.sqrt(2), 0.0]),
        ("balanced", [0.6, 0.6, 1.2, 1.2, 0.0]),
    ],
)
def test_class_weighting_uses_training_grades_and_keeps_validation_loss_unweighted(
    experiment, tmp_path, monkeypatch, weighting, expected_weights
):
    config_path, image_root, manifest = experiment
    config = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.safe_dump({**config, "class_weighting": weighting}))
    rows = read_rows(manifest)
    for row in rows:
        if row["image_id"] == "train_4":
            row["split"] = "test"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: TinyClassifier())
    batch_losses = []
    validation_grades = []
    cross_entropy = nn.CrossEntropyLoss.forward

    def record_loss(criterion, logits, targets):
        loss = cross_entropy(criterion, logits, targets)
        if torch.is_inference_mode_enabled():
            assert criterion.weight is None
            validation_grades.extend(targets.tolist())
        else:
            assert criterion.weight.tolist() == pytest.approx(expected_weights)
            batch_losses.append((loss.item(), criterion.weight[targets].sum().item()))
        return loss

    monkeypatch.setattr(nn.CrossEntropyLoss, "forward", record_loss)
    output_dir = tmp_path / "weighted"
    result = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)
    assert result["settings"]["loss"] == "weighted_cross_entropy"
    assert result["settings"]["training_grade_counts"] == [2, 2, 1, 1, 0]
    assert result["settings"]["class_weights"] == pytest.approx(expected_weights)
    assert validation_grades == [3, 4]
    assert len(batch_losses) == 2
    weight_sum = sum(weight for _, weight in batch_losses)
    expected_loss = sum(loss * weight for loss, weight in batch_losses) / weight_sum
    history = read_rows(output_dir / "history.csv")
    assert float(history[0]["train_loss"]) == pytest.approx(expected_loss)
    assert (
        train.train_run(
            config_path, image_root=image_root, output_dir=output_dir, epochs=1, resume=True
        )
        == result
    )


def test_resnet18_regression_trains_and_reloads_one_output(experiment, tmp_path, monkeypatch):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.safe_dump({**options, "objective": "regression"}))
    output_dir = tmp_path / "regression"
    losses = {False: [], True: []}
    smooth_l1 = nn.SmoothL1Loss.forward

    def record_loss(criterion, scores, targets):
        assert scores.shape == targets.shape == (len(targets),)
        assert targets.dtype == torch.float32
        assert criterion.beta == 1.0
        losses[torch.is_inference_mode_enabled()].extend(targets.tolist())
        return smooth_l1(criterion, scores, targets)

    monkeypatch.setattr(nn.SmoothL1Loss, "forward", record_loss)
    run = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)
    assert sorted(losses[False]) == [0, 0, 1, 1, 2, 3, 4]
    assert losses[True] == [3, 4]
    assert run["settings"]["loss"] == "smooth_l1"
    assert run["prediction_rule"]["boundaries"] == [0.5, 1.5, 2.5, 3.5]
    assert run["prediction_rule"]["boundary_tie"] == "higher_grade"
    checkpoint = torch.load(output_dir / run["best"]["checkpoint"], weights_only=True)
    assert checkpoint["objective"] == "regression"
    assert checkpoint["num_outputs"] == 1
    model = build_model(checkpoint["model"], pretrained=False, num_outputs=1)
    model.load_state_dict(checkpoint["model_state_dict"])
    data = load_data_config(config_path.parent / "data.yaml")
    loader = build_dataloaders(data, image_root)["val"]
    expected = predict_partition(model, loader, device="cpu", objective="regression")
    expected_loss = nn.functional.smooth_l1_loss(
        torch.tensor([row["score"] for row in expected]),
        torch.tensor([row["label"] for row in expected], dtype=torch.float32),
    ).item()
    assert float(read_rows(output_dir / "history.csv")[0]["val_loss"]) == pytest.approx(
        expected_loss
    )
    saved_rows = read_rows(output_dir / run["best"]["predictions"])
    assert saved_rows == [{key: str(value) for key, value in row.items()} for row in expected]


@pytest.mark.parametrize("weight_rule", ["none", "sqrt"])
def test_corn_trains_and_exports_exact_grade_probabilities(experiment, tmp_path, weight_rule):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    config_path.write_text(
        yaml.safe_dump({**options, "objective": "corn", "class_weights": weight_rule})
    )
    output_dir = tmp_path / "corn"
    run = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)

    assert run["settings"]["loss"] == ("corn" if weight_rule == "none" else "weighted_corn")
    assert run["prediction_rule"] == "argmax"
    checkpoint = torch.load(output_dir / run["best"]["checkpoint"], weights_only=True)
    assert checkpoint["objective"] == "corn"
    assert checkpoint["num_outputs"] == 4
    rows = read_rows(output_dir / run["best"]["predictions"])
    assert len(rows) == 2
    for row in rows:
        probabilities = [float(row[f"p{grade}"]) for grade in range(5)]
        assert min(probabilities) >= 0
        assert sum(probabilities) == pytest.approx(1.0)
        assert int(row["prediction"]) == probabilities.index(max(probabilities))


def test_distilled_corn_cv_selects_checkpoints_by_expected_grade_qwk(
    experiment, tmp_path, monkeypatch
):
    from src.cross_validate import cross_validate

    config_path, image_root, manifest = experiment
    config_path.write_text(
        yaml.safe_dump(
            {
                "data_config": "data.yaml",
                "model": "deit_tiny_distilled",
                "pretrained": False,
                "objective": "corn",
                "prediction_rule": "expected_grade",
                "epochs": 2,
            }
        )
    )
    data_path = config_path.parent / "data.yaml"
    data = yaml.safe_load(data_path.read_text())
    data_path.write_text(yaml.safe_dump({**data, "image_size": 224}))
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "label", "split"))
        for fold in "ABCDE":
            for grade in (1, 2):
                image_id = f"{fold}_{grade}"
                (image_root / f"{image_id}.png").write_bytes(
                    (image_root / f"train_{grade}.png").read_bytes()
                )
                writer.writerow((image_id, grade, fold))
        writer.writerow(("test_0", 1, "test"))

    class ScriptedCorn(nn.Module):
        def __init__(self):
            super().__init__()
            self.training_logits = nn.Parameter(torch.zeros(4))
            self.epoch = 0

        def train(self, mode=True):
            self.epoch += int(mode)
            return super().train(mode)

        def forward(self, images):
            if self.training:
                return self.training_logits.expand(len(images), -1)
            # Argmax ranks epoch 1 higher, while expected grade ranks epoch 2 higher.
            grade_one = [0.9, 0.55, 0.85, 0.9] if self.epoch == 1 else [0.55, 0.65, 0.1, 0.5]
            return torch.tensor([grade_one, [0.999, 0.999, 0.01, 0.5]]).logit()

    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: ScriptedCorn())
    output_dir = tmp_path / "expected-grade-cv"
    report = cross_validate(config_path, output_dir=output_dir, image_root=image_root)

    assert report["fold_qwk"] == dict.fromkeys("ABCDE", 1.0)
    assert report["mean_val_qwk"] == 1.0
    for fold in "abcde":
        fold_dir = output_dir / f"fold-{fold}"
        run = json.loads((fold_dir / "run.json").read_text())
        assert run["prediction_rule"] == "expected_grade"
        assert run["best"]["epoch"] == 2
        assert [float(row["val_qwk"]) for row in read_rows(fold_dir / "history.csv")] == [0.0, 1.0]
        checkpoint = torch.load(fold_dir / run["best"]["checkpoint"], weights_only=True)
        assert checkpoint["epoch"] == 2
        predictions = read_rows(fold_dir / run["best"]["predictions"])
        assert [row["prediction"] for row in predictions] == ["1", "2"]
        assert max(range(5), key=lambda grade: float(predictions[0][f"p{grade}"])) == 0


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        # The fixture's 7 training labels are 0,1,2,3,4,0,1, so balanced = 7 / (5 * count).
        ("balanced", [0.7, 0.7, 1.4, 1.4, 1.4]),
        ("sqrt", [0.7**0.5, 0.7**0.5, 1.4**0.5, 1.4**0.5, 1.4**0.5]),
    ],
)
def test_class_weights_come_from_training_labels_and_reach_the_loss(
    experiment, tmp_path, monkeypatch, option, expected
):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.safe_dump({**options, "class_weights": option}))
    seen = []
    cross_entropy = nn.CrossEntropyLoss.forward

    def record_loss(criterion, logits, targets):
        if not torch.is_inference_mode_enabled():
            seen.append(criterion.weight.tolist())
        return cross_entropy(criterion, logits, targets)

    monkeypatch.setattr(nn.CrossEntropyLoss, "forward", record_loss)
    run = train.train_run(
        config_path, image_root=image_root, output_dir=tmp_path / "weighted", epochs=1
    )
    assert run["settings"]["experiment"]["class_weights"] == option
    assert run["settings"]["class_weights"] == pytest.approx(expected)
    assert len(seen) == 3  # 7 training images in batches of 3
    assert all(weights == pytest.approx(expected) for weights in seen)


def test_resume_restores_update_schedule_rng_and_earliest_best(experiment, tmp_path, monkeypatch):
    config_path, image_root, manifest = experiment
    complete = tmp_path / "complete"
    interrupted = tmp_path / "interrupted"
    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: TinyClassifier())
    score_grades = train.score_grades
    monkeypatch.setattr(train, "score_grades", lambda *args: {**score_grades(*args), "qwk": 0.25})
    step_lrs = []
    step = torch.optim.AdamW.step

    def record_step(optimizer, *args, **kwargs):
        step_lrs.append(optimizer.param_groups[0]["lr"])
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record_step)
    train.train_run(config_path, image_root=image_root, output_dir=complete)
    uninterrupted_lrs = step_lrs.copy()
    assert uninterrupted_lrs == pytest.approx([1e-5, 5.5e-5, 1e-4, 7.525e-5, 2.575e-5, 1e-6])
    step_lrs.clear()

    write_run_reports = train.write_run_reports

    def interrupt_after_save(output_dir, state):
        if state["epoch"] == 1:
            raise KeyboardInterrupt
        write_run_reports(output_dir, state)

    with monkeypatch.context() as interruption:
        interruption.setattr(train, "write_run_reports", interrupt_after_save)
        with pytest.raises(KeyboardInterrupt):
            train.train_run(config_path, image_root=image_root, output_dir=interrupted)
    last = torch.load(interrupted / "last.pt", weights_only=True)
    assert last["epoch"] == 1
    assert last["global_step"] == 3
    assert last["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(1e-4)
    assert last["best"]["epoch"] == 1
    # Older checkpoints have no validation loss for their completed epochs.
    del last["history"][0]["val_loss"]
    del last["run"]["settings"]["experiment"]["head_dropout"]
    del last["run"]["settings"]["experiment"]["prediction_rule"]
    del last["run"]["settings"]["data"]["extra_augmentation"]
    torch.save(last, interrupted / "last.pt")
    assert step_lrs == uninterrupted_lrs[:3]
    (interrupted / "history.csv").write_text("obsolete history\n")

    with pytest.raises(ValueError, match="configuration"):
        train.train_run(
            config_path, image_root=image_root, output_dir=interrupted, resume=True, epochs=3
        )
    original = manifest.read_bytes()
    manifest.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="manifest"):
        train.train_run(config_path, image_root=image_root, output_dir=interrupted, resume=True)
    manifest.write_bytes(original)
    assert step_lrs == uninterrupted_lrs[:3]
    train.train_run(config_path, image_root=image_root, output_dir=interrupted, resume=True)
    assert step_lrs == uninterrupted_lrs
    expected = torch.load(complete / "last.pt", weights_only=True)
    actual = torch.load(interrupted / "last.pt", weights_only=True)
    assert actual["epoch"] == expected["epoch"] == 2
    assert actual["global_step"] == expected["global_step"] == 6
    assert actual["best"] == expected["best"]
    assert actual["best"]["epoch"] == 1
    assert not (interrupted / "best-epoch-2.pt").exists()
    for name, tensor in expected["model_state_dict"].items():
        assert torch.equal(actual["model_state_dict"][name], tensor), name
    resumed_history = read_rows(interrupted / "history.csv")
    assert [row["epoch"] for row in resumed_history] == ["1", "2"]
    assert resumed_history[0]["val_loss"] == ""
    expected_history = read_rows(complete / "history.csv")
    assert resumed_history[1]["val_loss"] == expected_history[1]["val_loss"]
    assert [row["train_loss"] for row in resumed_history] == [
        row["train_loss"] for row in expected_history
    ]


def test_training_requires_a_finite_validation_qwk(experiment, tmp_path, monkeypatch):
    config_path, image_root, _ = experiment
    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: TinyClassifier())
    score_grades = train.score_grades
    monkeypatch.setattr(train, "score_grades", lambda *args: {**score_grades(*args), "qwk": None})

    output_dir = tmp_path / "undefined"
    with pytest.raises(ValueError, match="No epoch produced a finite validation QWK"):
        train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)

    run = json.loads((output_dir / "run.json").read_text())
    assert run["latest_validation"]["qwk"] is None
    assert run["best"] is None
    assert (output_dir / "last.pt").is_file()
    assert not list(output_dir.glob("best-epoch-*.pt"))


@pytest.mark.parametrize("model", ["mobilenet_v3_small", "efficientnet_b0", "deit_tiny"])
def test_shared_trainer_accepts_other_adapters(experiment, tmp_path, model):
    config_path, image_root, _ = experiment
    experiment_options = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.safe_dump({**experiment_options, "model": model}))
    data_path = config_path.parent / experiment_options["data_config"]
    data_options = yaml.safe_load(data_path.read_text())
    data_path.write_text(yaml.safe_dump({**data_options, "image_size": 224}))

    output_dir = tmp_path / model
    result = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)
    assert result["best"]["epoch"] == 1
    assert result["weights"] is None
    best = torch.load(output_dir / result["best"]["checkpoint"], weights_only=True)
    build_model(model, pretrained=False).load_state_dict(best["model_state_dict"])
    if model == "deit_tiny":
        assert "timm" in result["versions"]


def test_expected_grade_decoding_is_used_for_validation_predictions(experiment, tmp_path):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    config_path.write_text(yaml.safe_dump({**options, "decode": "expected_grade"}))
    output_dir = tmp_path / "expected"
    run = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)
    assert run["settings"]["experiment"]["decode"] == "expected_grade"
    assert run["prediction_rule"] == {
        "name": "expected_grade",
        "boundaries": [0.5, 1.5, 2.5, 3.5],
        "boundary_tie": "higher_grade",
    }
    for row in read_rows(output_dir / run["best"]["predictions"]):
        expected = sum(grade * float(row[f"p{grade}"]) for grade in range(5))
        assert int(row["prediction"]) == sum(expected >= cut for cut in (0.5, 1.5, 2.5, 3.5))


def test_mobilenet_focal_uses_plain_validation_loss(experiment, tmp_path, monkeypatch):
    config_path, image_root, _ = experiment
    options = yaml.safe_load(config_path.read_text())
    options.update(
        model="mobilenet_v3_small",
        classifier_dropout=0.3,
        focal_gamma=2.0,
        class_weights="sqrt",
        label_smoothing=0.1,
    )
    config_path.write_text(yaml.safe_dump(options))
    original = train._train_epoch

    def check_training(model, *args, criterion, class_weights, **kwargs):
        assert model.classifier[-2].p == 0.3
        assert isinstance(criterion, FocalLoss)
        assert criterion.gamma == 2.0
        assert criterion.label_smoothing == 0.1
        torch.testing.assert_close(criterion.weight, class_weights)
        return original(model, *args, criterion=criterion, class_weights=class_weights, **kwargs)

    monkeypatch.setattr(train, "_train_epoch", check_training)
    original_evaluation = train.evaluate_partition

    def check_validation(*args, criterion, **kwargs):
        assert type(criterion) is nn.CrossEntropyLoss
        assert criterion.weight is None
        assert criterion.label_smoothing == 0
        return original_evaluation(*args, criterion=criterion, **kwargs)

    monkeypatch.setattr(train, "evaluate_partition", check_validation)
    output_dir = tmp_path / "mobilenet-focal"
    run = train.train_run(config_path, image_root=image_root, output_dir=output_dir, epochs=1)
    assert run["settings"]["loss"] == "focal"
    assert run["settings"]["validation_loss"] == "cross_entropy"
    assert run["settings"]["training_grade_counts"] == [2, 2, 1, 1, 1]
    assert run["settings"]["experiment"]["focal_gamma"] == 2.0
