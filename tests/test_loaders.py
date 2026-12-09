import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision.transforms import v2


def test_config_resolves_paths_relative_to_yaml(image_data, tmp_path, monkeypatch):
    from src.data.loaders import load_data_config

    root, manifest = image_data
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "data.yaml"
    config_path.write_text(
        "manifest_path: ../manifest.csv\nimage_root: ../images\nimage_size: 32\n"
    )
    monkeypatch.chdir(config_dir)
    config = load_data_config(config_path)
    assert config.manifest_path == manifest
    assert config.image_root == root
    assert config.image_size == 32


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        "null",
        "image_size: 16",
        "manifest_path: null",
        "manifest_path: a.csv\nbatch_sze: 3",
        "manifest_path: a.csv\nbatch_size: 0",
        "manifest_path: a.csv\nbatch_size: true",
        "manifest_path: a.csv\nnum_workers: -1",
        "manifest_path: a.csv\nimage_size: 0",
        "manifest_path: a.csv\nimage_size: 16.5",
        "manifest_path: a.csv\nseed: -1",
        "manifest_path: a.csv\nseed: 18446744073709551616",
        "manifest_path: a.csv\nhorizontal_flip: 1.1",
        "manifest_path: a.csv\nvertical_flip: .nan",
        "manifest_path: a.csv\nrotation_degrees: -1",
        "manifest_path: a.csv\nrotation_degrees: .inf",
        "manifest_path: a.csv\nbrightness_jitter: 1.1",
        "manifest_path: a.csv\nextra_augmentation: unknown",
        "manifest_path: a.csv\nbrightness: -0.1",
        "manifest_path: a.csv\ncontrast: 1.5",
        "manifest_path: a.csv\nzoom: .nan",
        "manifest_path: a.csv\nimage_suffix: ../png",
        "manifest_path: a.csv\nimage_root: 12",
    ],
)
def test_invalid_configuration_fails_early(tmp_path, content):
    from src.data.loaders import load_data_config

    path = tmp_path / "data.yaml"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_data_config(path)


def test_loaders_preserve_split_order_and_partial_batches(image_data):
    from src.data.loaders import DataConfig, build_dataloaders

    root, manifest = image_data
    loaders = build_dataloaders(DataConfig(manifest, batch_size=3, image_size=16), root)
    assert set(loaders) == {"train", "val", "test"}
    assert [len(batch[1]) for batch in loaders["train"]] == [3, 3, 1]
    val_images, val_labels = next(iter(loaders["val"]))
    assert val_labels.tolist() == [3, 4]
    assert val_labels.dtype == torch.int64
    assert val_images.shape == (2, 3, 16, 16)
    assert next(iter(loaders["test"]))[1].tolist() == [1]


@pytest.mark.parametrize(
    "policy, transform_type", [("color_jitter", v2.ColorJitter), ("augmix", v2.AugMix)]
)
def test_extra_augmentation_applies_only_to_training(image_data, policy, transform_type):
    from src.data.loaders import DataConfig, build_dataloaders

    root, manifest = image_data
    baseline = DataConfig(manifest, image_size=32)
    control = build_dataloaders(baseline, root)
    trial = build_dataloaders(replace(baseline, extra_augmentation=policy), root)
    operations = trial["train"].dataset.transform.transforms
    extra = operations[5]
    assert isinstance(operations[4], v2.RandomRotation)
    assert isinstance(extra, v2.RandomApply)
    assert extra.p == 0.5
    assert isinstance(extra.transforms[0], transform_type)
    assert isinstance(operations[6], v2.ToDtype)
    for partition in ("val", "test"):
        trial_images, trial_labels = next(iter(trial[partition]))
        control_images, control_labels = next(iter(control[partition]))
        assert torch.equal(trial_images, control_images)
        assert torch.equal(trial_labels, control_labels)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_training_batches_repeat_with_seed_and_change_with_new_seed(image_data, num_workers):
    from src.data.loaders import DataConfig, build_dataloaders

    root, manifest = image_data

    def collect(seed):
        config = DataConfig(
            manifest, batch_size=3, image_size=16, seed=seed, num_workers=num_workers
        )
        batches = list(build_dataloaders(config, root)["train"])
        return torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])

    first_images, first_labels = collect(42)
    second_images, second_labels = collect(42)
    other_images, other_labels = collect(43)
    assert torch.equal(first_images, second_images)
    assert torch.equal(first_labels, second_labels)
    assert not torch.equal(first_images, other_images)
    assert not torch.equal(first_labels, other_labels)
    assert first_labels.tolist() != [0, 1, 2, 3, 4, 0, 1]


def test_missing_image_root_explains_required_override(image_data):
    from src.data.loaders import DataConfig, build_dataloaders

    _, manifest = image_data
    with pytest.raises(ValueError, match="image_root"):
        build_dataloaders(DataConfig(manifest))


def test_scratch_training_preprocesses_like_validation_without_drawing_random_numbers(image_data):
    from src.data.loaders import build_dataloaders, load_data_config

    root, manifest = image_data
    config = load_data_config(Path(__file__).resolve().parents[1] / "configs/data.yaml")
    loaders = build_dataloaders(replace(config, manifest_path=manifest), root)
    train_set = loaders["train"].dataset
    with Image.open(root / "train_0.png") as image:
        expected = loaders["val"].dataset.transform(image)
        rng = torch.get_rng_state()
        assert torch.equal(train_set.transform(image), expected)
        assert torch.equal(torch.get_rng_state(), rng)


def test_cli_synthetic_check_runs_without_real_dataset():
    result = subprocess.run(
        [sys.executable, "-m", "src.data", "--synthetic"],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    report = json.loads(result.stdout)
    assert report["synthetic"] is True
    assert report["splits"]["train"]["batch_shape"] == [5, 3, 224, 224]
    assert report["splits"]["val"]["labels"] == [0, 1, 2, 3, 4]
    assert report["splits"]["test"]["count"] == 5


def test_cli_checks_a_real_config_and_returns_errors_for_missing_inputs(image_data, tmp_path):
    root, manifest = image_data
    path = tmp_path / "config.yaml"
    path.write_text(f"manifest_path: {manifest}\nimage_size: 16\n")
    command = [sys.executable, "-m", "src.data", "--config", str(path)]
    result = subprocess.run(
        command + ["--image-root", str(root)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["synthetic"] is False
    assert report["splits"]["val"]["batch_shape"] == [2, 3, 16, 16]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "image_root" in result.stderr


def test_extra_augmentation_is_off_by_default():
    from src.data.loaders import DataConfig

    config = DataConfig(manifest_path="a.csv")
    assert (config.brightness, config.contrast, config.zoom) == (0.0, 0.0, 0.0)
