import pytest
import torch
from PIL import Image


def test_dataset_selects_only_requested_partition(image_data):
    from src.data.dataset import RetinalDataset
    from src.data.splits import read_manifest
    from src.data.transforms import get_transforms

    root, manifest = image_data
    dataset = RetinalDataset(read_manifest(manifest), root, "test", get_transforms(False))
    image, label = dataset[0]
    assert len(dataset) == 1
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert label == 1


@pytest.mark.parametrize("mode,color", [("L", 255), ("RGBA", (255, 255, 255, 128))])
def test_converts_non_rgb_images_and_normalizes_channels(image_data, mode, color):
    from src.data.dataset import RetinalDataset
    from src.data.splits import read_manifest
    from src.data.transforms import get_transforms

    root, manifest = image_data
    Image.new(mode, (9, 13), color).save(root / "test_0.png")
    dataset = RetinalDataset(read_manifest(manifest), root, "test", get_transforms(False, 16))
    image, _ = dataset[0]
    assert image.shape == (3, 16, 16)
    torch.testing.assert_close(image[:, 0, 0], torch.tensor([2.2489083, 2.4285714, 2.64]))


def test_evaluation_processing_is_deterministic(image_data):
    from src.data.dataset import RetinalDataset
    from src.data.splits import read_manifest
    from src.data.transforms import get_transforms

    root, manifest = image_data
    dataset = RetinalDataset(read_manifest(manifest), root, "val", get_transforms(False, 16))
    first, _ = dataset[0]
    torch.rand(10)  # Evaluation must be independent of the random state.
    second, _ = dataset[0]
    assert torch.equal(first, second)


@pytest.mark.parametrize("axis", [1, 2])
def test_training_augmentation_can_force_a_flip(image_data, axis):
    from src.data.transforms import get_transforms

    root, _ = image_data
    with Image.open(root / "train_0.png") as image:
        baseline = get_transforms(False, 16)(image)
        augmented = get_transforms(
            True,
            16,
            horizontal_flip=float(axis == 2),
            vertical_flip=float(axis == 1),
            rotation_degrees=0,
        )(image)
    torch.testing.assert_close(augmented, torch.flip(baseline, [axis]))
    assert not torch.equal(augmented, baseline)


def test_brightness_jitter_applies_only_to_training_images():
    from src.data.transforms import get_transforms

    image = Image.new("RGB", (16, 16), (100, 120, 140))
    original = get_transforms(False, 16)(image)
    validation = get_transforms(False, 16, brightness_jitter=0.1)(image)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67)
        augmented = get_transforms(
            True, 16, horizontal_flip=0, vertical_flip=0, rotation_degrees=0, brightness_jitter=0.1
        )(image)
    assert torch.equal(original, validation)
    assert not torch.equal(original, augmented)


@pytest.mark.parametrize("failure", ["missing", "corrupt"])
def test_bad_image_reports_its_path(image_data, failure):
    from src.data.dataset import RetinalDataset
    from src.data.splits import read_manifest
    from src.data.transforms import get_transforms

    root, manifest = image_data
    path = root / "test_0.png"
    if failure == "missing":
        path.unlink()
    else:
        path.write_text("not an image")
    dataset = RetinalDataset(read_manifest(manifest), root, "test", get_transforms(False))
    with pytest.raises((FileNotFoundError, ValueError), match="test_0.png"):
        dataset[0]


def test_dataset_rejects_unknown_or_empty_partition(image_data):
    from src.data.dataset import RetinalDataset
    from src.data.splits import read_manifest
    from src.data.transforms import get_transforms

    root, manifest = image_data
    samples = read_manifest(manifest)
    with pytest.raises(ValueError, match="split"):
        RetinalDataset(samples, root, "validation", get_transforms(False))
    with pytest.raises(ValueError, match="empty"):
        RetinalDataset(samples[:1], root, "test", get_transforms(False))


def test_dataset_uses_manifest_path_for_nested_images(image_data):
    from src.data.dataset import RetinalDataset
    from src.data.splits import Sample
    from src.data.transforms import get_transforms

    root, _ = image_data
    target = root / "Mild/test_0.png"
    target.parent.mkdir()
    (root / "test_0.png").rename(target)
    samples = [Sample("test_0", 1, "test", image_path="Mild/test_0.png")]
    image, label = RetinalDataset(samples, root, "test", get_transforms(False))[0]
    assert image.shape == (3, 224, 224)
    assert label == 1


def transform_names(transform):
    return [type(step).__name__ for step in transform.transforms]


def test_baseline_training_transforms_are_unchanged():
    from src.data.transforms import get_transforms

    assert transform_names(get_transforms(True)) == [
        "ToImage",
        "Resize",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
        "RandomRotation",
        "ToDtype",
        "Normalize",
        "ToPureTensor",
    ]


def test_extra_augmentation_is_added_to_training_only():
    from src.data.transforms import get_transforms

    options = {"brightness": 0.2, "contrast": 0.2, "zoom": 0.1}
    training = transform_names(get_transforms(True, **options))
    assert training[5:7] == ["ColorJitter", "RandomAffine"]
    assert "ColorJitter" not in transform_names(get_transforms(False, **options))


@pytest.mark.parametrize("option", ["brightness", "contrast", "zoom"])
def test_each_extra_augmentation_changes_training_images(image_data, option):
    from src.data.transforms import get_transforms

    root, _ = image_data
    no_flip = {"horizontal_flip": 0.0, "vertical_flip": 0.0, "rotation_degrees": 0}
    with Image.open(root / "train_0.png") as image:
        baseline = get_transforms(True, 16, **no_flip)(image)
        torch.manual_seed(0)
        augmented = get_transforms(True, 16, **no_flip, **{option: 0.5})(image)
    assert augmented.shape == baseline.shape
    assert not torch.equal(augmented, baseline)
