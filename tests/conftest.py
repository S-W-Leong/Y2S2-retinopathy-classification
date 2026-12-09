import csv

import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def image_data(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    rows = [
        *[(f"train_{i}", i % 5, "train") for i in range(7)],
        ("val_0", 3, "val"),
        ("val_1", 4, "val"),
        ("test_0", 1, "test"),
    ]
    for image_id, label, _ in rows:
        image = Image.new("RGB", (20, 16), color=(label * 40, 50, 100))
        ImageDraw.Draw(image).rectangle((0, 0, 8, 5), fill=(255, 220, 0))
        image.save(root / f"{image_id}.png")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "label", "split"))
        writer.writerows(rows)
    return root, manifest
