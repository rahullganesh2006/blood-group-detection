"""
conftest.py — Shared pytest fixtures.

Uses synthetic tiny images (e.g., 16×16 px noise) strictly for testing
software mechanics. These are NOT fingerprint images and contain no
genuine blood-group signal.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="session")
def synthetic_dataset_dir(tmp_path_factory):
    """
    Create a synthetic class-folder dataset with 15 images per class.
    Classes: A+, B+, O+ (3 classes, enough to test splitting and metrics).

    IMPORTANT: These are random-noise images for software testing only.
    They do NOT represent real fingerprints or validated blood groups.
    """
    base = tmp_path_factory.mktemp("dataset")
    classes = ["A+", "B+", "O+"]
    n_per_class = 20
    rng = np.random.default_rng(42)

    for cls in classes:
        cls_dir = base / cls
        cls_dir.mkdir()
        for i in range(n_per_class):
            arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(cls_dir / f"img_{i:04d}.png")

    return base


@pytest.fixture(scope="session")
def single_image_bytes(synthetic_dataset_dir):
    """Raw bytes of a synthetic test image."""
    img_path = next((synthetic_dataset_dir / "A+").glob("*.png"))
    return img_path.read_bytes()


@pytest.fixture(scope="session")
def gray_array():
    """A synthetic float32 grayscale (64×64) array for feature extraction tests."""
    rng = np.random.default_rng(0)
    return rng.random((64, 64)).astype(np.float32)


@pytest.fixture(scope="session")
def rgb_array():
    """A synthetic float32 RGB (64×64×3) array for CNN tests."""
    rng = np.random.default_rng(1)
    return rng.random((64, 64, 3)).astype(np.float32)
