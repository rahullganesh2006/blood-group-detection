"""
test_dataset_service.py — Tests for dataset scanning and splitting.
"""

import pytest
from pathlib import Path

from app.services.dataset_service import (
    scan_class_folder_dataset,
    scan_dataset,
    split_dataset,
    DatasetReport,
)
from app.config import settings


def test_scan_valid_dataset(synthetic_dataset_dir):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    assert len(report.records) > 0
    assert len(report.errors) == 0
    assert report.is_valid


def test_scan_class_distribution(synthetic_dataset_dir):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    dist = report.class_distribution
    # Our fixture has 3 classes
    assert len(dist) == 3
    for cls in ["A+", "B+", "O+"]:
        assert cls in dist
        assert dist[cls] == 20


def test_scan_nonexistent_directory():
    report = scan_class_folder_dataset(Path("/nonexistent/path"))
    assert not report.is_valid
    assert len(report.errors) > 0


def test_scan_empty_directory(tmp_path):
    report = scan_class_folder_dataset(tmp_path)
    assert not report.is_valid
    assert len(report.errors) > 0


def test_scan_corrupt_image(tmp_path):
    """A directory containing a corrupt image file should report it as unreadable."""
    cls_dir = tmp_path / "A+"
    cls_dir.mkdir()
    corrupt = cls_dir / "corrupt.jpg"
    corrupt.write_bytes(b"this is not a real image")
    # Also add some valid images so the dir is not totally empty
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(5)
    for i in range(12):
        arr = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(cls_dir / f"valid_{i}.png")

    # Need another class
    cls_dir2 = tmp_path / "B+"
    cls_dir2.mkdir()
    for i in range(12):
        arr = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(cls_dir2 / f"valid_{i}.png")

    report = scan_class_folder_dataset(tmp_path)
    assert len(report.unreadable) >= 1


def test_split_dataset(synthetic_dataset_dir):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    train, val, test = split_dataset(report)
    total = len(train) + len(val) + len(test)
    assert total == len(report.records)
    assert len(train) > len(val)
    assert len(train) > len(test)


def test_split_maintains_labels(synthetic_dataset_dir):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    train, val, test = split_dataset(report)
    all_records = train + val + test
    all_labels = {r.label for r in all_records}
    assert all_labels == {"A+", "B+", "O+"}


def test_split_invalid_dataset():
    report = DatasetReport()
    report.errors.append("Fake error")
    with pytest.raises(ValueError):
        split_dataset(report)
