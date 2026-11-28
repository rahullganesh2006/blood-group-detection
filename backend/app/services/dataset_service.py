"""
dataset_service.py — Dataset discovery, validation, and splitting.

Supports:
  - Class-folder datasets (one sub-directory per label).
  - CSV manifest datasets (columns: image_path, label).

Design principles:
  - All validation errors are collected before raising.
  - Leakage prevention: preprocessing transformations must be fitted on
    training data only (enforced via split_dataset).
  - No synthetic labels are ever generated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from app.config import settings
from app.services.image_processing import is_supported_format, load_image_gray

logger = logging.getLogger(__name__)


# ── Data structures ───────────────────────────────────────────────────────────

class ImageRecord:
    """Represents a single labelled image."""
    __slots__ = ("path", "label", "file_hash")

    def __init__(self, path: Path, label: str, file_hash: Optional[str] = None):
        self.path = path
        self.label = label
        self.file_hash = file_hash


class DatasetReport:
    """Aggregates validation findings for a scanned dataset."""

    def __init__(self):
        self.records: List[ImageRecord] = []
        self.unreadable: List[Path] = []
        self.unsupported: List[Path] = []
        self.duplicates: List[Tuple[Path, Path]] = []
        self.warnings: List[str] = []
        self.errors: List[str] = []

    @property
    def class_distribution(self) -> Dict[str, int]:
        dist: Dict[str, int] = defaultdict(int)
        for r in self.records:
            dist[r.label] += 1
        return dict(dist)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0 and len(self.records) >= settings.min_total_samples

    def to_dict(self) -> dict:
        dist = self.class_distribution
        return {
            "total_images": len(self.records),
            "class_distribution": {k: int(v) for k, v in dist.items()},
            "classes_found": sorted(dist.keys()),
            "unreadable_images": len(self.unreadable),
            "unsupported_formats": len(self.unsupported),
            "duplicate_count": len(self.duplicates),
            "warnings": self.warnings,
            "errors": self.errors,
            "is_valid": self.is_valid,
            "min_samples_per_class": min(dist.values()) if dist else 0,
            "max_samples_per_class": max(dist.values()) if dist else 0,
        }


# ── Hash helper ───────────────────────────────────────────────────────────────

def _file_hash(path: Path, chunk_size: int = 8192) -> str:
    """Return MD5 hash of file content (first 64 KB for speed)."""
    h = hashlib.md5()
    bytes_read = 0
    with open(path, "rb") as fh:
        while bytes_read < 65536:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            bytes_read += len(chunk)
    return h.hexdigest()


# ── Scanners ─────────────────────────────────────────────────────────────────

def scan_class_folder_dataset(dataset_path: Path) -> DatasetReport:
    """
    Scan a class-folder dataset:
        <dataset_path>/
            <class_label>/
                image1.jpg
                ...

    Returns a DatasetReport.
    """
    report = DatasetReport()

    if not dataset_path.exists():
        report.errors.append(f"Dataset path does not exist: {dataset_path}")
        return report

    class_dirs = [d for d in sorted(dataset_path.iterdir()) if d.is_dir()]
    if not class_dirs:
        report.errors.append(
            f"No sub-directories (class folders) found in: {dataset_path}"
        )
        return report

    unknown_classes = [
        d.name for d in class_dirs
        if d.name not in settings.supported_classes
    ]
    if unknown_classes:
        report.warnings.append(
            f"Sub-directories not in the expected class list will be used anyway: "
            f"{unknown_classes}. Verify labels are correct."
        )

    hash_map: Dict[str, Path] = {}
    for class_dir in class_dirs:
        label = class_dir.name
        image_files = list(class_dir.iterdir())
        for img_path in image_files:
            if not img_path.is_file():
                continue
            if not is_supported_format(img_path):
                report.unsupported.append(img_path)
                continue

            # Check readability
            gray = load_image_gray(img_path)
            if gray is None:
                report.unreadable.append(img_path)
                continue

            # Duplicate detection
            fhash = _file_hash(img_path)
            if fhash in hash_map:
                report.duplicates.append((img_path, hash_map[fhash]))
                report.warnings.append(
                    f"Duplicate file detected: {img_path.name} == {hash_map[fhash].name}"
                )
            else:
                hash_map[fhash] = img_path
                report.records.append(ImageRecord(img_path, label, fhash))

    # Post-scan checks
    dist = report.class_distribution
    for label, count in dist.items():
        if count < settings.min_samples_per_class:
            report.warnings.append(
                f"Class '{label}' has only {count} images "
                f"(minimum recommended: {settings.min_samples_per_class}). "
                "Evaluation results for this class may be unreliable."
            )

    if len(report.records) < settings.min_total_samples:
        report.errors.append(
            f"Total valid images ({len(report.records)}) is below the minimum "
            f"required for training ({settings.min_total_samples})."
        )

    if len(dist) < 2:
        report.errors.append(
            "At least 2 classes are required. Only found: "
            + str(list(dist.keys()))
        )

    if report.unreadable:
        report.warnings.append(
            f"{len(report.unreadable)} image(s) could not be decoded and were skipped."
        )

    logger.info(
        "Scanned %d valid images across %d classes from %s",
        len(report.records), len(dist), dataset_path,
    )
    return report


def scan_csv_dataset(csv_path: Path, base_dir: Optional[Path] = None) -> DatasetReport:
    """
    Scan a CSV manifest dataset.
    Expected columns: image_path, label
    image_path may be absolute or relative to base_dir / csv_path.parent.
    """
    report = DatasetReport()

    if not csv_path.exists():
        report.errors.append(f"CSV manifest not found: {csv_path}")
        return report

    root = base_dir or csv_path.parent
    hash_map: Dict[str, Path] = {}

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if "image_path" not in (reader.fieldnames or []) or \
           "label" not in (reader.fieldnames or []):
            report.errors.append(
                "CSV must have columns 'image_path' and 'label'."
            )
            return report

        for row in reader:
            img_path = Path(row["image_path"])
            if not img_path.is_absolute():
                img_path = root / img_path
            label = row["label"].strip()

            if not img_path.exists():
                report.unreadable.append(img_path)
                continue
            if not is_supported_format(img_path):
                report.unsupported.append(img_path)
                continue

            gray = load_image_gray(img_path)
            if gray is None:
                report.unreadable.append(img_path)
                continue

            fhash = _file_hash(img_path)
            if fhash in hash_map:
                report.duplicates.append((img_path, hash_map[fhash]))
            else:
                hash_map[fhash] = img_path
                report.records.append(ImageRecord(img_path, label, fhash))

    if len(report.records) < settings.min_total_samples:
        report.errors.append(
            f"Too few valid images ({len(report.records)}) for training."
        )

    return report


def scan_dataset(dataset_path: Optional[Path] = None) -> DatasetReport:
    """
    Auto-detect dataset format and scan.
    Checks for CSV manifest first; falls back to class-folder structure.
    """
    path = dataset_path or settings.data_dir

    # Try CSV manifest
    csv_candidates = list(path.glob("*.csv"))
    if csv_candidates:
        logger.info("Found CSV manifest: %s", csv_candidates[0])
        return scan_csv_dataset(csv_candidates[0], base_dir=path)

    # Fall back to class-folder
    return scan_class_folder_dataset(path)


# ── Split ─────────────────────────────────────────────────────────────────────

SplitResult = Tuple[List[ImageRecord], List[ImageRecord], List[ImageRecord]]


def split_dataset(
    report: DatasetReport,
    test_size: float = settings.test_size,
    val_size: float = settings.val_size,
    random_seed: int = settings.random_seed,
) -> SplitResult:
    """
    Stratified train / val / test split.

    Returns (train_records, val_records, test_records).

    Raises ValueError when:
    - The dataset is invalid.
    - Stratification is impossible due to small class sizes.
    """
    if not report.is_valid:
        raise ValueError(
            "Cannot split an invalid dataset. Errors: " + str(report.errors)
        )

    records = report.records
    labels = [r.label for r in records]

    # First split: separate test set
    try:
        train_val, test = train_test_split(
            records, test_size=test_size,
            stratify=labels, random_state=random_seed,
        )
    except ValueError as exc:
        raise ValueError(
            f"Stratified splitting failed (dataset may be too small): {exc}"
        ) from exc

    train_val_labels = [r.label for r in train_val]

    # Second split: separate val from train
    adjusted_val = val_size / (1.0 - test_size)
    try:
        train, val = train_test_split(
            train_val, test_size=adjusted_val,
            stratify=train_val_labels, random_state=random_seed,
        )
    except ValueError as exc:
        raise ValueError(
            f"Val split failed (dataset may be too small): {exc}"
        ) from exc

    logger.info(
        "Split — train: %d, val: %d, test: %d",
        len(train), len(val), len(test),
    )
    return train, val, test


# ── Persistence ───────────────────────────────────────────────────────────────

def save_dataset_summary(report: DatasetReport, output_path: Optional[Path] = None) -> Path:
    """Persist dataset scan results to a JSON file."""
    out = output_path or (settings.results_dir / "dataset_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2)
    logger.info("Dataset summary saved to %s", out)
    return out
