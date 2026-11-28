"""
dataset.py — Dataset validation and summary endpoints.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.config import settings
from app.schemas import DatasetSummary, ClassInfo, DatasetValidateRequest
from app.services.dataset_service import scan_dataset, save_dataset_summary

logger = logging.getLogger(__name__)
router = APIRouter()

_cache: dict = {"report": None, "mtime": None, "path": None}


def _report_to_response(report, dataset_path: Path) -> DatasetSummary:
    dist = report.class_distribution
    return DatasetSummary(
        dataset_path=str(dataset_path),
        total_images=len(report.records),
        class_distribution=[
            ClassInfo(label=k, count=int(v)) for k, v in sorted(dist.items())
        ],
        unreadable_images=len(report.unreadable),
        duplicate_count=len(report.duplicates),
        warnings=report.warnings,
        errors=report.errors,
        is_valid=report.is_valid,
        min_samples_per_class=min(dist.values()) if dist else 0,
        max_samples_per_class=max(dist.values()) if dist else 0,
    )


@router.get("/dataset/summary", response_model=DatasetSummary, tags=["Dataset"])
async def get_dataset_summary(
    dataset_path: Optional[str] = Query(None, description="Override dataset directory")
):
    path = Path(dataset_path) if dataset_path else settings.data_dir
    try:
        mtime = path.stat().st_mtime if path.exists() else None
        if (_cache["report"] is None or _cache["path"] != path or _cache["mtime"] != mtime):
            report = scan_dataset(path)
            save_dataset_summary(report)
            _cache["report"] = report
            _cache["mtime"] = mtime
            _cache["path"] = path
        return _report_to_response(_cache["report"], path)
    except Exception as exc:
        logger.exception("Dataset scan failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Dataset scan error: {exc}") from exc


@router.post("/dataset/validate", response_model=DatasetSummary, tags=["Dataset"])
async def validate_dataset(body: DatasetValidateRequest):
    """
    Validate the dataset at the given path.
    Reports class distribution, unreadable images, duplicates, and issues.
    """
    path = Path(body.dataset_path) if body.dataset_path else settings.data_dir
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset path not found: {path}",
        )
    try:
        report = scan_dataset(path)
        save_dataset_summary(report)
        return _report_to_response(report, path)
    except Exception as exc:
        logger.exception("Dataset validation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
