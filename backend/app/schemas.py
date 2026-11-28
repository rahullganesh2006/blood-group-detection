"""
schemas.py — Pydantic models for API request / response validation.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field


# ── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    message: str
    version: str = "1.0.0"


# ── Dataset ──────────────────────────────────────────────────────────────────

class ClassInfo(BaseModel):
    label: str
    count: int


class DatasetSummary(BaseModel):
    dataset_path: str
    total_images: int
    class_distribution: list[ClassInfo]
    unreadable_images: int
    duplicate_count: int
    warnings: list[str]
    errors: list[str]
    is_valid: bool
    min_samples_per_class: int
    max_samples_per_class: int


class DatasetValidateRequest(BaseModel):
    dataset_path: Optional[str] = None  # uses config default if None


# ── Training ─────────────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    dataset_path: Optional[str] = None


class TrainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    job_id: str
    status: str
    message: str


class ModelStatus(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    trained: bool
    training_in_progress: bool
    artifact_path: Optional[str] = None
    trained_at: Optional[str] = None
    classes: Optional[list[str]] = None
    error: Optional[str] = None


class AllModelsStatus(BaseModel):
    models: list[ModelStatus]


# ── Evaluation ───────────────────────────────────────────────────────────────

class MetricsReport(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    accuracy: Optional[float] = None
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    macro_f1: Optional[float] = None
    training_time_seconds: Optional[float] = None
    inference_time_ms: Optional[float] = None
    test_samples: Optional[int] = None
    classes: Optional[list[str]] = None
    per_class_report: Optional[dict[str, Any]] = None
    confusion_matrix: Optional[list[list[int]]] = None
    evaluated: bool = False
    evaluated_at: Optional[str] = None


class EvaluationSummary(BaseModel):
    models: list[MetricsReport]
    best_model_by_macro_f1: Optional[str] = None
    evaluation_metric: str = "macro_f1"


# ── Prediction ───────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    predicted_label: Optional[str] = None
    confidence: Optional[float] = None
    class_probabilities: Optional[dict[str, float]] = None
    experimental_use_only: bool = True
    disclaimer: str = (
        "This output is experimental and is NOT a medically verified "
        "blood-group result. Fingerprint-based blood-group prediction "
        "is not an established clinical diagnostic method."
    )
    preprocessing_info: Optional[dict[str, Any]] = None
    error: Optional[str] = None
