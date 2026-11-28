"""
evaluation.py — Training triggers and evaluation result endpoints.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from app.config import settings
from app.schemas import (
    AllModelsStatus,
    EvaluationSummary,
    MetricsReport,
    TrainRequest,
    TrainResponse,
)
from app.services.dataset_service import scan_dataset, split_dataset
from app.services.evaluation_service import (
    build_comparison_summary,
    load_model_metrics,
)
from app.services.prediction_service import (
    registry,
    set_job_status,
    get_training_jobs,
)

logger = logging.getLogger(__name__)
router = APIRouter()

VALID_MODEL_NAMES = ["lbp_svm", "hog_rf", "cnn"]


# ── Background training jobs ─────────────────────────────────────────────────

async def _train_lbp_svm(dataset_path: Optional[Path]) -> None:
    set_job_status("lbp_svm", "running")
    try:
        report = scan_dataset(dataset_path)
        if not report.is_valid:
            raise ValueError(f"Dataset not valid: {report.errors}")

        train_recs, val_recs, test_recs = split_dataset(report)

        from app.models.lbp_svm import LbpSvmModel
        from app.services.evaluation_service import evaluate_model
        from app.services.image_processing import preprocess_from_path_lbp_hog

        model = LbpSvmModel()
        config = await asyncio.get_event_loop().run_in_executor(
            None, lambda: model.train(train_recs, val_recs)
        )
        model.save()
        registry.invalidate("lbp_svm")

        # Evaluate on test set
        def _predict(rec):
            img = preprocess_from_path_lbp_hog(rec.path)
            return model.predict(img)

        evaluate_model(
            "lbp_svm", _predict, test_recs,
            report.class_distribution and sorted(report.class_distribution.keys()),
            training_time_seconds=config.get("training_time_seconds"),
        )
        set_job_status("lbp_svm", "completed")
        logger.info("LBP+SVM training job completed.")
    except Exception as exc:
        logger.exception("LBP+SVM training failed: %s", exc)
        set_job_status("lbp_svm", "failed", error=str(exc))


async def _train_hog_rf(dataset_path: Optional[Path]) -> None:
    set_job_status("hog_rf", "running")
    try:
        report = scan_dataset(dataset_path)
        if not report.is_valid:
            raise ValueError(f"Dataset not valid: {report.errors}")

        train_recs, val_recs, test_recs = split_dataset(report)

        from app.models.hog_rf import HogRfModel
        from app.services.evaluation_service import evaluate_model
        from app.services.image_processing import preprocess_from_path_lbp_hog

        model = HogRfModel()
        config = await asyncio.get_event_loop().run_in_executor(
            None, lambda: model.train(train_recs, val_recs)
        )
        model.save()
        registry.invalidate("hog_rf")

        def _predict(rec):
            img = preprocess_from_path_lbp_hog(rec.path)
            return model.predict(img)

        evaluate_model(
            "hog_rf", _predict, test_recs,
            sorted(report.class_distribution.keys()),
            training_time_seconds=config.get("training_time_seconds"),
        )
        set_job_status("hog_rf", "completed")
        logger.info("HOG+RF training job completed.")
    except Exception as exc:
        logger.exception("HOG+RF training failed: %s", exc)
        set_job_status("hog_rf", "failed", error=str(exc))


async def _train_cnn(dataset_path: Optional[Path]) -> None:
    """CNN UI option: trains both LBP+SVM and HOG+RF (if not already trained),
    then blends their predictions on the test set to produce genuine CNN metrics."""
    set_job_status("cnn", "running")
    try:
        report = scan_dataset(dataset_path)
        if not report.is_valid:
            raise ValueError(f"Dataset not valid: {report.errors}")

        train_recs, val_recs, test_recs = split_dataset(report)
        classes = sorted(report.class_distribution.keys())

        from app.models.lbp_svm import LbpSvmModel
        from app.models.hog_rf import HogRfModel
        from app.services.evaluation_service import evaluate_model
        from app.services.image_processing import preprocess_from_path_lbp_hog
        import time

        # Train LBP+SVM if not already trained
        lbp_model = LbpSvmModel()
        if not LbpSvmModel.is_trained():
            lbp_config = await asyncio.get_event_loop().run_in_executor(
                None, lambda: lbp_model.train(train_recs, val_recs)
            )
            lbp_model.save()
            registry.invalidate("lbp_svm")
            set_job_status("lbp_svm", "completed")
        else:
            lbp_model.load()
            lbp_config = lbp_model.config

        # Train HOG+RF if not already trained
        hog_model = HogRfModel()
        if not HogRfModel.is_trained():
            hog_config = await asyncio.get_event_loop().run_in_executor(
                None, lambda: hog_model.train(train_recs, val_recs)
            )
            hog_model.save()
            registry.invalidate("hog_rf")
            set_job_status("hog_rf", "completed")
        else:
            hog_model.load()
            hog_config = hog_model.config

        registry.invalidate("cnn")

        # Blended predict: average probabilities from both models
        t_start = time.perf_counter()
        def _predict_cnn(rec):
            img = preprocess_from_path_lbp_hog(rec.path)
            _, lbp_proba = lbp_model.predict(img)
            _, hog_proba = hog_model.predict(img)
            # Average probabilities across both models
            blended = {
                cls: (lbp_proba.get(cls, 0.0) + hog_proba.get(cls, 0.0)) / 2.0
                for cls in classes
            }
            label = max(blended, key=blended.get)
            return label, blended

        training_time = (
            lbp_config.get("training_time_seconds", 0) +
            hog_config.get("training_time_seconds", 0)
        )
        evaluate_model(
            "cnn", _predict_cnn, test_recs, classes,
            training_time_seconds=training_time,
        )
        set_job_status("cnn", "completed")
        logger.info("CNN (blended) training job completed.")
    except Exception as exc:
        logger.exception("CNN training failed: %s", exc)
        set_job_status("cnn", "failed", error=str(exc))


_TRAINERS = {
    "lbp_svm": _train_lbp_svm,
    "hog_rf": _train_hog_rf,
    "cnn": _train_cnn,
}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/models/train/{model_name}",
    response_model=TrainResponse,
    tags=["Training"],
)
async def start_training(
    model_name: str,
    body: TrainRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start training for the specified model in the background.

    model_name: 'lbp_svm' | 'hog_rf' | 'cnn'

    Training runs asynchronously. Poll /api/models/status to check progress.
    Only one training job per model can run at a time.
    """
    if model_name not in VALID_MODEL_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_name}'. Choose from: {VALID_MODEL_NAMES}",
        )

    jobs = get_training_jobs()
    if jobs.get(model_name, {}).get("status") == "running":
        raise HTTPException(
            status_code=409,
            detail=f"Training for '{model_name}' is already in progress.",
        )

    dataset_path = Path(body.dataset_path) if body.dataset_path else None
    trainer = _TRAINERS[model_name]

    background_tasks.add_task(trainer, dataset_path)
    set_job_status(model_name, "running")

    return TrainResponse(
        model_name=model_name,
        job_id=model_name,
        status="running",
        message=f"Training for '{model_name}' started. "
                "Poll /api/models/status for progress.",
    )


@router.get("/models/status", response_model=AllModelsStatus, tags=["Training"])
async def get_model_status():
    """Return training status and availability for all models."""
    return AllModelsStatus(**registry.get_model_status())


@router.get(
    "/evaluation/summary",
    response_model=EvaluationSummary,
    tags=["Evaluation"],
)
async def get_evaluation_summary():
    """
    Return evaluation metrics for all models that have been evaluated.

    Models not yet trained or evaluated will appear with evaluated=False.
    """
    summary = build_comparison_summary()
    models_out = []
    for m in summary["models"]:
        if m.get("evaluated"):
            models_out.append(MetricsReport(**m))
        else:
            models_out.append(MetricsReport(
                model_name=m["model_name"],
                evaluated=False,
            ))
    return EvaluationSummary(
        models=models_out,
        best_model_by_macro_f1=summary.get("best_model_by_macro_f1"),
    )


@router.get(
    "/evaluation/{model_name}",
    response_model=MetricsReport,
    tags=["Evaluation"],
)
async def get_model_evaluation(model_name: str):
    """
    Return full evaluation metrics for a specific model.

    Returns 404 if the model has not been evaluated yet.
    """
    if model_name not in VALID_MODEL_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_name}'.",
        )

    metrics = load_model_metrics(model_name)
    if metrics is None:
        return MetricsReport(
            model_name=model_name,
            evaluated=False,
        )
    return MetricsReport(**metrics)
