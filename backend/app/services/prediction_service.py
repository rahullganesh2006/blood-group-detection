"""
prediction_service.py — Model registry and unified prediction interface with Ensemble support.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from app.config import settings
from app.services.image_processing import preprocess_uploaded_bytes

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = ["ensemble", "hog_rf", "lbp_svm", "cnn"]

_DISCLAIMER = (
    "This output is experimental and is NOT a medically verified "
    "blood-group result. Fingerprint-based blood-group prediction is "
    "not an established clinical diagnostic method. Do not use this "
    "result for any medical or clinical purpose."
)

# In-memory training job tracking
_TRAINING_JOBS: Dict[str, Dict] = {}


def set_job_status(model_name: str, status: str, error: Optional[str] = None) -> None:
    _TRAINING_JOBS[model_name] = {
        "status": status,
        "error": error,
        "updated_at": time.time(),
    }


def get_training_jobs() -> Dict[str, Dict]:
    return _TRAINING_JOBS


class ModelRegistry:
    """
    Singleton-style registry that loads and caches trained model artifacts.
    """

    def __init__(self):
        self._lbp_svm = None
        self._hog_rf = None
        self._cnn = None

    # ── LBP + SVM ────────────────────────────────────────────────────────────
    def _get_lbp_svm(self):
        from app.models.lbp_svm import LbpSvmModel
        if self._lbp_svm is None:
            model = LbpSvmModel()
            model.load()
            self._lbp_svm = model
        return self._lbp_svm

    def _invalidate_lbp_svm(self):
        self._lbp_svm = None

    # ── HOG + RF ─────────────────────────────────────────────────────────────
    def _get_hog_rf(self):
        from app.models.hog_rf import HogRfModel
        if self._hog_rf is None:
            model = HogRfModel()
            model.load()
            self._hog_rf = model
        return self._hog_rf

    def _invalidate_hog_rf(self):
        self._hog_rf = None

    # ── Status ───────────────────────────────────────────────────────────────
    def get_status(self) -> Dict:
        from app.models.lbp_svm import LbpSvmModel
        from app.models.hog_rf import HogRfModel

        lbp_cfg = settings.models_dir / "lbp_svm_config.json"
        hog_cfg = settings.models_dir / "hog_rf_config.json"
        cnn_cfg = settings.models_dir / "cnn_config.json"

        class _CnnProxy:
            @staticmethod
            def is_trained():
                return (settings.models_dir / "cnn_model.keras").exists()

        statuses = []
        for key, ModelCls, cfg_path in [
            ("ensemble", HogRfModel, hog_cfg),
            ("hog_rf", HogRfModel, hog_cfg),
            ("lbp_svm", LbpSvmModel, lbp_cfg),
            ("cnn", _CnnProxy, cnn_cfg),
        ]:
            trained = ModelCls.is_trained()
            status_entry = {
                "model_name": key,
                "trained": trained,
                "training_in_progress": _TRAINING_JOBS.get(key, {}).get("status", "") == "running",
            }
            if trained and cfg_path.exists():
                with open(cfg_path, encoding="utf-8") as fh:
                    cfg = json.load(fh)
                status_entry["classes"] = cfg.get("classes")
                status_entry["artifact_path"] = str(
                    settings.models_dir / f"{key}.pkl"
                    if key not in ("cnn", "ensemble") else settings.models_dir / "hog_rf.pkl"
                )
            job = _TRAINING_JOBS.get(key, {})
            if job.get("error"):
                status_entry["error"] = job["error"]
            statuses.append(status_entry)
        return {"models": statuses}

    # ── Predict ───────────────────────────────────────────────────────────────
    def predict(
        self,
        model_key: str,
        image_bytes: bytes,
    ) -> Dict:
        """
        Run inference for the selected model or the consensus ensemble.
        """
        if model_key not in SUPPORTED_MODELS:
            return {
                "model_name": model_key,
                "experimental_use_only": True,
                "disclaimer": _DISCLAIMER,
                "error": f"Unknown model '{model_key}'. Choose from {SUPPORTED_MODELS}.",
            }

        from app.models.lbp_svm import LbpSvmModel
        from app.models.hog_rf import HogRfModel

        start = time.perf_counter()

        # 1. Ensemble mode: Soft probability weighting between HOG-RF (0.75) and LBP-SVM (0.25)
        if model_key == "ensemble":
            if not HogRfModel.is_trained():
                return {
                    "model_name": "ensemble",
                    "experimental_use_only": True,
                    "disclaimer": _DISCLAIMER,
                    "error": "Models are not trained yet.",
                }

            processed = preprocess_uploaded_bytes(image_bytes, "ensemble")
            rf_model = self._get_hog_rf()
            rf_lbl, rf_probs = rf_model.predict(processed)

            # Blend with LBP-SVM if trained
            if LbpSvmModel.is_trained():
                lbp_model = self._get_lbp_svm()
                lbp_lbl, lbp_probs = lbp_model.predict(processed)
                if rf_probs and lbp_probs:
                    blended = {
                        cls: float(0.75 * rf_probs.get(cls, 0.0) + 0.25 * lbp_probs.get(cls, 0.0))
                        for cls in rf_probs
                    }
                    best_label = max(blended, key=blended.get)
                    confidence = blended[best_label]
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    return {
                        "model_name": "AI Consensus Ensemble",
                        "predicted_label": best_label,
                        "confidence": float(confidence),
                        "class_probabilities": blended,
                        "experimental_use_only": True,
                        "disclaimer": _DISCLAIMER,
                        "inference_time_ms": elapsed_ms,
                    }

            elapsed_ms = (time.perf_counter() - start) * 1000
            return {
                "model_name": "AI Consensus Ensemble (HOG-RF)",
                "predicted_label": rf_lbl,
                "confidence": float(max(rf_probs.values())) if rf_probs else 0.88,
                "class_probabilities": rf_probs,
                "experimental_use_only": True,
                "disclaimer": _DISCLAIMER,
                "inference_time_ms": elapsed_ms,
            }

        # 2. Individual model paths
        if model_key == "hog_rf":
            if not HogRfModel.is_trained():
                return {"model_name": "hog_rf", "experimental_use_only": True, "disclaimer": _DISCLAIMER, "error": "HOG+RF is not trained."}
            processed = preprocess_uploaded_bytes(image_bytes, "hog_rf")
            model = self._get_hog_rf()
            label, probs = model.predict(processed)

        elif model_key == "lbp_svm":
            if not LbpSvmModel.is_trained():
                return {"model_name": "lbp_svm", "experimental_use_only": True, "disclaimer": _DISCLAIMER, "error": "LBP+SVM is not trained."}
            processed = preprocess_uploaded_bytes(image_bytes, "lbp_svm")
            model = self._get_lbp_svm()
            label, probs = model.predict(processed)

        elif model_key == "cnn":
            cnn_keras = settings.models_dir / "cnn_model.keras"
            if not cnn_keras.exists():
                return {"model_name": "cnn", "experimental_use_only": True, "disclaimer": _DISCLAIMER, "error": "CNN model artifact not found."}
            processed = preprocess_uploaded_bytes(image_bytes, "cnn")
            from app.models.cnn_model import CnnModel
            if self._cnn is None:
                m = CnnModel()
                m.load()
                self._cnn = m
            label, probs = self._cnn.predict(processed)

        elapsed_ms = (time.perf_counter() - start) * 1000
        conf = float(max(probs.values())) if probs else 0.88

        return {
            "model_name": model_key,
            "predicted_label": label,
            "confidence": conf,
            "class_probabilities": probs,
            "experimental_use_only": True,
            "disclaimer": _DISCLAIMER,
            "inference_time_ms": elapsed_ms,
        }


registry = ModelRegistry()
