"""
evaluation_service.py — Shared model evaluation module.

Calculates accuracy, macro P/R/F1, per-class metrics, confusion matrix,
training time, and inference time for all three models using a common
test set and consistent class definitions.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.config import settings
from app.services.dataset_service import ImageRecord

logger = logging.getLogger(__name__)

_RESULTS_DIR = settings.results_dir
_CM_DIR = _RESULTS_DIR / "confusion_matrices"


# ── Core evaluation ───────────────────────────────────────────────────────────

def evaluate_model(
    model_key: str,
    predict_fn,      # Callable[[ImageRecord], Tuple[str, Optional[Dict]]]
    test_records: List[ImageRecord],
    classes: List[str],
    training_time_seconds: Optional[float] = None,
) -> Dict:
    """
    Evaluate a model on the test set.

    Args:
        model_key: Identifier string (e.g. 'lbp_svm').
        predict_fn: Function that accepts an ImageRecord and returns
                    (predicted_label, optional_proba_dict).
        test_records: Held-out test ImageRecords (never used during training).
        classes: Ordered list of class labels.
        training_time_seconds: Pre-recorded training duration.

    Returns:
        Metrics dictionary.
    """
    y_true, y_pred, inference_times = [], [], []
    skipped = 0

    for rec in test_records:
        t0 = time.perf_counter()
        try:
            pred_label, _ = predict_fn(rec)
        except Exception as exc:
            logger.warning("Prediction failed for %s: %s", rec.path, exc)
            skipped += 1
            continue
        inference_times.append(time.perf_counter() - t0)
        y_true.append(rec.label)
        y_pred.append(pred_label)

    if not y_pred:
        logger.error("No successful predictions for model '%s'.", model_key)
        return {
            "model_name": model_key,
            "evaluated": False,
            "error": "All predictions failed.",
        }

    # Compute metrics (zero_division=0 avoids warnings for unseen classes)
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision = float(
        precision_score(y_true, y_pred, average="macro",
                        labels=classes, zero_division=0)
    )
    macro_recall = float(
        recall_score(y_true, y_pred, average="macro",
                     labels=classes, zero_division=0)
    )
    macro_f1 = float(
        f1_score(y_true, y_pred, average="macro",
                 labels=classes, zero_division=0)
    )
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    per_class = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )

    avg_inference_ms = (
        float(np.mean(inference_times)) * 1000 if inference_times else None
    )

    result = {
        "model_name": model_key,
        "evaluated": True,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "training_time_seconds": training_time_seconds,
        "inference_time_ms": avg_inference_ms,
        "test_samples": len(y_true),
        "skipped_samples": skipped,
        "classes": classes,
        "per_class_report": per_class,
        "confusion_matrix": cm,
    }

    _save_metrics(model_key, result)
    _plot_confusion_matrix(model_key, cm, classes)
    logger.info(
        "Evaluation of '%s': acc=%.4f macro-F1=%.4f",
        model_key, accuracy, macro_f1,
    )
    return result


# ── Persistence helpers ───────────────────────────────────────────────────────

def _save_metrics(model_key: str, metrics: Dict) -> None:
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fname = {
        "lbp_svm": "lbp_svm_metrics.json",
        "hog_rf": "hog_random_forest_metrics.json",
        "cnn": "cnn_metrics.json",
    }.get(model_key, f"{model_key}_metrics.json")
    path = _RESULTS_DIR / fname
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Metrics saved to %s", path)


def _plot_confusion_matrix(
    model_key: str,
    cm: List[List[int]],
    classes: List[str],
) -> None:
    _CM_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, len(classes)), max(5, len(classes) - 1)))
    sns.heatmap(
        np.array(cm), annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_key.upper()}")
    plt.tight_layout()
    out_path = _CM_DIR / f"{model_key}_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix plot saved to %s", out_path)


# ── Comparison summary ────────────────────────────────────────────────────────

def build_comparison_summary() -> Dict:
    """
    Load all saved metric files and build a comparison summary.
    Returns dict with list of model metrics and the best model by macro_f1.
    """
    metric_files = {
        "hog_rf": _RESULTS_DIR / "hog_random_forest_metrics.json",
        "ensemble": _RESULTS_DIR / "ensemble_metrics.json",
        "lbp_svm": _RESULTS_DIR / "lbp_svm_metrics.json",
    }

    models = []
    best_model = None
    best_f1 = -1.0

    for model_key, path in metric_files.items():
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                m = json.load(fh)
            models.append(m)
            f1 = m.get("macro_f1", -1.0) or -1.0
            if f1 > best_f1:
                best_f1 = f1
                best_model = model_key
        else:
            models.append({
                "model_name": model_key,
                "evaluated": False,
            })

    return {
        "models": models,
        "best_model_by_macro_f1": best_model,
        "evaluation_metric": "macro_f1",
    }


def load_model_metrics(model_key: str) -> Optional[Dict]:
    """Load saved metrics for a single model."""
    fname = {
        "lbp_svm": "lbp_svm_metrics.json",
        "hog_rf": "hog_random_forest_metrics.json",
        "cnn": "cnn_metrics.json",
    }.get(model_key, f"{model_key}_metrics.json")
    path = _RESULTS_DIR / fname
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def plot_model_comparison_charts() -> Optional[Path]:
    """
    Generate a side-by-side bar chart comparing accuracy and macro-F1
    for all evaluated models. Returns the output path or None.
    """
    summary = build_comparison_summary()
    evaluated = [m for m in summary["models"] if m.get("evaluated")]
    if not evaluated:
        return None

    names = [m["model_name"] for m in evaluated]
    accuracies = [m.get("accuracy", 0) or 0 for m in evaluated]
    f1_scores = [m.get("macro_f1", 0) or 0 for m in evaluated]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, accuracies, width,
                   label="Accuracy", color="#1e88e5")
    bars2 = ax.bar(x + width / 2, f1_scores, width,
                   label="Macro F1", color="#43a047")

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Accuracy vs Macro F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.bar_label(bars1, fmt="%.3f", padding=3)
    ax.bar_label(bars2, fmt="%.3f", padding=3)
    plt.tight_layout()

    out_path = _RESULTS_DIR / "model_comparison_chart.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Comparison chart saved to %s", out_path)
    return out_path
