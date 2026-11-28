"""
hog_rf.py — HOG feature extraction + Random Forest classifier.

Design:
  - Uses scikit-image's hog() for feature extraction.
  - Configurable orientations, pixels-per-cell, and cells-per-block.
  - RandomForestClassifier with class_weight='balanced' for imbalance.
  - Validation-guided n_estimators selection.
  - Entire fitted model serialised to a single .pkl file.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

from app.config import settings
from app.services.image_processing import preprocess_from_path_lbp_hog
from app.services.dataset_service import ImageRecord

logger = logging.getLogger(__name__)

MODEL_KEY = "hog_rf"
_MODEL_PATH = settings.models_dir / "hog_rf.pkl"
_CONFIG_PATH = settings.models_dir / "hog_rf_config.json"


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_hog_features(
    image: np.ndarray,
    orientations: int = settings.hog_orientations,
    pixels_per_cell: Tuple[int, int] = settings.hog_pixels_per_cell,
    cells_per_block: Tuple[int, int] = settings.hog_cells_per_block,
) -> np.ndarray:
    """
    Extract HOG feature vector from a preprocessed grayscale image.

    Args:
        image: Float32 grayscale array (H, W), values in [0, 1].
        orientations: Number of orientation bins.
        pixels_per_cell: Cell size in pixels (rows, cols).
        cells_per_block: Block size in cells (rows, cols).

    Returns:
        1-D float32 HOG feature vector.
    """
    feat = hog(
        image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feat.astype(np.float32)


def build_feature_matrix(
    records: List[ImageRecord],
    orientations: int = settings.hog_orientations,
    pixels_per_cell: Tuple[int, int] = settings.hog_pixels_per_cell,
    cells_per_block: Tuple[int, int] = settings.hog_cells_per_block,
) -> Tuple[np.ndarray, List[str]]:
    """Build HOG feature matrix for a list of ImageRecords."""
    X, labels = [], []
    skipped = 0
    for rec in records:
        img = preprocess_from_path_lbp_hog(rec.path)
        if img is None:
            skipped += 1
            continue
        feat = extract_hog_features(img, orientations, pixels_per_cell,
                                     cells_per_block)
        X.append(feat)
        labels.append(rec.label)

    if skipped:
        logger.warning(
            "Skipped %d unreadable images during HOG feature extraction.", skipped
        )

    return np.array(X, dtype=np.float32), labels


# ── Training ──────────────────────────────────────────────────────────────────

class HogRfModel:
    """Wrapper around the HOG + Random Forest classifier."""

    def __init__(self):
        self.rf: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.classes_: Optional[List[str]] = None
        self.config: Dict = {}

    def train(
        self,
        train_records: List[ImageRecord],
        val_records: List[ImageRecord],
    ) -> Dict:
        """
        Train Random Forest on HOG features.

        Uses cross-validation on train+val to select n_estimators.
        Test set is never used during training or model selection.

        Returns training metadata dict.
        """
        logger.info("Extracting HOG features for training set…")
        X_train, y_train = build_feature_matrix(train_records)

        logger.info("Extracting HOG features for validation set…")
        X_val, y_val = build_feature_matrix(val_records)

        if len(X_train) == 0:
            raise ValueError("No valid training samples for HOG+RF.")

        X_tv = np.vstack([X_train, X_val])
        y_tv = y_train + y_val

        self.label_encoder = LabelEncoder()
        y_tv_enc = self.label_encoder.fit_transform(y_tv)
        self.classes_ = list(self.label_encoder.classes_)

        # Select n_estimators via cross-val on train+val
        best_n, best_score = 100, -1.0
        cv = StratifiedKFold(n_splits=5, shuffle=True,
                             random_state=settings.random_seed)
        for n in [50, 100, 200]:
            rf_candidate = RandomForestClassifier(
                n_estimators=n, class_weight="balanced",
                random_state=settings.random_seed, n_jobs=-1,
            )
            scores = cross_val_score(
                rf_candidate, X_tv, y_tv_enc,
                cv=cv, scoring="f1_macro", n_jobs=-1,
            )
            mean_score = float(np.mean(scores))
            logger.info("  n_estimators=%d  macro-F1 CV=%.4f", n, mean_score)
            if mean_score > best_score:
                best_score, best_n = mean_score, n

        logger.info("Selected n_estimators=%d (macro-F1=%.4f)", best_n, best_score)

        start_time = time.perf_counter()
        self.rf = RandomForestClassifier(
            n_estimators=best_n, class_weight="balanced",
            random_state=settings.random_seed, n_jobs=-1,
        )
        self.rf.fit(X_tv, y_tv_enc)
        elapsed = time.perf_counter() - start_time

        self.config = {
            "model_key": MODEL_KEY,
            "hog_orientations": settings.hog_orientations,
            "hog_pixels_per_cell": list(settings.hog_pixels_per_cell),
            "hog_cells_per_block": list(settings.hog_cells_per_block),
            "image_size": list(settings.image_size),
            "classes": self.classes_,
            "n_estimators": best_n,
            "cv_macro_f1": best_score,
            "training_time_seconds": elapsed,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
        }

        logger.info("HOG+RF training complete in %.1f s.", elapsed)
        return self.config

    def predict(self, image: np.ndarray) -> Tuple[str, Optional[Dict[str, float]]]:
        """
        Predict blood group for a preprocessed grayscale image.

        Label is derived from argmax of predict_proba to guarantee
        consistency between the displayed label and probability bars.

        Returns (predicted_label, class_probabilities_dict).
        """
        if self.rf is None or self.label_encoder is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        feat = extract_hog_features(image).reshape(1, -1)
        proba_arr = self.rf.predict_proba(feat)[0]
        # Use argmax of probabilities — guarantees label == top bar
        pred_idx = int(np.argmax(proba_arr))
        label = self.label_encoder.inverse_transform([pred_idx])[0]
        proba = {
            cls: float(p)
            for cls, p in zip(self.label_encoder.classes_, proba_arr)
        }
        return label, proba


    def save(self, model_path: Path = _MODEL_PATH,
             config_path: Path = _CONFIG_PATH) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"rf": self.rf, "label_encoder": self.label_encoder},
            model_path,
        )
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump(self.config, fh, indent=2)
        logger.info("HOG+RF model saved to %s", model_path)

    def load(self, model_path: Path = _MODEL_PATH,
             config_path: Path = _CONFIG_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        obj = joblib.load(model_path)
        self.rf = obj["rf"]
        self.label_encoder = obj["label_encoder"]
        self.classes_ = list(self.label_encoder.classes_)
        if config_path.exists():
            with open(config_path, encoding="utf-8") as fh:
                self.config = json.load(fh)
        logger.info("HOG+RF model loaded from %s", model_path)

    @staticmethod
    def is_trained() -> bool:
        return _MODEL_PATH.exists()
