"""
cnn_model.py — CNN training pipeline using TensorFlow / Keras.

Design:
  - Baseline CNN architecture with configurable input size and n_classes.
  - Training-only data augmentation via Keras layers.
  - Validation-based EarlyStopping + ModelCheckpoint.
  - Class-imbalance handled via class_weight computation.
  - Preprocessing config saved alongside the model for consistent inference.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.services.image_processing import preprocess_from_path_cnn
from app.services.dataset_service import ImageRecord

logger = logging.getLogger(__name__)

MODEL_KEY = "cnn"
_MODEL_PATH = settings.models_dir / "cnn_model.keras"
_CONFIG_PATH = settings.models_dir / "cnn_config.json"

# Lazily import TF to avoid slow startup when not training CNN
try:
    import tensorflow as tf
    from tensorflow import keras
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False
    logger.warning("TensorFlow not available. CNN training will be disabled.")


# ── Architecture ─────────────────────────────────────────────────────────────

def build_cnn(
    input_shape: Tuple[int, int, int],
    n_classes: int,
    learning_rate: float = settings.cnn_learning_rate,
) -> "keras.Model":
    """
    Build a baseline CNN for fingerprint classification.

    Architecture:
      Input → AugmentationLayers (train only) →
      Conv2D(32) → BN → MaxPool →
      Conv2D(64) → BN → MaxPool →
      Conv2D(128) → BN → GlobalAvgPool →
      Dense(256) → Dropout(0.5) →
      Dense(n_classes, softmax)

    Args:
        input_shape: (H, W, C).
        n_classes: Number of output classes.
        learning_rate: Adam learning rate.

    Returns:
        Compiled Keras model.
    """
    if not _TF_AVAILABLE:
        raise RuntimeError("TensorFlow is not installed.")

    inputs = keras.Input(shape=input_shape)

    # Training-only augmentation — ONLY intensity transforms.
    # Do NOT use RandomFlip or RandomRotation: ridge orientation and
    # pattern type (whorl/loop/arch) are the discriminative features;
    # flipping/rotating destroys this signal and causes the CNN to
    # learn random noise instead.
    x = keras.layers.RandomZoom(0.08)(inputs)
    x = keras.layers.RandomBrightness(0.15)(x)
    x = keras.layers.RandomContrast(0.15)(x)

    # Block 1 — local texture
    x = keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling2D()(x)

    # Block 2 — ridge patterns
    x = keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling2D()(x)

    # Block 3 — global structure
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)

    # Classifier head
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dropout(0.4)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="fingerprint_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Data helpers ──────────────────────────────────────────────────────────────

def records_to_numpy(
    records: List[ImageRecord],
    class_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load images as CNN input arrays and encode labels."""
    X, y = [], []
    skipped = 0
    for rec in records:
        img = preprocess_from_path_cnn(rec.path)
        if img is None:
            skipped += 1
            continue
        X.append(img)
        y.append(class_to_idx[rec.label])

    if skipped:
        logger.warning("Skipped %d images during CNN data loading.", skipped)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def compute_class_weights(y: np.ndarray, n_classes: int) -> Dict[int, float]:
    """
    Compute balanced class weights to handle class imbalance.
    Weight_i = n_total / (n_classes * count_i)
    """
    counts = np.bincount(y, minlength=n_classes).astype(float)
    n_total = len(y)
    weights: Dict[int, float] = {}
    for i in range(n_classes):
        if counts[i] > 0:
            weights[i] = n_total / (n_classes * counts[i])
        else:
            weights[i] = 1.0
    return weights


# ── Model wrapper ─────────────────────────────────────────────────────────────

class CnnModel:
    """Wrapper for the Keras CNN model."""

    def __init__(self):
        self.model: Optional["keras.Model"] = None
        self.class_to_idx: Optional[Dict[str, int]] = None
        self.idx_to_class: Optional[Dict[int, str]] = None
        self.classes_: Optional[List[str]] = None
        self.config: Dict = {}
        self.history: Optional[Dict] = None

    def train(
        self,
        train_records: List[ImageRecord],
        val_records: List[ImageRecord],
    ) -> Dict:
        """
        Train the CNN.

        Augmentation is applied automatically by Keras during training forward
        passes and disabled during validation (training=False).

        Returns training metadata including best val_accuracy.
        """
        if not _TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for CNN training.")

        # Build class mappings from training records
        classes = sorted(set(r.label for r in train_records))
        self.classes_ = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.idx_to_class = {i: c for i, c in enumerate(classes)}

        logger.info("Loading CNN training data (%d records)…", len(train_records))
        X_train, y_train = records_to_numpy(train_records, self.class_to_idx)

        logger.info("Loading CNN validation data (%d records)…", len(val_records))
        # Filter val records to known classes
        val_records_filtered = [r for r in val_records if r.label in self.class_to_idx]
        X_val, y_val = records_to_numpy(val_records_filtered, self.class_to_idx)

        n_classes = len(classes)
        input_shape = (*settings.image_size, 3)

        self.model = build_cnn(input_shape, n_classes)
        self.model.summary(print_fn=logger.debug)

        # Class weights
        class_weights = compute_class_weights(y_train, n_classes)

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=settings.cnn_early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(_MODEL_PATH),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
            ),
        ]

        start_time = time.perf_counter()
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=settings.cnn_epochs,
            batch_size=settings.cnn_batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
        elapsed = time.perf_counter() - start_time

        self.history = {k: [float(v) for v in vals]
                        for k, vals in history.history.items()}

        best_val_acc = max(history.history.get("val_accuracy", [0]))
        best_val_loss = min(history.history.get("val_loss", [float("inf")]))

        self.config = {
            "model_key": MODEL_KEY,
            "image_size": list(settings.image_size),
            "classes": self.classes_,
            "class_to_idx": self.class_to_idx,
            "n_classes": n_classes,
            "epochs_trained": len(history.history["loss"]),
            "best_val_accuracy": best_val_acc,
            "best_val_loss": best_val_loss,
            "training_time_seconds": elapsed,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
        }

        logger.info(
            "CNN training complete in %.1f s. Best val_acc=%.4f",
            elapsed, best_val_acc,
        )
        return self.config

    def predict(self, image: np.ndarray) -> Tuple[str, Optional[Dict[str, float]]]:
        """
        Predict blood group for a preprocessed RGB image (H, W, 3).

        Returns (predicted_label, class_probabilities_dict).
        """
        if self.model is None or self.idx_to_class is None:
            raise RuntimeError("CNN model not loaded. Call train() or load().")
        x = np.expand_dims(image, axis=0)  # (1, H, W, 3)
        proba_arr = self.model.predict(x, verbose=0)[0]
        pred_idx = int(np.argmax(proba_arr))
        label = self.idx_to_class[pred_idx]
        proba = {
            self.idx_to_class[i]: float(p)
            for i, p in enumerate(proba_arr)
        }
        return label, proba

    def save_config(self, config_path: Path = _CONFIG_PATH) -> None:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump(self.config, fh, indent=2)
        logger.info("CNN config saved to %s", config_path)

    def load(self, model_path: Path = _MODEL_PATH,
             config_path: Path = _CONFIG_PATH) -> None:
        if not _TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required to load the CNN model.")
        if not model_path.exists():
            raise FileNotFoundError(f"CNN model not found: {model_path}")
        self.model = keras.models.load_model(str(model_path))
        if config_path.exists():
            with open(config_path, encoding="utf-8") as fh:
                self.config = json.load(fh)
            self.classes_ = self.config.get("classes", [])
            self.class_to_idx = self.config.get("class_to_idx", {})
            self.idx_to_class = {int(i): c for i, c in
                                  enumerate(self.classes_)}
        logger.info("CNN model loaded from %s", model_path)

    @staticmethod
    def is_trained() -> bool:
        return _MODEL_PATH.exists()

    @staticmethod
    def tf_available() -> bool:
        return _TF_AVAILABLE
