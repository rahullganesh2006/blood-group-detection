"""
test_hog_rf.py — Tests for HOG feature extraction and Random Forest model.
"""

import numpy as np
import pytest

from app.models.hog_rf import extract_hog_features, HogRfModel, build_feature_matrix
from app.services.dataset_service import scan_class_folder_dataset, split_dataset
from app.config import settings


def test_hog_feature_shape(gray_array):
    feat = extract_hog_features(gray_array)
    assert feat.ndim == 1
    assert feat.dtype == np.float32
    assert len(feat) > 0


def test_hog_consistent_length(gray_array):
    """All images of the same size should produce identical-length HOG vectors."""
    f1 = extract_hog_features(gray_array)
    rng = np.random.default_rng(7)
    other = rng.random((64, 64)).astype(np.float32)
    f2 = extract_hog_features(other)
    assert len(f1) == len(f2)


def test_build_feature_matrix_shape(synthetic_dataset_dir):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    records = report.records[:8]
    X, labels = build_feature_matrix(records)
    assert X.shape[0] == len(labels)


def test_hog_rf_train_predict_save_load(synthetic_dataset_dir, tmp_path):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    train, val, test = split_dataset(report)

    model = HogRfModel()
    config = model.train(train, val)

    assert "training_time_seconds" in config
    assert model.classes_ is not None
    assert len(model.classes_) == 3

    # Save and reload
    model_path = tmp_path / "hog_rf.pkl"
    cfg_path = tmp_path / "hog_rf_config.json"
    model.save(model_path, cfg_path)

    model2 = HogRfModel()
    model2.load(model_path, cfg_path)
    assert model2.classes_ == model.classes_

    from app.services.image_processing import preprocess_from_path_lbp_hog
    img = preprocess_from_path_lbp_hog(test[0].path)
    label, proba = model2.predict(img)
    assert label in model2.classes_
    assert abs(sum(proba.values()) - 1.0) < 1e-3


def test_hog_rf_untrained_raises():
    model = HogRfModel()
    with pytest.raises(RuntimeError):
        rng = np.random.default_rng(0)
        dummy = rng.random((64, 64)).astype(np.float32)
        model.predict(dummy)
