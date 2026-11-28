"""
test_lbp_svm.py — Tests for LBP feature extraction and SVM model.

All fixtures use synthetic random-noise images. These tests verify
software mechanics (correct output shapes, serialization, inference schema)
and do NOT constitute scientific evidence of fingerprint-to-blood-group
prediction.
"""

import numpy as np
import pytest

from app.models.lbp_svm import extract_lbp_features, LbpSvmModel, build_feature_matrix
from app.services.dataset_service import scan_class_folder_dataset, split_dataset
from app.config import settings


def test_lbp_feature_shape(gray_array):
    feat = extract_lbp_features(gray_array)
    expected_bins = settings.lbp_n_points + 2  # for 'uniform'
    assert feat.shape == (expected_bins,)
    assert feat.dtype == np.float32
    assert feat.sum() == pytest.approx(1.0, abs=1e-3)  # density=True histogram


def test_lbp_feature_different_images_produce_different_features():
    rng = np.random.default_rng(99)
    img1 = rng.random((64, 64)).astype(np.float32)
    img2 = rng.random((64, 64)).astype(np.float32)
    f1 = extract_lbp_features(img1)
    f2 = extract_lbp_features(img2)
    assert not np.allclose(f1, f2)


def test_build_feature_matrix(synthetic_dataset_dir):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    records = report.records[:10]
    X, labels = build_feature_matrix(records)
    assert X.shape[0] == len(labels)
    assert X.ndim == 2
    assert len(labels) <= 10


def test_lbp_svm_train_predict_save_load(synthetic_dataset_dir, tmp_path):
    report = scan_class_folder_dataset(synthetic_dataset_dir)
    train, val, test = split_dataset(report)

    model = LbpSvmModel()
    config = model.train(train, val, tune_hyperparams=False)

    assert "training_time_seconds" in config
    assert model.classes_ is not None
    assert len(model.classes_) == 3

    # Save and reload
    model_path = tmp_path / "lbp_svm.pkl"
    cfg_path = tmp_path / "lbp_svm_config.json"
    model.save(model_path, cfg_path)

    model2 = LbpSvmModel()
    model2.load(model_path, cfg_path)
    assert model2.classes_ == model.classes_

    # Predict on a test image
    from app.services.image_processing import preprocess_from_path_lbp_hog
    img = preprocess_from_path_lbp_hog(test[0].path)
    label, proba = model2.predict(img)
    assert label in model2.classes_
    if proba is not None:
        assert abs(sum(proba.values()) - 1.0) < 1e-3


def test_lbp_svm_untrained_raises():
    model = LbpSvmModel()
    with pytest.raises(RuntimeError):
        rng = np.random.default_rng(0)
        dummy = rng.random((64, 64)).astype(np.float32)
        model.predict(dummy)
