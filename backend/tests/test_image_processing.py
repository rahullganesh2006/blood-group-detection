"""
test_image_processing.py — Tests for image loading and preprocessing.
"""

import numpy as np
import pytest
from pathlib import Path
from PIL import Image

from app.services.image_processing import (
    is_supported_format,
    load_image_rgb,
    load_image_gray,
    preprocess_for_lbp_hog,
    preprocess_for_cnn,
    preprocess_uploaded_bytes,
)
from app.config import settings


def test_supported_format_jpg():
    assert is_supported_format(Path("img.jpg")) is True


def test_supported_format_png():
    assert is_supported_format(Path("sample.PNG")) is True  # case-insensitive


def test_unsupported_format_txt():
    assert is_supported_format(Path("notes.txt")) is False


def test_load_image_rgb(synthetic_dataset_dir):
    path = next((synthetic_dataset_dir / "A+").glob("*.png"))
    img = load_image_rgb(path)
    assert img is not None
    assert img.ndim == 3
    assert img.shape[2] == 3


def test_load_image_gray(synthetic_dataset_dir):
    path = next((synthetic_dataset_dir / "A+").glob("*.png"))
    img = load_image_gray(path)
    assert img is not None
    assert img.ndim == 2


def test_load_nonexistent_image():
    assert load_image_rgb(Path("/nonexistent/path/img.jpg")) is None


def test_preprocess_lbp_hog_output_shape(gray_array):
    result = preprocess_for_lbp_hog(gray_array, target_size=(128, 128))
    assert result.shape == (128, 128)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_preprocess_cnn_output_shape(rgb_array):
    result = preprocess_for_cnn(rgb_array, target_size=(128, 128))
    assert result.shape == (128, 128, 3)
    assert result.dtype == np.float32


def test_preprocess_uploaded_bytes_lbp(single_image_bytes):
    result = preprocess_uploaded_bytes(single_image_bytes, mode="lbp_hog")
    assert result is not None
    assert result.ndim == 2


def test_preprocess_uploaded_bytes_cnn(single_image_bytes):
    result = preprocess_uploaded_bytes(single_image_bytes, mode="cnn")
    assert result is not None
    assert result.ndim == 3
    assert result.shape[2] == 3


def test_preprocess_invalid_bytes():
    result = preprocess_uploaded_bytes(b"not_an_image", mode="lbp_hog")
    assert result is None
