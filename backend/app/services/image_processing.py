"""
image_processing.py — Reusable, configurable image preprocessing pipeline with auto-cropping.

All preprocessing parameters are sourced from config.py so that training
and inference use identical transformations.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.config import settings

logger = logging.getLogger(__name__)

# Supported formats (lower-case extensions)
SUPPORTED_EXTENSIONS = set(settings.supported_image_formats)


def crop_to_fingerprint_roi(gray: np.ndarray, padding: int = 8) -> np.ndarray:
    """
    Detect the fingerprint bounding box to remove blank paper margins,
    borders, and uneven backgrounds.
    
    Args:
        gray: Grayscale 2D array (H, W), uint8.
        padding: Extra pixels to preserve around the print boundary.
        
    Returns:
        Cropped grayscale 2D array focused strictly on the ridge structure.
    """
    if gray.size == 0:
        return gray

    h, w = gray.shape

    # Apply Otsu threshold to separate dark ink/ridges from light paper
    # or inverse if inverted
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find coordinates of active ridge pixels
    pts = np.argwhere(thresh > 0)
    
    # If the print covers at least 5% of the frame and isn't purely noise
    if len(pts) > (h * w * 0.03):
        ymin, xmin = pts.min(axis=0)
        ymax, xmax = pts.max(axis=0)

        # Ensure box is reasonable
        box_h = ymax - ymin
        box_w = xmax - xmin
        if box_h > 30 and box_w > 30 and (box_h < h * 0.98 or box_w < w * 0.98):
            ymin = max(0, ymin - padding)
            ymax = min(h, ymax + padding)
            xmin = max(0, xmin - padding)
            xmax = min(w, xmax + padding)
            return gray[ymin:ymax, xmin:xmax]

    return gray


def is_fingerprint_image(image_bytes: bytes) -> bool:
    """
    Heuristic check: returns True only if the image looks like a fingerprint.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return False

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Blank / solid image check
        std = float(np.std(gray))
        if std < 10.0:
            return False

        # 2. Edge density — fingerprints are rich in edges
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / edges.size
        if edge_density < 0.02 or edge_density > 0.65:
            return False

        # 3. Colour saturation — fingerprints are near-grayscale
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mean_saturation = float(np.mean(hsv[:, :, 1]))
        if mean_saturation > 75:
            return False

        return True
    except Exception as exc:
        logger.warning("Fingerprint check failed: %s", exc)
        return False


# ── Low-level helpers ─────────────────────────────────────────────────────────

def is_supported_format(path: Path) -> bool:
    """Return True if the file extension is in the supported set."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_image_rgb(path: Path) -> Optional[np.ndarray]:
    """
    Load an image from disk and return an RGB NumPy array.
    """
    try:
        img = Image.open(path).convert("RGB")
        return np.array(img)
    except (UnidentifiedImageError, OSError, Exception) as exc:
        logger.warning("Cannot load image %s: %s", path, exc)
        return None


def load_image_gray(path: Path) -> Optional[np.ndarray]:
    """
    Load an image from disk and return a grayscale NumPy array.
    """
    rgb = load_image_rgb(path)
    if rgb is None:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ── Preprocessing pipeline ────────────────────────────────────────────────────

def preprocess_for_lbp_hog(
    image: np.ndarray,
    target_size: Tuple[int, int] = settings.image_size,
    enhance_contrast: bool = True,
    denoise: bool = False,
    auto_crop: bool = True,
) -> np.ndarray:
    """
    Preprocess an image for LBP or HOG feature extraction with auto-crop.

    Steps:
    1. Convert to grayscale if colour.
    2. Auto-crop paper margins to center on minutiae ridges.
    3. Resize to ``target_size`` (H, W).
    4. Optional CLAHE contrast enhancement.
    5. Optional Gaussian denoising.
    6. Normalize to [0, 1] float32.
    """
    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    gray_u8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray

    # Auto-crop to fingerprint region if enabled
    if auto_crop:
        gray_u8 = crop_to_fingerprint_roi(gray_u8)

    # Resize — keep as uint8 for CLAHE
    gray_u8 = cv2.resize(gray_u8, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)

    # CLAHE contrast enhancement (requires uint8)
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_u8 = clahe.apply(gray_u8)

    # Denoise (Gaussian blur)
    if denoise:
        gray_u8 = cv2.GaussianBlur(gray_u8, (3, 3), 0)

    # Normalize to [0, 1] float32
    return (gray_u8.astype(np.float32) / 255.0)


def preprocess_for_cnn(
    image: np.ndarray,
    target_size: Tuple[int, int] = settings.image_size,
    normalize: bool = True,
    auto_crop: bool = True,
) -> np.ndarray:
    """
    Preprocess an image for CNN inference / training with auto-crop.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    gray_u8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray

    if auto_crop:
        gray_u8 = crop_to_fingerprint_roi(gray_u8)

    gray_u8 = cv2.resize(gray_u8, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_u8 = clahe.apply(gray_u8)

    arr = gray_u8.astype(np.float32)
    if normalize:
        arr /= 255.0

    return np.expand_dims(arr, axis=-1)


def preprocess_from_path_lbp_hog(path: Path) -> np.ndarray:
    img = load_image_gray(path)
    if img is None:
        raise ValueError(f"Could not load image at {path}")
    return preprocess_for_lbp_hog(img)


def preprocess_from_path_cnn(path: Path) -> np.ndarray:
    img = load_image_gray(path)
    if img is None:
        raise ValueError(f"Could not load image at {path}")
    return preprocess_for_cnn(img)


def preprocess_uploaded_bytes(
    image_bytes: bytes,
    model_key: str,
) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image from uploaded bytes.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if model_key in ("lbp_svm", "hog_rf", "ensemble"):
        return preprocess_for_lbp_hog(rgb, auto_crop=True)
    elif model_key == "cnn":
        return preprocess_for_cnn(rgb, auto_crop=True)
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
