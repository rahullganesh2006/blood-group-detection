"""
test_api.py — FastAPI endpoint integration tests.

Uses the TestClient / AsyncClient. Tests cover:
  - Health endpoint.
  - Dataset scan (with synthetic dir).
  - Predict endpoint (when model not trained → structured error).
  - Invalid uploads.
"""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


# ── Health ────────────────────────────────────────────────────────────────────

def test_health_ok(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data


# ── Dataset ───────────────────────────────────────────────────────────────────

def test_dataset_summary_default_path(client):
    """Default data/raw path — likely empty, should not crash."""
    resp = client.get("/api/dataset/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_images" in data
    assert "is_valid" in data


def test_dataset_validate_nonexistent_path(client):
    resp = client.post(
        "/api/dataset/validate",
        json={"dataset_path": "/absolutely/nonexistent/path"},
    )
    assert resp.status_code == 404


# ── Models status ─────────────────────────────────────────────────────────────

def test_models_status(client):
    resp = client.get("/api/models/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    names = [m["model_name"] for m in data["models"]]
    assert "lbp_svm" in names
    assert "hog_rf" in names
    assert "cnn" in names


# ── Evaluation summary ────────────────────────────────────────────────────────

def test_evaluation_summary(client):
    resp = client.get("/api/evaluation/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert "evaluation_metric" in data


def test_evaluation_unevaluated_model(client):
    # lbp_svm won't be evaluated in CI; expect evaluated=False
    resp = client.get("/api/evaluation/lbp_svm")
    assert resp.status_code == 200
    data = resp.json()
    assert "model_name" in data


def test_evaluation_invalid_model(client):
    resp = client.get("/api/evaluation/nonexistent_model")
    assert resp.status_code == 400


# ── Prediction ────────────────────────────────────────────────────────────────

def _make_image_bytes(size=(64, 64)) -> bytes:
    rng = np.random.default_rng(99)
    arr = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_predict_untrained_model(client):
    """When no model is trained, predict should return a structured error (not crash)."""
    img_bytes = _make_image_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"model_name": "lbp_svm"},
    )
    # Should return 200 with an error field (not 500)
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("experimental_use_only") is True
    assert data.get("disclaimer") is not None


def test_predict_invalid_model_name(client):
    img_bytes = _make_image_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"model_name": "invalid_model"},
    )
    assert resp.status_code == 400


def test_predict_empty_file(client):
    resp = client.post(
        "/api/predict",
        files={"file": ("empty.png", b"", "image/png")},
        data={"model_name": "lbp_svm"},
    )
    assert resp.status_code == 400


def test_predict_response_has_disclaimer(client):
    img_bytes = _make_image_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("test.png", img_bytes, "image/png")},
        data={"model_name": "lbp_svm"},
    )
    data = resp.json()
    assert "disclaimer" in data
    assert len(data["disclaimer"]) > 10
