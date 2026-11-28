"""
main.py — FastAPI application entry point.

Mounts all API routers and configures CORS for the React dev server.
Swagger UI is available at /docs.
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.api import health, dataset, prediction, evaluation

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("Blood Group Fingerprint API starting up…")
    logger.info("Dataset path: %s", settings.data_dir)
    logger.info("Models dir:   %s", settings.models_dir)
    logger.info("Results dir:  %s", settings.results_dir)
    logger.info("Swagger UI:   http://localhost:8000/docs")
    logger.info("=" * 60)
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Blood Group Fingerprint Analysis API",
    description=(
        "Academic research API for exploring blood-group classification "
        "from fingerprint images. **For experimental use only.** "
        "This is NOT a medical diagnostic system."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(health.router, prefix="/api")
app.include_router(dataset.router, prefix="/api")
app.include_router(prediction.router, prefix="/api")
app.include_router(evaluation.router, prefix="/api")

# ── Serve confusion matrix images as static files ────────────────────────────
cm_dir = settings.results_dir / "confusion_matrices"
cm_dir.mkdir(parents=True, exist_ok=True)
app.mount(
    "/static/results",
    StaticFiles(directory=str(settings.results_dir)),
    name="results",
)
