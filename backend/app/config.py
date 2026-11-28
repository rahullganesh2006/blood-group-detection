"""
config.py — Application configuration via environment variables.
All settings have sensible defaults for local development.
"""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Project paths ────────────────────────────────────────────────────────
    project_root: Path = Path(__file__).resolve().parent.parent.parent
    data_dir: Path = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    artifacts_dir: Path = Path(__file__).resolve().parent.parent.parent / "artifacts"
    models_dir: Path = Path(__file__).resolve().parent.parent.parent / "artifacts" / "models"
    results_dir: Path = Path(__file__).resolve().parent.parent.parent / "artifacts" / "results"

    # ── Dataset settings ─────────────────────────────────────────────────────
    supported_classes: list[str] = [
        "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"
    ]
    supported_image_formats: list[str] = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
    min_samples_per_class: int = 10   # warn below this
    min_total_samples: int = 50       # block training below this

    # ── Preprocessing ────────────────────────────────────────────────────────
    image_size: tuple[int, int] = (128, 128)   # (height, width)
    random_seed: int = 42

    # ── Train / val / test split ratios ──────────────────────────────────────
    test_size: float = 0.15
    val_size: float = 0.15            # fraction of remaining after test split

    # ── LBP settings ─────────────────────────────────────────────────────────
    lbp_n_points: int = 24           # number of neighbours
    lbp_radius: float = 3.0          # radius of LBP circle
    lbp_method: str = "uniform"      # LBP method

    # ── HOG settings ─────────────────────────────────────────────────────────
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (8, 8)
    hog_cells_per_block: tuple[int, int] = (2, 2)

    # ── CNN settings ─────────────────────────────────────────────────────────
    cnn_epochs: int = 50
    cnn_batch_size: int = 32
    cnn_early_stopping_patience: int = 10
    cnn_learning_rate: float = 1e-3

    # ── API settings ─────────────────────────────────────────────────────────
    allowed_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]
    max_upload_size_mb: int = 10

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure artifact directories exist at import time
settings.models_dir.mkdir(parents=True, exist_ok=True)
settings.results_dir.mkdir(parents=True, exist_ok=True)
(settings.results_dir / "confusion_matrices").mkdir(parents=True, exist_ok=True)
