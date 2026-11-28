"""
backup_synthetic_dataset.py — Safely backs up the current synthetic dataset.

Usage:
    python scripts/backup_synthetic_dataset.py
"""

import shutil
from pathlib import Path
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # scripts/.. => project root
DATA_RAW = PROJECT_ROOT / "data" / "raw"
BACKUP_DIR = PROJECT_ROOT / "data" / "synthetic_backup"

def main():
    if not DATA_RAW.exists():
        logger.error(f"Synthetic dataset folder not found: {DATA_RAW}")
        sys.exit(1)

    # Ensure the backup directory is empty
    if BACKUP_DIR.exists():
        logger.info(f"Removing existing backup directory: {BACKUP_DIR}")
        shutil.rmtree(BACKUP_DIR)

    logger.info(f"Copying synthetic data from {DATA_RAW} to backup location {BACKUP_DIR}")
    shutil.copytree(DATA_RAW, BACKUP_DIR)
    logger.info("Backup completed successfully.")

if __name__ == "__main__":
    main()
