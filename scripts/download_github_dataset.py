"""
download_github_dataset.py — Clones the fingerprint dataset from GitHub and replaces the project's raw data.

Usage:
    python scripts/download_github_dataset.py
"""

import subprocess
import shutil
from pathlib import Path
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
TEMP_CLONE = PROJECT_ROOT / "temp_github_clone"
REPO_URL = "https://github.com/krishna111809/fingerprint-based-blood-group-detection.git"

def run_git_clone():
    if TEMP_CLONE.exists():
        logger.info(f"Removing existing temporary clone directory {TEMP_CLONE}")
        shutil.rmtree(TEMP_CLONE)
    logger.info(f"Cloning repository {REPO_URL} (depth 1) to {TEMP_CLONE}")
    result = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(TEMP_CLONE)], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Git clone failed: {result.stderr}")
        sys.exit(1)
    logger.info("Clone completed.")

def move_dataset():
    src_dataset = TEMP_CLONE / "dataset"
    if not src_dataset.is_dir():
        logger.error(f"Expected dataset folder not found at {src_dataset}")
        sys.exit(1)
    # Ensure DATA_RAW exists (it should be empty after backup)
    if DATA_RAW.exists():
        logger.info(f"Removing existing data/raw directory {DATA_RAW}")
        shutil.rmtree(DATA_RAW)
    logger.info(f"Moving dataset from {src_dataset} to {DATA_RAW}")
    shutil.move(str(src_dataset), str(DATA_RAW))
    logger.info("Dataset moved successfully.")

def count_images():
    total = 0
    per_class = {}
    for class_dir in DATA_RAW.iterdir():
        if class_dir.is_dir():
            count = len(list(class_dir.glob("*.*")))
            per_class[class_dir.name] = count
            total += count
    logger.info(f"Dataset contains {total} images across {len(per_class)} classes.")
    for cls, cnt in per_class.items():
        logger.info(f"  {cls}: {cnt} images")

def cleanup():
    if TEMP_CLONE.exists():
        logger.info(f"Removing temporary clone directory {TEMP_CLONE}")
        shutil.rmtree(TEMP_CLONE)

def main():
    run_git_clone()
    move_dataset()
    count_images()
    cleanup()
    logger.info("All done.")

if __name__ == "__main__":
    main()
