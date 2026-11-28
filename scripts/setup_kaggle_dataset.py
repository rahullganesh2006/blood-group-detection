"""
setup_kaggle_dataset.py — Interactive Kaggle dataset download helper.

Usage:
    python scripts/setup_kaggle_dataset.py

This script:
1. Checks for kaggle.json credentials.
2. Downloads the fingerprint blood-group dataset.
3. Verifies the class-folder structure.
4. Prints a dataset summary.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

DATASET_SLUG = "rajumavinmar/finger-print-based-blood-group-dataset"
EXPECTED_CLASSES = {"A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"}


def check_kaggle_credentials():
    """Check for kaggle.json in the standard location."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"

    if kaggle_json.exists():
        print(f"✅ Found kaggle.json at {kaggle_json}")
        return True

    print("❌ kaggle.json not found.")
    print()
    print("To set up Kaggle credentials:")
    print("  1. Go to https://www.kaggle.com/settings")
    print("  2. Scroll to 'API' section → click 'Create New Token'")
    print("  3. A file 'kaggle.json' will be downloaded")
    print(f"  4. Move it to: {kaggle_dir / 'kaggle.json'}")
    print()
    print("Windows PowerShell:")
    print(f"  New-Item -ItemType Directory -Force -Path '{kaggle_dir}'")
    print(f"  Move-Item $env:USERPROFILE\\Downloads\\kaggle.json '{kaggle_json}'")
    return False


def download_dataset():
    """Download the dataset via kaggle CLI."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    print(f"\n📥 Downloading dataset: {DATASET_SLUG}")
    print(f"   Destination: {DATA_RAW}")
    print("   This may take a few minutes...\n")

    result = subprocess.run(
        [
            sys.executable, "-m", "kaggle",
            "datasets", "download",
            "-d", DATASET_SLUG,
            "-p", str(DATA_RAW),
            "--unzip",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print("❌ Download failed:")
        print(result.stderr)
        return False

    print("✅ Download complete.")
    return True


def verify_structure():
    """Verify the class-folder structure after download."""
    print("\n🔍 Verifying dataset structure...")

    # Look for class folders — the dataset may be nested in a subdirectory
    all_dirs = [d for d in DATA_RAW.rglob("*") if d.is_dir() and d.name in EXPECTED_CLASSES]

    if not all_dirs:
        # Try one level deeper
        for subdir in DATA_RAW.iterdir():
            if subdir.is_dir():
                nested = [d for d in subdir.iterdir() if d.is_dir() and d.name in EXPECTED_CLASSES]
                if nested:
                    # Move contents up one level
                    print(f"   Moving contents from {subdir} to {DATA_RAW}")
                    for item in subdir.iterdir():
                        dest = DATA_RAW / item.name
                        if not dest.exists():
                            shutil.move(str(item), str(dest))
                    subdir.rmdir()
                    break

    # Re-check
    found_classes = []
    for cls in EXPECTED_CLASSES:
        cls_dir = DATA_RAW / cls
        if cls_dir.exists() and cls_dir.is_dir():
            count = len(list(cls_dir.glob("*.*")))
            found_classes.append((cls, count))
            print(f"   {cls:5s}: {count:5d} images")

    if not found_classes:
        print("❌ No class folders found. Expected folders like:")
        for cls in sorted(EXPECTED_CLASSES):
            print(f"   data/raw/{cls}/")
        print("\nPlease manually arrange the dataset in this structure.")
        return False

    total = sum(c for _, c in found_classes)
    print(f"\n✅ Found {len(found_classes)} classes, {total} total images.")

    missing = EXPECTED_CLASSES - {cls for cls, _ in found_classes}
    if missing:
        print(f"⚠️  Missing classes: {missing}")

    return True


def main():
    print("=" * 60)
    print("BloodPrint AI — Kaggle Dataset Setup")
    print("=" * 60)
    print()
    print(f"Dataset: {DATASET_SLUG}")
    print(f"Target:  {DATA_RAW}")
    print()

    if not check_kaggle_credentials():
        sys.exit(1)

    # Check if dataset already exists
    existing_classes = [
        d for d in DATA_RAW.iterdir()
        if d.is_dir() and d.name in EXPECTED_CLASSES
    ] if DATA_RAW.exists() else []

    if existing_classes:
        print(f"\n⚠️  Dataset may already exist ({len(existing_classes)} class folders found).")
        answer = input("Re-download? [y/N]: ").strip().lower()
        if answer != "y":
            print("Skipping download.")
            verify_structure()
            return

    if not download_dataset():
        sys.exit(1)

    if not verify_structure():
        sys.exit(1)

    print("\n" + "=" * 60)
    print("✅ Dataset is ready! Next steps:")
    print()
    print("  1. Start the backend:")
    print("     cd backend && .\\venv\\Scripts\\activate")
    print("     uvicorn app.main:app --reload")
    print()
    print("  2. Start the frontend:")
    print("     cd frontend && npm run dev")
    print()
    print("  3. Open http://localhost:5173 and click 'Train Model'")
    print("=" * 60)


if __name__ == "__main__":
    main()
