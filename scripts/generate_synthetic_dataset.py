"""
generate_synthetic_dataset.py — Fast synthetic fingerprint-like demo dataset.

Uses fully vectorised NumPy operations — generates 960 images in ~60 seconds.

Usage:
    python scripts/generate_synthetic_dataset.py
    python scripts/generate_synthetic_dataset.py --n-per-class 100
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]


def make_fingerprint(seed: int, size: int = 128) -> np.ndarray:
    """
    Fully vectorised: generates a ridge-pattern image as uint8 numpy array.
    Takes ~50ms per image on CPU.
    """
    rng = np.random.default_rng(seed)

    Y, X = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), dtype=np.float32)

    cx = size / 2 + rng.uniform(-8, 8)
    cy = size / 2 + rng.uniform(-8, 8)
    angle = rng.uniform(-0.5, 0.5)
    ax = rng.uniform(0.85, 1.15)  # x-axis scale
    ay = rng.uniform(0.85, 1.15)  # y-axis scale

    # Rotated + scaled distance from centre
    dx = (X - cx) * np.cos(angle) + (Y - cy) * np.sin(angle)
    dy = -(X - cx) * np.sin(angle) + (Y - cy) * np.cos(angle)
    dist = np.sqrt((dx / ax) ** 2 + (dy / ay) ** 2)

    # Draw ridges as peaks in a sine wave applied to distance
    n_ridges = rng.integers(10, 20)
    ridge_spacing = size / (2 * n_ridges)
    ridge_pattern = np.sin(dist * np.pi / ridge_spacing) * 0.5 + 0.5

    # Blend with distance falloff (stronger in centre)
    falloff = np.exp(-dist / (size * 0.6))
    img = ridge_pattern * falloff

    # Add random noise
    img += rng.uniform(0, 0.08, (size, size)).astype(np.float32)

    # Slight vignette
    vignette = 1 - np.sqrt(((X - size/2) / (size/2))**2 + ((Y - size/2) / (size/2))**2) * 0.3
    img *= np.clip(vignette, 0, 1)

    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-class", type=int, default=120)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else DATA_RAW
    total = len(BLOOD_GROUPS) * args.n_per_class

    print("=" * 60)
    print("BloodPrint AI  Synthetic Dataset Generator")
    print("=" * 60)
    print(f"Classes:       {len(BLOOD_GROUPS)}")
    print(f"Images/class:  {args.n_per_class}")
    print(f"Total images:  {total}")
    print(f"Output:        {out_dir}")
    print()
    print("NOTE: SYNTHETIC DATA - For software testing only.")
    print("  Models trained on this have NO diagnostic validity.")
    print()

    for cls_idx, blood_group in enumerate(BLOOD_GROUPS):
        cls_dir = out_dir / blood_group
        cls_dir.mkdir(parents=True, exist_ok=True)

        safe_name = blood_group.replace("+", "pos").replace("-", "neg")
        print(f"  [{cls_idx+1}/8] Generating {args.n_per_class} images for '{blood_group}'...",
              end=" ", flush=True)

        for i in range(args.n_per_class):
            seed = 42 + cls_idx * 10000 + i
            arr = make_fingerprint(seed=seed, size=args.size)
            img = Image.fromarray(arr, mode="L")
            img.save(cls_dir / f"syn_{safe_name}_{i:04d}.jpg", "JPEG", quality=85)

        print(f"Done  ({args.n_per_class} images)")

    print()
    print(f"Dataset ready: {out_dir}")
    print()
    print("Next steps:")
    print("  Train all models:  python scripts/train_all.py")
    print("  Or use the UI at:  http://localhost:5173")


if __name__ == "__main__":
    main()
