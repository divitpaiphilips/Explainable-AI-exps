#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Population-level PURE CAM ADDITION using RAW CAM ARRAYS.

This script:
  ✓ Uses manifest.json to include only model-detected samples
  ✓ Loads *_rawcam.npy files (REAL HEATMAPS)
  ✓ Sums all cardiomegaly CAMs -> one population CAM
  ✓ Sums all pleural-effusion CAMs -> one population CAM
  ✓ Outputs:
        <finding>_population_sum.npy      (exact raw sum)
        <finding>_population_norm.png     (clean visualization)
"""

from pathlib import Path
import numpy as np
import json
from PIL import Image

# ------------------------------------------------------------
# Paths (your exact structure)
# ------------------------------------------------------------
ROOT = Path("local/CXRLLaVAtest/xainewtest/vit/gradcam/populationtest")
MANIFEST = ROOT / "manifest.json"
CARDIO_DIR = ROOT / "cardiomegaly"
EFF_DIR = ROOT / "pleural_effusion"
OUT_DIR = ROOT / "finalcombine"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Helper: load raw CAM .npy
# ------------------------------------------------------------
def load_cam(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


# ------------------------------------------------------------
# Helper: normalize CAM for visualization
# ------------------------------------------------------------
def normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return (cam * 255).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------
# Combine RAW CAMs
# ------------------------------------------------------------
def sum_rawcams(folder: Path, image_ids: set, stem: str):
    # Expected filenames: <id>_rawcam.npy
    files = [folder / f"{iid}_rawcam.npy" for iid in image_ids]
    files = [f for f in files if f.is_file()]

    if not files:
        print(f"[WARN] No raw CAMs for {stem}")
        return

    print(f"\n[{stem}] Summing {len(files)} RAW CAM heatmaps.")

    # Load first CAM to determine shape
    first_cam = load_cam(files[0])
    H, W = first_cam.shape

    total = np.zeros((H, W), dtype=np.float32)

    for i, fp in enumerate(files, start=1):
        cam = load_cam(fp)
        if cam.shape != (H, W):
            print(f"  [SKIP] shape mismatch for {fp.name}")
            continue
        total += cam

        if i % 50 == 0:
            print(f"  Processed {i}/{len(files)}")

    # Save exact raw sum
    npy_out = OUT_DIR / f"{stem}_population_sum.npy"
    np.save(npy_out, total)
    print(f"[{stem}] RAW SUM saved -> {npy_out}")

    # Save normalized visualization PNG
    vis = normalize_cam(total)
    png_out = OUT_DIR / f"{stem}_population_norm.png"
    Image.fromarray(vis).save(png_out)
    print(f"[{stem}] Normalized PNG saved -> {png_out}")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    print("=== RAW CAM POPULATION SUMMER ===")

    # Load manifest
    data = json.loads(MANIFEST.read_text())
    samples = data["samples"]

    cardio_ids = {s["image_id"] for s in samples if s.get("model_detected_cardiomegaly")}
    eff_ids    = {s["image_id"] for s in samples if s.get("model_detected_effusion")}

    print(f"Cardiomegaly detected: {len(cardio_ids)}")
    print(f"Effusion detected:     {len(eff_ids)}")

    sum_rawcams(CARDIO_DIR, cardio_ids, "cardiomegaly")
    sum_rawcams(EFF_DIR,    eff_ids,    "pleural_effusion")

    print("\nDONE.")


if __name__ == "__main__":
    main()