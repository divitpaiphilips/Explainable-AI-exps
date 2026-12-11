"""
Interactive 3D visualization of XAI heatmaps overlaid on the CT volume.

Loads:
    - the resampled CT volume (32, 256, 256), recomputed on the fly
    - the GT segmentation mask for one finding (resampled to 32, 256, 256)
    - one or more saved heatmaps from xai_results/<split>/heatmaps/

and stacks them as napari layers so you can scrub axially and toggle layers.

Examples
--------
List what's available:
    conda run -n 3dxai python visualize.py --list

Show all 5 method heatmaps for a single finding:
    conda run -n 3dxai python visualize.py \
        --split val --volume train_0003_a_1.nii.gz --finding 1

Show only IG and Grad-CAM:
    conda run -n 3dxai python visualize.py \
        --split val --volume train_0003_a_1.nii.gz --finding 1 \
        --methods ig gradcam_vit
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import List

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("threedvlm", str(_THIS_DIR / "m3dlamed.py"))
threedvlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(threedvlm)

preprocess_ct_volume_for_m3d = threedvlm.preprocess_ct_volume_for_m3d
load_ct_volume = threedvlm.load_ct_volume
DATASET_DIR = threedvlm.DATASET_DIR
DATASET_JSON = threedvlm.DATASET_JSON
TARGET_DEPTH = threedvlm.TARGET_DEPTH
TARGET_HW = threedvlm.TARGET_HW

OUTPUT_ROOT = _THIS_DIR / "xai_results"
SEG_DIR = DATASET_DIR / "segmentations"
ALL_METHODS = ["attn_raw", "attn_rollout", "ig", "gradcam_vit", "ablation", "chefer_vit"]


def load_resampled_ct(volume_name: str, ct_volumes_dir: str | None) -> np.ndarray:
    """Returns (32, 256, 256) float in [0, 1], same space as heatmaps."""
    vol_hu = load_ct_volume(volume_name, ct_volumes_dir)
    vol_in = preprocess_ct_volume_for_m3d(vol_hu)         # (1, 32, 256, 256)
    return vol_in[0]


def load_resampled_mask(volume_name: str, finding_idx: int) -> np.ndarray | None:
    seg_path = SEG_DIR / volume_name
    if not seg_path.exists():
        return None
    seg = nib.load(str(seg_path)).get_fdata()             # (F, H, W, D)
    if finding_idx >= seg.shape[0]:
        return None
    m = np.transpose(seg[finding_idx], (2, 0, 1)).astype(np.float32)  # (D, H, W)
    t = torch.from_numpy(m)[None, None]
    t = F.interpolate(t, size=(TARGET_DEPTH, TARGET_HW, TARGET_HW),
                      mode="nearest").squeeze().numpy()
    return (t > 0.5).astype(np.uint8)


def load_heatmap(split: str, volume_name: str, finding_idx: int, method: str) -> np.ndarray | None:
    p = OUTPUT_ROOT / split / "heatmaps" / \
        f"{volume_name.replace('.nii.gz', '')}__f{finding_idx}__{method}.nii.gz"
    if not p.exists():
        return None
    arr = nib.load(str(p)).get_fdata()                    # saved as (H, W, D)
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)  # back to (D, H, W)


def list_available(split: str):
    hdir = OUTPUT_ROOT / split / "heatmaps"
    if not hdir.exists():
        print(f"No heatmaps directory at {hdir}")
        return
    seen = {}
    for p in sorted(hdir.iterdir()):
        # name: <volume>__f<idx>__<method>.nii.gz
        stem = p.name.replace(".nii.gz", "")
        try:
            vol_stem, fpart, method = stem.split("__")
            fidx = int(fpart[1:])
        except ValueError:
            continue
        seen.setdefault((vol_stem, fidx), set()).add(method)

    print(f"\nFindings with heatmaps in {split}:")
    print(f"{'volume':<35s} {'finding':>7s}  methods")
    for (vol_stem, fidx), methods in sorted(seen.items()):
        print(f"  {vol_stem + '.nii.gz':<35s} {fidx:>7d}  {sorted(methods)}")


def get_finding_text(volume_name: str, finding_idx: int) -> str:
    try:
        with open(DATASET_JSON) as f:
            d = json.load(f)
        for split_name in ("val", "train", "test"):
            for s in d.get(split_name, []):
                if s.get("name") == volume_name:
                    return s["findings"].get(str(finding_idx), "")
    except Exception:
        pass
    return ""


def render_screenshot(args, ct, mask, heatmaps, text):
    """Offscreen matplotlib rendering: a grid of axial slices for the CT plus
    one row per method overlay. No GUI / X server needed.

    Output: xai_results/<split>/figures/<volume_stem>__f<idx>.png
    """
    # Use a non-interactive backend that does not need a display.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    out_dir = OUTPUT_ROOT / args.split / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    D = ct.shape[0]
    n_slices = max(1, min(args.n_slices, D))

    # Pick slices: prefer ones that contain GT mask voxels; otherwise evenly
    # spaced through the volume.
    if mask is not None and mask.sum() > 0:
        per_slice = mask.reshape(D, -1).sum(axis=1)
        nz = np.where(per_slice > 0)[0]
        if len(nz) >= n_slices:
            # Evenly sample within the mask-bearing range
            slice_idx = np.linspace(nz[0], nz[-1], n_slices).round().astype(int)
        else:
            slice_idx = np.linspace(0, D - 1, n_slices).round().astype(int)
    else:
        slice_idx = np.linspace(0, D - 1, n_slices).round().astype(int)

    n_rows = 1 + len(heatmaps)         # CT row + one per method
    n_cols = n_slices
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.0 * n_cols, 2.1 * n_rows),
        squeeze=False,
        gridspec_kw={"wspace": 0.03, "hspace": 0.08},
    )

    title = f"{args.volume}  finding {args.finding}"
    if text:
        title += f"\n{text[:140]}"
    fig.suptitle(title, fontsize=11, y=0.995)

    # GT mask outline as a one-color overlay
    mask_cmap = ListedColormap([(0, 0, 0, 0), (0.0, 1.0, 0.3, 0.55)])

    # Top row: pure CT with GT outline
    for c, z in enumerate(slice_idx):
        ax = axes[0, c]
        ax.imshow(ct[z], cmap="gray", vmin=0, vmax=1)
        if mask is not None:
            ax.imshow(mask[z], cmap=mask_cmap, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"z={z}", fontsize=8)
        if c == 0:
            ax.set_ylabel("CT + GT", fontsize=10)

    # One row per method, hot-colormap overlay where heatmap exceeds the
    # configured percentile (suppresses uniform background).
    for r, (method, h) in enumerate(heatmaps, start=1):
        thresh = float(np.percentile(h, args.overlay_pct))
        for c, z in enumerate(slice_idx):
            ax = axes[r, c]
            ax.imshow(ct[z], cmap="gray", vmin=0, vmax=1)
            slc = h[z]
            masked = np.ma.masked_less(slc, thresh)
            ax.imshow(masked, cmap="turbo", alpha=0.55,
                      vmin=thresh, vmax=h.max())
            if mask is not None:
                # Outline only (contour of mask), so the overlay stays readable
                if mask[z].any():
                    ax.contour(mask[z], levels=[0.5], colors="lime",
                               linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(method, fontsize=10)

    out_path = out_dir / f"{args.volume.replace('.nii.gz', '')}__f{args.finding}.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def main():
    global OUTPUT_ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--volume", help="e.g. train_0003_a_1.nii.gz")
    p.add_argument("--finding", type=int, help="index of finding within volume")
    p.add_argument("--methods", nargs="+", default=ALL_METHODS,
                   help=f"subset of {ALL_METHODS}")
    p.add_argument("--ct_volumes_dir", default=None)
    p.add_argument("--results_root", default=str(OUTPUT_ROOT),
                   help="directory containing <split>/heatmaps and where figures/ "
                        "will be written (e.g. xai_results or xai_results1)")
    p.add_argument("--list", action="store_true",
                   help="list available (volume, finding) pairs and exit")
    p.add_argument("--screenshot", action="store_true",
                   help="render PNG mosaics with matplotlib (no GUI required, "
                        "writes to xai_results/<split>/figures/)")
    p.add_argument("--n_slices", type=int, default=9,
                   help="number of axial slices to show in screenshot mode")
    p.add_argument("--overlay_pct", type=float, default=70.0,
                   help="suppress heatmap below this percentile in screenshots")
    args = p.parse_args()

    OUTPUT_ROOT = Path(args.results_root).expanduser().resolve()

    if args.list or args.volume is None or args.finding is None:
        list_available(args.split)
        return

    print(f"Loading CT volume {args.volume} ...")
    ct = load_resampled_ct(args.volume, args.ct_volumes_dir)
    print(f"  CT shape {ct.shape}, range [{ct.min():.3f}, {ct.max():.3f}]")

    mask = load_resampled_mask(args.volume, args.finding)
    if mask is not None:
        print(f"  GT mask voxels (resampled): {int(mask.sum())}")
    else:
        print("  no GT mask available")

    text = get_finding_text(args.volume, args.finding)
    if text:
        print(f"  finding text: {text[:120]}")

    heatmaps: List[tuple[str, np.ndarray]] = []
    for method in args.methods:
        h = load_heatmap(args.split, args.volume, args.finding, method)
        if h is None:
            print(f"  [{method}] missing")
            continue
        # min-max normalize for display
        if h.max() > h.min():
            h = (h - h.min()) / (h.max() - h.min())
        heatmaps.append((method, h))
        print(f"  [{method}] loaded {h.shape}")

    if args.screenshot:
        render_screenshot(args, ct, mask, heatmaps, text)
        return

    # Lazy import so the rest of the script (--list / --screenshot) works
    # without a Qt GUI / display server.
    import napari

    viewer = napari.Viewer(title=f"{args.volume} f{args.finding}")
    viewer.add_image(ct, name="CT", colormap="gray", contrast_limits=(0, 1))

    if mask is not None:
        viewer.add_labels(mask.astype(np.uint8), name="GT mask", opacity=0.4)

    cmaps = ["turbo", "viridis", "magma", "plasma", "inferno"]
    for i, (method, h) in enumerate(heatmaps):
        viewer.add_image(
            h, name=method, colormap=cmaps[i % len(cmaps)],
            blending="additive", opacity=0.55,
            contrast_limits=(float(np.percentile(h, 50)),
                             float(np.percentile(h, 99.5))),
        )

    if text:
        viewer.text_overlay.text = f"f{args.finding}: {text[:140]}"
        viewer.text_overlay.visible = True

    napari.run()


if __name__ == "__main__":
    main()
