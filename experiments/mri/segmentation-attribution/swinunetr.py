"""
Swin UNETR inference pipeline for BraTS 2021 brain-tumor segmentation.

Model:   MONAI Swin UNETR (3D Vision Transformer encoder + CNN decoder)
Weights: official BraTS21 pretrained checkpoints (Project-MONAI), fold 1 by
         default (mean Dice 0.9059 over TC/WT/ET). Auto-downloaded from a stable
         GitHub release URL on first run.
Data:    local/brainmridataset/brats2021/BraTS2021_XXXXX/
         each case has _flair, _t1ce, _t1, _t2 and _seg .nii.gz files.

Channel order expected by the pretrained model: [flair, t1ce, t1, t2].
Output channels (sigmoid, threshold 0.5): [TC, WT, ET].

This script ONLY runs inference (predict + optionally score + save). XAI is done
separately later.

Example
-------
    conda activate 3dxai
    python swinunetr.py --num_cases 5 --save_prob
"""

import argparse
import os
import json
import zipfile
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F

import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from monai import transforms
from monai.data import Dataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.networks.nets import SwinUNETR


# Stable GitHub-release URLs for the official BraTS21 Swin UNETR checkpoints.
# fold1 has the best reported mean Dice (0.9059).
PRETRAINED_URLS = {
    0: "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold0_f48_ep300_4gpu_dice0_8854.zip",
    1: "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold1_f48_ep300_4gpu_dice0_9059.zip",
    2: "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold2_f48_ep300_4gpu_dice0_8981.zip",
    3: "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold3_f48_ep300_4gpu_dice0_8924.zip",
    4: "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/fold4_f48_ep300_4gpu_dice0_9035.zip",
}

MODALITIES = ["flair", "t1ce", "t1", "t2"]
# Output channel meaning (from ConvertToMultiChannelBasedOnBratsClasses)
CLASS_NAMES = ["TC", "WT", "ET"]  # tumor core, whole tumor, enhancing tumor

# BraTS label value -> (hex color, name) for visualization. 0 = background.
LABEL_COLORS = {
    1: ("#1f77ff", "necrotic / non-enhancing core"),
    2: ("#2ca02c", "edema"),
    4: ("#e8000b", "enhancing tumor"),
}

# Swin encoder stages: name -> spatial downsample factor relative to input.
# Each stage uses windowed attention with window side 7 (343 = 7^3 tokens per
# window); the token grid is padded up to a multiple of 7, so the number of
# windows per dim is ceil(grid/7). Grid and window count are derived at runtime
# from the crop size and the captured attention tensor (robust to any crop).
SWIN_DOWNSAMPLE = {"layers1": 2, "layers2": 4, "layers3": 8, "layers4": 16}
WINDOW_SIDE = 7


def parse_args():
    p = argparse.ArgumentParser(description="Swin UNETR BraTS2021 inference")
    p.add_argument("--data_dir", default="local/brainmridataset/brats2021",
                   help="Folder containing BraTS2021_XXXXX/ case subfolders.")
    p.add_argument("--output_dir", default="local/3dxai-mr/output",
                   help="Root output dir. Each case gets output_dir/<case_id>/.")
    p.add_argument("--checkpoint", default=None,
                   help="Path to a Swin UNETR checkpoint (.pt). If omitted, the "
                        "official fold weights are auto-downloaded.")
    p.add_argument("--fold", type=int, default=1, choices=[0, 1, 2, 3, 4],
                   help="Which pretrained fold to use when auto-downloading.")
    p.add_argument("--folds_json",
                   default="local/3dxai-mr/brats21_folds.json",
                   help="Official brats21_folds.json (used to pick held-out cases).")
    p.add_argument("--num_cases", type=int, default=5,
                   help="Number of cases to run inference on.")
    p.add_argument("--case_ids", nargs="*", default=None,
                   help="Explicit case ids, e.g. BraTS2021_XXXXX. Overrides num_cases.")
    p.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128],
                   help="Sliding-window ROI size.")
    p.add_argument("--sw_batch_size", type=int, default=2)
    p.add_argument("--overlap", type=float, default=0.6,
                   help="Sliding-window overlap.")
    p.add_argument("--feature_size", type=int, default=48)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--save_prob", action="store_true",
                   help="Also save the 3-channel sigmoid probability maps (.npz).")
    p.add_argument("--no_label", action="store_true",
                   help="Run even if no ground-truth seg is present (skip scoring).")
    p.add_argument("--no_viz", action="store_true",
                   help="Skip generating the overlay visualization PNG.")
    p.add_argument("--viz_modality", default="flair",
                   choices=["flair", "t1ce", "t1", "t2"],
                   help="Background MRI for the overlay figure.")
    p.add_argument("--viz_slices", type=int, default=4,
                   help="Number of most-tumor axial slices to plot.")
    # ---- XAI options ----
    p.add_argument("--xai", action="store_true",
                   help="Run explainability (Grad-CAM, IntegratedGradients, "
                        "Occlusion, Attention) and save per-finding heatmaps.")
    p.add_argument("--xai_methods", nargs="*",
                   default=["gradcam", "ig", "occlusion", "attention"],
                   choices=["gradcam", "ig", "occlusion", "attention"],
                   help="Which XAI methods to run.")
    p.add_argument("--xai_findings", nargs="*", default=["TC", "WT", "ET"],
                   choices=["TC", "WT", "ET"],
                   help="Which tumor sub-regions to explain.")
    p.add_argument("--xai_modality", default="t1ce",
                   choices=["flair", "t1ce", "t1", "t2"],
                   help="Background MRI for the XAI heatmap overlays.")
    p.add_argument("--xai_slices", type=int, default=4,
                   help="Number of axial slices per heatmap figure.")
    p.add_argument("--xai_crop", type=int, default=96,
                   help="Cubic ROI size (model-valid, /32) cropped around tumor.")
    p.add_argument("--ig_steps", type=int, default=32,
                   help="Integrated-gradients interpolation steps.")
    p.add_argument("--cam_layer", default="decoder2",
                   help="Decoder block to hook for Seg-Grad-CAM.")
    p.add_argument("--occ_size", type=int, default=16,
                   help="Occluder cube side for occlusion sensitivity.")
    p.add_argument("--occ_stride", type=int, default=12,
                   help="Stride of the occluder sweep.")
    return p.parse_args()


def ensure_checkpoint(args):
    """Return a path to a usable checkpoint, downloading the fold weights if needed."""
    if args.checkpoint and os.path.isfile(args.checkpoint):
        return args.checkpoint

    weights_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    os.makedirs(weights_dir, exist_ok=True)
    url = PRETRAINED_URLS[args.fold]
    zip_path = os.path.join(weights_dir, os.path.basename(url))
    extract_dir = os.path.join(weights_dir, f"fold{args.fold}")

    # Already extracted?
    existing = glob(os.path.join(extract_dir, "**", "*.pt"), recursive=True)
    if existing:
        return existing[0]

    if not os.path.isfile(zip_path):
        print(f"[download] {url}")
        import urllib.request
        urllib.request.urlretrieve(url, zip_path)

    print(f"[extract] {zip_path} -> {extract_dir}")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    found = glob(os.path.join(extract_dir, "**", "*.pt"), recursive=True)
    if not found:
        raise FileNotFoundError(f"No .pt checkpoint found inside {zip_path}")
    return found[0]


def load_model(checkpoint_path, args, device):
    model = SwinUNETR(
        img_size=tuple(args.roi),
        in_channels=4,
        out_channels=3,
        feature_size=args.feature_size,
        use_checkpoint=True,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    # Strip a possible DataParallel "module." prefix.
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] {len(missing)} missing keys (first few): {missing[:5]}")
    if unexpected:
        print(f"[warn] {len(unexpected)} unexpected keys (first few): {unexpected[:5]}")
    model.eval()
    print(f"[model] loaded Swin UNETR from {checkpoint_path}")
    return model


def select_case_ids(args):
    """Pick case ids to run on, preferring the held-out validation fold."""
    all_cases = sorted(
        os.path.basename(d) for d in glob(os.path.join(args.data_dir, "BraTS2021_*"))
        if os.path.isdir(d)
    )
    if not all_cases:
        raise FileNotFoundError(f"No BraTS2021_* folders found in {args.data_dir}")

    if args.case_ids:
        return [c for c in args.case_ids if c in set(all_cases)]

    # Prefer cases the chosen fold did NOT train on (i.e. fold == args.fold).
    val_ids = None
    if os.path.isfile(args.folds_json):
        import json
        data = json.load(open(args.folds_json))
        entries = data["training"] if isinstance(data, dict) else data
        val_ids = []
        for e in entries:
            if e.get("fold") == args.fold:
                cid = os.path.basename(e["label"]).replace("_seg.nii.gz", "")
                val_ids.append(cid)
        val_ids = [c for c in val_ids if c in set(all_cases)]

    pool = val_ids if val_ids else all_cases
    return pool[: args.num_cases]


def build_datalist(case_ids, data_dir):
    datalist = []
    for cid in case_ids:
        case_dir = os.path.join(data_dir, cid)
        images = [os.path.join(case_dir, f"{cid}_{m}.nii.gz") for m in MODALITIES]
        label = os.path.join(case_dir, f"{cid}_seg.nii.gz")
        item = {"image": images, "id": cid}
        if os.path.isfile(label):
            item["label"] = label
        datalist.append(item)
    return datalist


def make_transform(has_label):
    keys = ["image", "label"] if has_label else ["image"]
    tfms = [transforms.LoadImaged(keys=keys)]
    if has_label:
        tfms.append(transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"))
    tfms.append(
        transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True)
    )
    return transforms.Compose(tfms)


def prob_to_brats_label(seg_bool):
    """Convert a (3, H, W, D) boolean [TC, WT, ET] mask to a BraTS label map (0,1,2,4)."""
    tc, wt, et = seg_bool[0], seg_bool[1], seg_bool[2]
    out = np.zeros(tc.shape, dtype=np.uint8)
    out[wt] = 2   # whole-tumor region -> edema label as base
    out[tc] = 1   # tumor core -> necrotic/non-enhancing
    out[et] = 4   # enhancing tumor
    return out


def _overlay_rgba(label_slice):
    """Map a 2D BraTS label slice (0/1/2/4) to an RGBA overlay image."""
    h, w = label_slice.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for val, (hexcolor, _) in LABEL_COLORS.items():
        mask = label_slice == val
        r = int(hexcolor[1:3], 16) / 255
        g = int(hexcolor[3:5], 16) / 255
        b = int(hexcolor[5:7], 16) / 255
        rgba[mask] = [r, g, b, 0.55]
    return rgba


def _best_slices(label_vol, n):
    """Indices of the axial slices (last axis) containing the most tumor."""
    tumor_per_slice = (label_vol > 0).reshape(-1, label_vol.shape[2]).sum(axis=0)
    if tumor_per_slice.max() == 0:
        mid = label_vol.shape[2] // 2
        return sorted(range(mid - n // 2, mid - n // 2 + n))
    idx = np.argsort(tumor_per_slice)[::-1][:n]
    return sorted(idx.tolist())


def _window(img2d):
    """Window an MRI slice to [0,1] for display."""
    lo, hi = np.percentile(img2d, [1, 99])
    if hi <= lo:
        hi = img2d.max() if img2d.max() > lo else lo + 1
    return np.clip((img2d - lo) / (hi - lo), 0, 1)


def save_overlay_figure(case, anat, pred, gt, out_path, modality, n_slices):
    """Render anatomy / prediction / ground-truth overlays to a PNG."""
    ref_vol = pred if pred.max() > 0 else (gt if gt is not None else pred)
    slices = _best_slices(ref_vol, n_slices)

    has_gt = gt is not None
    n_cols = len(slices)
    n_rows = 3 if has_gt else 2
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows), squeeze=False
    )
    row_titles = [f"MRI ({modality})", "Prediction"] + (["Ground truth"] if has_gt else [])

    for c, z in enumerate(slices):
        bg = np.rot90(_window(anat[:, :, z]))
        axes[0][c].imshow(bg, cmap="gray")
        axes[0][c].set_title(f"slice {z}", fontsize=10)
        axes[1][c].imshow(bg, cmap="gray")
        axes[1][c].imshow(np.rot90(_overlay_rgba(pred[:, :, z])))
        if has_gt:
            axes[2][c].imshow(bg, cmap="gray")
            axes[2][c].imshow(np.rot90(_overlay_rgba(gt[:, :, z])))

    for r in range(n_rows):
        axes[r][0].set_ylabel(row_titles[r], fontsize=12, rotation=90, labelpad=10)
        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])

    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=12,
                   markerfacecolor=hx, markeredgecolor="none", label=name)
        for _, (hx, name) in LABEL_COLORS.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(case, fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Explainability (XAI)
# ---------------------------------------------------------------------------
# All methods explain ONE finding (TC/WT/ET) at a time. The scalar target is
#     S_c = sum over the predicted region M_c of logit_c ,
# i.e. "all the evidence the model used to call this sub-region present".
# To get a clean autograd graph and a model-valid spatial size, XAI runs on a
# cubic ROI (default 128^3, divisible by 32) cropped around the tumor.
# ===========================================================================

CHANNEL_OF = {"TC": 0, "WT": 1, "ET": 2}


def gt_region_masks(seg):
    """Raw BraTS seg (0/1/2/4) -> dict of the 3 overlapping region bool masks."""
    return {
        "TC": (seg == 1) | (seg == 4),
        "WT": (seg == 1) | (seg == 2) | (seg == 4),
        "ET": (seg == 4),
    }


def xai_localization_metrics(heat, gt_mask, brain_mask):
    """Faithfulness/localization scores for one heatmap vs a GT region.

    All voxel statistics are restricted to brain voxels so the dark background
    can't trivially inflate the scores.

    Returns: auc (ROC), auprc, pointing_hit (1/0 — does the peak land in GT),
    mass_inside_gt (fraction of total relevance falling inside GT).
    """
    out = {"auc": float("nan"), "auprc": float("nan"),
           "pointing_hit": float("nan"), "mass_inside_gt": float("nan")}
    if gt_mask.sum() == 0 or brain_mask.sum() == 0:
        return out

    y = gt_mask[brain_mask].astype(np.uint8).ravel()
    s = heat[brain_mask].astype(np.float32).ravel()
    if 0 < y.sum() < y.size:
        out["auc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))

    # Pointing game: does the single most-relevant brain voxel fall in GT?
    brain_idx = np.argwhere(brain_mask)
    peak = brain_idx[int(np.argmax(heat[brain_mask]))]
    out["pointing_hit"] = float(bool(gt_mask[tuple(peak)]))

    total = float(heat[brain_mask].sum())
    if total > 0:
        out["mass_inside_gt"] = float(heat[gt_mask & brain_mask].sum() / total)
    return out


def _norm01(t):
    t = t - t.min()
    m = t.max()
    return t / m if m > 0 else t


def set_checkpointing(model, flag):
    """Toggle gradient checkpointing on every Swin stage (off = clean graph)."""
    for m in model.modules():
        if hasattr(m, "use_checkpoint"):
            m.use_checkpoint = flag


def tumor_crop_bounds(union_mask, size, vol_shape):
    """Centered cubic crop (side=size) around the tumor, clamped to volume."""
    if union_mask.sum() == 0:
        starts = [(vol_shape[i] - size) // 2 for i in range(3)]
    else:
        idx = np.argwhere(union_mask)
        center = idx.mean(0).astype(int)
        starts = []
        for i in range(3):
            s = int(center[i]) - size // 2
            s = max(0, min(s, vol_shape[i] - size))
            starts.append(s)
    return tuple(starts)


def predict_crop(model, x):
    """Forward on a crop -> (logits, per-channel binary masks as np bool)."""
    with torch.no_grad():
        logits = model(x)
    prob = torch.sigmoid(logits)
    masks = (prob > 0.5)[0].cpu().numpy()  # (3, d, d, d)
    return logits, masks


def _target_scalar(logits, c, mask_t):
    """S_c = sum of channel-c logits inside the predicted region mask."""
    return (logits[0, c] * mask_t).sum()


def seg_grad_cam(model, x, c, mask_t, layer_module):
    """Grad-CAM at a decoder layer for finding-channel c."""
    store = {}
    fh = layer_module.register_forward_hook(
        lambda m, i, o: store.__setitem__("a", o)
    )
    bh = layer_module.register_full_backward_hook(
        lambda m, gi, go: store.__setitem__("g", go[0])
    )
    model.zero_grad(set_to_none=True)
    logits = model(x)
    S = _target_scalar(logits, c, mask_t)
    S.backward()
    fh.remove()
    bh.remove()

    A = store["a"]                       # (1, K, d, d, d)
    G = store["g"]                       # (1, K, d, d, d)
    weights = G.mean(dim=(2, 3, 4), keepdim=True)
    cam = torch.relu((weights * A).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
    return _norm01(cam[0, 0].detach()).cpu().numpy()


def integrated_gradients(model, x, c, mask_t, steps):
    """Integrated gradients to the 4-channel input for finding-channel c."""
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for i in range(1, steps + 1):
        xi = (baseline + (i / steps) * (x - baseline)).clone().requires_grad_(True)
        logits = model(xi)
        S = _target_scalar(logits, c, mask_t)
        g = torch.autograd.grad(S, xi)[0]
        total += g
    attr = ((x - baseline) * (total / steps))[0]   # (4, d, d, d)
    pos = attr.clamp(min=0)
    spatial = _norm01(pos.sum(0).detach()).cpu().numpy()
    per_mod = [_norm01(pos[k].detach()).cpu().numpy() for k in range(4)]
    return spatial, per_mod


def occlusion_sensitivity(model, x, c, mask_np, occ, stride):
    """Slide a zero-occluder over the tumor bbox; record drop in region prob."""
    device = x.device
    M = torch.from_numpy(mask_np).to(device).bool()
    if M.sum() == 0:
        return np.zeros(x.shape[2:], dtype=np.float32)
    with torch.no_grad():
        base = torch.sigmoid(model(x)[0, c])
        base_score = base[M].mean()

    idx = np.argwhere(mask_np)
    mins = idx.min(0)
    maxs = idx.max(0)
    D, H, W = x.shape[2:]
    heat = torch.zeros(x.shape[2:], device=device)
    cnt = torch.zeros(x.shape[2:], device=device)

    rngs = []
    for a in range(3):
        lo = max(0, int(mins[a]) - occ)
        hi = min([D, H, W][a], int(maxs[a]) + occ)
        rngs.append(range(lo, hi, stride))

    for z in rngs[0]:
        for y in rngs[1]:
            for xx in rngs[2]:
                zs, ys, xs = slice(z, z + occ), slice(y, y + occ), slice(xx, xx + occ)
                x2 = x.clone()
                x2[:, :, zs, ys, xs] = 0
                with torch.no_grad():
                    p = torch.sigmoid(model(x2)[0, c])
                drop = (base_score - p[M].mean()).clamp(min=0)
                heat[zs, ys, xs] += drop
                cnt[zs, ys, xs] += 1
    heat = heat / cnt.clamp(min=1)
    return _norm01(heat).cpu().numpy()


def _reassemble_windows(tok, grid, nwin, ws=WINDOW_SIDE):
    """(nwin^3, ws^3) per-token scores -> (grid, grid, grid) volume."""
    t = tok.reshape(nwin, nwin, nwin, ws, ws, ws)
    full = t.permute(0, 3, 1, 4, 2, 5).reshape(nwin * ws, nwin * ws, nwin * ws)
    return full[:grid, :grid, :grid]


def attention_relevance(model, x, c, mask_t):
    """Gradient-weighted (Chefer-style) Swin attention, aggregated over stages."""
    mods = dict(model.swinViT.named_modules())
    captured = {}
    handles = []
    stages = list(SWIN_DOWNSAMPLE)
    for stage in stages:
        sm = mods[f"{stage}.0.blocks.0.attn.softmax"]
        handles.append(
            sm.register_forward_hook(
                lambda m, i, o, s=stage: captured.__setitem__(s, o)
            )
        )
    model.zero_grad(set_to_none=True)
    logits = model(x)
    S = _target_scalar(logits, c, mask_t)
    attn_tensors = [captured[s] for s in stages]
    grads = torch.autograd.grad(S, attn_tensors, retain_graph=False)
    for h in handles:
        h.remove()

    in_side = x.shape[2]
    maps = []
    for stage, A, Gr in zip(stages, attn_tensors, grads):
        # A, Gr: (nWin, heads, N, N) ; N = ws^3 tokens per window.
        grid = in_side // SWIN_DOWNSAMPLE[stage]            # real token grid side
        nwin = round(A.shape[0] ** (1 / 3))                 # windows per dim
        ws = round(A.shape[-1] ** (1 / 3))                  # window side (=7)
        rel = (A * Gr).clamp(min=0).mean(dim=1)             # (nWin, N, N)
        tok = rel.mean(dim=1)                               # (nWin, N) key-token score
        vol = _reassemble_windows(tok.detach(), grid, nwin, ws)
        vol = F.interpolate(vol[None, None], size=x.shape[2:],
                            mode="trilinear", align_corners=False)[0, 0]
        maps.append(_norm01(vol))
    heat = _norm01(torch.stack(maps).mean(0))
    return heat.cpu().numpy()


METHOD_CMAP = {
    "gradcam": "jet",
    "ig": "jet",
    "occlusion": "hot",
    "attention": "viridis",
}
METHOD_LABEL = {
    "gradcam": "Grad-CAM",
    "ig": "Integrated Grad.",
    "occlusion": "Occlusion",
    "attention": "Attention",
}


def save_finding_figure(cid, finding, anat, gt_region, pred_region, method_heats,
                        out_path, n_slices):
    """One figure per finding: row 0 = GT, rows below = each XAI method.

    Columns are the most-tumor axial slices. Heatmaps are drawn on the full
    slice; the GT region contour is overlaid on every XAI row for reference.
    """
    ref = gt_region if (gt_region is not None and gt_region.any()) else pred_region
    slices = _best_slices(ref, n_slices)
    methods = list(method_heats.keys())
    n_rows = 1 + len(methods)
    n_cols = len(slices)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False)

    top_is_gt = gt_region is not None
    for j, z in enumerate(slices):
        bg = np.rot90(_window(anat[:, :, z]))
        # Row 0: ground truth (or prediction if no GT available).
        axes[0][j].imshow(bg, cmap="gray")
        region0 = gt_region if top_is_gt else pred_region
        ov = np.zeros((*region0[:, :, z].shape, 4), dtype=np.float32)
        ov[region0[:, :, z]] = [0.9, 0.1, 0.1, 0.45]
        axes[0][j].imshow(np.rot90(ov))
        axes[0][j].set_title(f"z={z}", fontsize=10)
        # XAI rows.
        for r, meth in enumerate(methods, start=1):
            axes[r][j].imshow(bg, cmap="gray")
            axes[r][j].imshow(np.rot90(method_heats[meth][:, :, z]),
                              cmap=METHOD_CMAP.get(meth, "jet"),
                              alpha=0.5, vmin=0, vmax=1)
            if gt_region is not None:
                axes[r][j].contour(np.rot90(gt_region[:, :, z]).astype(float),
                                   levels=[0.5], colors="w", linewidths=0.7)

    row_titles = ["Ground truth" if top_is_gt else "Prediction"] + \
                 [METHOD_LABEL.get(m, m) for m in methods]
    for r in range(n_rows):
        axes[r][0].set_ylabel(row_titles[r], fontsize=12, rotation=90, labelpad=12)
        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])

    fig.suptitle(f"{cid}   {finding}   (GT + XAI)", fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run_xai_for_case(model, image, cid, args, device):
    """Run the requested XAI methods on a tumor crop and save per-finding maps.

    Computation happens on a tumor-centered crop (memory + clean autograd graph),
    but every heatmap is pasted back into the FULL volume so the figures show the
    whole slice, exactly like prediction_overlay.
    """
    # Tumor crop from the full-volume prediction (recomputed on the crop too).
    with torch.no_grad():
        full_logits = sliding_window_inference(
            inputs=image, roi_size=args.roi, sw_batch_size=args.sw_batch_size,
            predictor=model, overlap=args.overlap,
        )
    full_seg = (torch.sigmoid(full_logits) > 0.5)[0].cpu().numpy()  # (3, H, W, D)
    union = full_seg.any(0)
    del full_logits
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vol_shape = tuple(image.shape[2:])
    size = args.xai_crop
    if any(vol_shape[i] < size for i in range(3)):
        size = min(vol_shape)
        size -= size % 32
    sz, sy, sx = tumor_crop_bounds(union, size, vol_shape)
    crop = (slice(sz, sz + size), slice(sy, sy + size), slice(sx, sx + size))

    x = image[:, :, crop[0], crop[1], crop[2]].contiguous().to(device)

    # Full-volume anatomy background for the overlays (whole slice shown).
    anat = np.asanyarray(
        nib.load(os.path.join(args.data_dir, cid, f"{cid}_{args.xai_modality}.nii.gz")).dataobj
    ).astype(np.float32)

    # Ground truth region masks (full + cropped) and brain mask.
    gt_path = os.path.join(args.data_dir, cid, f"{cid}_seg.nii.gz")
    gt_regions_full = None
    gt_regions_crop = None
    if os.path.isfile(gt_path):
        seg_full = np.asanyarray(nib.load(gt_path).dataobj).astype(np.int16)
        gt_regions_full = gt_region_masks(seg_full)
        gt_regions_crop = {k: v[crop[0], crop[1], crop[2]]
                           for k, v in gt_regions_full.items()}
    brain_crop = anat[crop[0], crop[1], crop[2]] > 0

    def embed(crop_heat):
        """Place a crop-sized heatmap into a full-volume zero array."""
        full = np.zeros(vol_shape, dtype=np.float32)
        full[crop[0], crop[1], crop[2]] = crop_heat
        return full

    # Disable checkpointing for a clean differentiable graph during XAI.
    set_checkpointing(model, False)
    _, crop_masks = predict_crop(model, x)  # (3, d, d, d) bool

    case_dir = os.path.join(args.output_dir, cid)
    os.makedirs(case_dir, exist_ok=True)
    cam_module = dict(model.named_modules())[args.cam_layer]

    def free():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics = {}  # finding -> method -> {auc, auprc, pointing_hit, mass_inside_gt}

    def score(finding, method, crop_heat):
        if gt_regions_crop is None:
            return
        m = xai_localization_metrics(crop_heat, gt_regions_crop[finding], brain_crop)
        metrics.setdefault(finding, {})[method] = m

    for finding in args.xai_findings:
        c = CHANNEL_OF[finding]
        mask_np = crop_masks[c]
        if mask_np.sum() == 0:
            print(f"[xai]  {cid} {finding}: no predicted voxels, skipping.")
            continue
        mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(device)
        full_region = full_seg[c]  # full-volume predicted mask
        heats = {}                 # method -> full-volume heatmap (ordered)

        if "gradcam" in args.xai_methods:
            ch = seg_grad_cam(model, x, c, mask_t, cam_module)
            score(finding, "gradcam", ch)
            heats["gradcam"] = embed(ch)
            del ch
            free()

        if "ig" in args.xai_methods:
            spatial, per_mod = integrated_gradients(model, x, c, mask_t, args.ig_steps)
            score(finding, "ig", spatial)
            heats["ig"] = embed(spatial)
            del spatial, per_mod
            free()

        if "occlusion" in args.xai_methods:
            ch = occlusion_sensitivity(model, x, c, mask_np,
                                       args.occ_size, args.occ_stride)
            score(finding, "occlusion", ch)
            heats["occlusion"] = embed(ch)
            del ch
            free()

        if "attention" in args.xai_methods:
            ch = attention_relevance(model, x, c, mask_t)
            score(finding, "attention", ch)
            heats["attention"] = embed(ch)
            del ch
            free()
        del mask_t
        free()

        gt_region_full = gt_regions_full[finding] if gt_regions_full else None
        save_finding_figure(cid, finding, anat, gt_region_full, full_region,
                            heats, os.path.join(case_dir, f"{finding}.png"),
                            args.xai_slices)
        print(f"[xai]  {cid} {finding}: saved {finding}.png -> {case_dir}")

    if metrics:
        with open(os.path.join(case_dir, "xai_metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"[xai]  {cid}: localization metrics -> {case_dir}/xai_metrics.json")
        for finding, meths in metrics.items():
            for meth, m in meths.items():
                print(f"        {finding:3s} {meth:9s} "
                      f"AUC={m['auc']:.3f} AUPRC={m['auprc']:.3f} "
                      f"PG={m['pointing_hit']:.0f} mass={m['mass_inside_gt']:.3f}")

    # Restore checkpointing for any subsequent inference.
    set_checkpointing(model, True)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    checkpoint_path = ensure_checkpoint(args)
    model = load_model(checkpoint_path, args, device)

    case_ids = select_case_ids(args)
    print(f"[data] running inference on {len(case_ids)} cases: {case_ids}")

    dice_metric = DiceMetric(include_background=True, reduction="mean_batch")
    post_pred = transforms.Compose([
        transforms.Activations(sigmoid=True),
        transforms.AsDiscrete(threshold=0.5),
    ])

    per_case_scores = {}

    for cid in case_ids:
        has_label = os.path.isfile(os.path.join(args.data_dir, cid, f"{cid}_seg.nii.gz"))
        if not has_label and not args.no_label:
            print(f"[skip] {cid}: no seg label (use --no_label to force).")
            continue

        datalist = build_datalist([cid], args.data_dir)
        ds = Dataset(data=datalist, transform=make_transform(has_label))
        loader = DataLoader(ds, batch_size=1, num_workers=2)

        batch = next(iter(loader))
        image = batch["image"].to(device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = sliding_window_inference(
                    inputs=image,
                    roi_size=args.roi,
                    sw_batch_size=args.sw_batch_size,
                    predictor=model,
                    overlap=args.overlap,
                )

        prob = torch.sigmoid(logits)                      # (1, 3, H, W, D)
        seg = (prob > 0.5).float()                        # binarized [TC, WT, ET]

        case_dir = os.path.join(args.output_dir, cid)
        os.makedirs(case_dir, exist_ok=True)

        # Save predicted BraTS label map as NIfTI, aligned to the original FLAIR.
        flair_path = os.path.join(args.data_dir, cid, f"{cid}_flair.nii.gz")
        ref = nib.load(flair_path)
        seg_np = seg[0].cpu().numpy().astype(bool)        # (3, H, W, D)
        label_map = prob_to_brats_label(seg_np)
        out_seg = os.path.join(case_dir, "pred_seg.nii.gz")
        nib.save(nib.Nifti1Image(label_map, ref.affine, ref.header), out_seg)

        if args.save_prob:
            out_prob = os.path.join(case_dir, "prob.npz")
            np.savez_compressed(out_prob, prob=prob[0].cpu().numpy().astype(np.float32),
                                classes=np.array(CLASS_NAMES))

        msg = f"[done] {cid}: saved -> {case_dir}"

        if has_label:
            label = batch["label"].to(device)            # (1, 3, H, W, D)
            dice_metric.reset()
            dice_metric(y_pred=seg, y=label)
            scores = dice_metric.aggregate().cpu().numpy()  # per-class
            per_case_scores[cid] = {CLASS_NAMES[i]: float(scores[i]) for i in range(3)}
            msg += "  Dice " + ", ".join(
                f"{CLASS_NAMES[i]}={scores[i]:.3f}" for i in range(3)
            )
        print(msg)

        # The only figures produced are the per-finding GT+XAI panels below.
        if args.xai:
            run_xai_for_case(model, image, cid, args, device)

    if per_case_scores:
        arr = np.array([[s[c] for c in CLASS_NAMES] for s in per_case_scores.values()])
        mean = arr.mean(axis=0)
        print("\n==== Mean Dice over scored cases ====")
        for i, c in enumerate(CLASS_NAMES):
            print(f"  {c}: {mean[i]:.4f}")
        print(f"  mean(TC,WT,ET): {mean.mean():.4f}")


if __name__ == "__main__":
    main()
