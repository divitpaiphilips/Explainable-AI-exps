"""
3dvit3.py
=========

CT-CLIP + trainable **spatial head** for voxel-level grounding.

Why this script exists
----------------------
`3dvit2.py` runs six gradient-based XAI methods (pool / filip / smoothgrad
/ ig / eg / occlusion) on top of the **frozen** zero-shot CT-CLIP
classifier. The summary in `run3/xai/metrics_summary.csv` is the same
story for every method: voxel-AUC ~= 0.85 but Dice/IoU ~= 0.10 and
PointingGame is almost always 0. That ceiling is the model's, not the
XAI methods': CT-CLIP was trained with contrastive loss on
(whole-volume, whole-report) pairs, so its visual latent has *no*
spatial supervision. No post-hoc method can recover localisation that
the features never encoded.

This script therefore adds a **small trainable 3D ConvTranspose head**
on top of the SAME frozen CTViT features (24, 24, 24, 512). The head
is supervised at the voxel level by the ReXGroundingCT entity masks
(union over findings per volume, single "any-lesion" channel). It is
the spatial-head recommendation discussed in the report-generation
analysis: keep the CT-CLIP backbone intact (the report decoder still
needs its features), but learn an explicit upsampler whose output IS
the explanation, instead of asking gradients to fabricate one.

Pipeline
--------
1. Stage 1 (one-time):
       python ../precompute_features.py --gpu 1
   Identical cache as 3dvit/3dvit2: (24,24,24,512) fp16 per .nii.gz.

2. Stage 2 (this script):
       python 3dvit3.py --gpu 1                                  # train + eval + xai
       python 3dvit3.py --gpu 1 --no-train --checkpoint run4/checkpoints/best.pt
       python 3dvit3.py --gpu 1 --smoke-test

Architecture (~1.7 M trainable params on top of 0 unfrozen CT-CLIP params)
-------------------------------------------------------------------------
    feats  (B, 24, 24, 24, 512)        # cached
      |-- permute --> (B, 512, 24, 24, 24)
      |-- Conv3d 512->256, k=3, p=1 + GN + GELU
      |-- ConvTranspose3d 256->128, k=2, s=2          # 24 -> 48
      |    + GN + GELU
      |-- Conv3d 128->64, k=3, p=1 + GN + GELU
      |-- Conv3d 64->1,   k=1                          # voxel logits at 48^3
    sigmoid -> per-voxel lesion probability at 48^3.

Loss
----
    BCEWithLogitsLoss(pos_weight=class-frequency-balanced)
  + soft Dice  on sigmoid(logits) vs trilinearly-downsampled GT.

GT is the per-volume UNION of all ReXGroundingCT finding masks (one
binary channel). Sparse: typical positive fraction ~ 0.5-3 % of voxels,
which is why we need pos_weight + Dice.

Outputs (identical layout to run3/)
-----------------------------------
    run4/
      metrics_<val_source>.json         # train loss curve + val Dice/IoU/AUC
      scores_<val_source>.npz           # y_true (n,1) y_score (n,1) names
      checkpoints/
        best.pt                         # head + optimizer + epoch
        last.pt
      xai/
        <image_stem>/spatial_head/
            final.png                   # same 2x5 renderer as 3dvit2
            sal.npy                     # raw (48,48,48) probability
        metrics_summary.csv             # one row per probe

The renderer, GT loader, slice picker, metric implementation, dataset,
split logic and CT pre-processing are imported verbatim from
`../run3/3dvit2.py` so the figures in run3/ and run4/ are pixel-for-pixel
comparable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **k): return x


# ---------------------------------------------------------------------------
# Re-use everything battle-tested from 3dvit2.py (run3 sibling).
# ---------------------------------------------------------------------------
_THIS_DIR  = Path(__file__).resolve().parent                   # .../3dvit/run4
_PARENT    = _THIS_DIR.parent                                  # .../3dvit
_V2_PATH   = _PARENT / "run3" / "3dvit2.py"

_spec = importlib.util.spec_from_file_location("_v2", str(_V2_PATH))
_v2   = importlib.util.module_from_spec(_spec)
sys.modules["_v2"] = _v2          # required: dataclasses + pickle look this up
_spec.loader.exec_module(_v2)

# Constants we mirror so the rest of the file reads cleanly.
GRID                  = _v2.GRID                  # (24, 24, 24)
EMBED_DIM             = _v2.EMBED_DIM             # 512
VIZ_DHW               = _v2.VIZ_DHW               # (160, 256, 256)
CATEGORIES            = _v2.CATEGORIES            # 18 CT-RATE labels (used for printout only)
SHARED_FEATURE_CACHE  = _v2.SHARED_FEATURE_CACHE
CHESTCT_SEG_DIR       = _v2.CHESTCT_SEG_DIR
CT_INPUT_HW           = _v2.CT_INPUT_HW
CT_INPUT_DEPTH        = _v2.CT_INPUT_DEPTH

# Helpers we re-use directly.
get_rex80_split        = _v2.get_rex80_split
CachedFeatureDataset   = _v2.CachedFeatureDataset
_load_ctrate_labels    = _v2._load_ctrate_labels
_load_gt_segmentation  = _v2._load_gt_segmentation
_preview_volume        = _v2._preview_volume
_render_single_image   = _v2._render_single_image
_localization_metrics  = _v2._localization_metrics
_upsample_to_volume    = _v2._upsample_to_volume
_normalise01           = _v2._normalise01
_gaussian_smooth_3d    = _v2._gaussian_smooth_3d
_ct_window             = _v2._ct_window
_pick_axial_slices     = _v2._pick_axial_slices
_pick_one_index        = _v2._pick_one_index
_slice_view            = _v2._slice_view
_Probe                 = _v2._Probe
_heatmap_rgba          = _v2._heatmap_rgba          # SOFT alpha (works on undertrained heads)
# Raw loaders used by our display-only preview (does not clip to HU).
load_ct_volume         = _v2.load_ct_volume
_ctclip_crop_pad       = _v2._ctclip_crop_pad

RUN_DIR = _THIS_DIR                # outputs land HERE (run4/)


# ===========================================================================
# Disk-backed GT segmentation cache
# ===========================================================================
# Each `.nii.gz` segmentation file is ~hundreds of MB raw and very expensive
# to decode + resize on every __getitem__ call. We cache the downsampled
# (D,H,W) fp16 mask once on disk; subsequent loads are <1 ms and -- critically
# -- never touch nibabel inside DataLoader workers, eliminating the memory
# leak that was OOM-killing workers after a few hundred volumes.
SEG_CACHE_DIR = (_v2.CHESTCT_SEG_DIR.parent / "seg_cache_48")
SEG_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _gt_cache_path(name: str, head_out_dhw: Tuple[int, int, int]) -> Path:
    stem = Path(name).stem
    d = head_out_dhw[0]
    return SEG_CACHE_DIR / f"{stem}_{d}.npz"


def _gt_soft_from_disk_or_compute(name: str,
                                  head_out_dhw: Tuple[int, int, int]
                                  ) -> np.ndarray:
    """Return the soft (D,H,W) float32 GT mask at head_out_dhw resolution,
    reading from the on-disk cache when available, computing + writing it
    otherwise. Identical numerics to the previous in-RAM path."""
    cache_path = _gt_cache_path(name, head_out_dhw)
    if cache_path.exists():
        try:
            with np.load(cache_path) as nz:
                return nz["gt"].astype(np.float32, copy=False)
        except Exception:
            # Corrupt file (e.g. interrupted write) -- fall through and rebuild.
            pass
    gt = _load_gt_segmentation(name)
    if gt is None:
        arr = np.zeros(head_out_dhw, dtype=np.float32)
    else:
        mask_dhw = gt[0].astype(np.float32)               # (160, 256, 256)
        t = torch.from_numpy(mask_dhw)[None, None]        # (1, 1, D, H, W)
        t = F.interpolate(t, size=head_out_dhw, mode="trilinear",
                          align_corners=False)
        arr = t[0, 0].numpy().astype(np.float32)
    # Atomic write: tmp -> rename, so a kill mid-save can't leave a corrupt file.
    # PID-unique tmp name so PARALLEL processes (e.g. run5 and run6 sharing
    # this cache dir) don't clobber each other's tmp file.
    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, gt=arr.astype(np.float16))
    # Another process may have produced the final file first -- that's fine,
    # the content is deterministic, just drop our tmp and use theirs.
    try:
        os.replace(tmp, cache_path)
    except OSError:
        try: os.remove(tmp)
        except OSError: pass
    return arr


def precompute_gt_cache(names: List[str],
                        head_out_dhw: Tuple[int, int, int] = None) -> None:
    """Ensure every name in `names` has a cached (D,H,W) GT mask on disk.
    Runs sequentially in the calling process so peak RAM is controlled
    (one nibabel volume at a time, with explicit gc between batches)."""
    if head_out_dhw is None:
        head_out_dhw = HEAD_OUT_DHW
    todo = [n for n in names if not _gt_cache_path(n, head_out_dhw).exists()]
    if not todo:
        print(f"[gt-cache] all {len(names)} masks already cached at {SEG_CACHE_DIR}")
        return
    print(f"[gt-cache] building {len(todo)} / {len(names)} masks at {SEG_CACHE_DIR}")
    import gc
    from tqdm.auto import tqdm as _tqdm
    for i, n in enumerate(_tqdm(todo, desc="[gt-cache]", dynamic_ncols=True)):
        try:
            _gt_soft_from_disk_or_compute(n, head_out_dhw)
        except Exception as e:
            print(f"  [gt-cache] FAILED on {n}: {type(e).__name__}: {e}")
        if (i + 1) % 32 == 0:
            gc.collect()
    gc.collect()


# ===========================================================================
# Spatial head
# ===========================================================================
HEAD_OUT_DHW = (48, 48, 48)        # output grid: 2x upsample of the 24^3 feature grid


class SpatialHead(nn.Module):
    """3D ConvTranspose decoder: (B,24,24,24,512) -> (B,1,48,48,48) logits.

    Class-agnostic: predicts P("any annotated lesion at this voxel"). One
    output channel is enough because the GT we have (ReXGroundingCT entity
    masks) is the union over findings per volume; there is no per-class
    voxel supervision available without per-finding-class mapping, which
    is non-trivial.
    """

    def __init__(self, in_ch: int = EMBED_DIM, mid_ch: int = 256, hid_ch: int = 128,
                 small_ch: int = 64):
        super().__init__()
        # Reduce channels (1x1 not enough -- use 3x3 for some receptive field).
        self.reduce = nn.Sequential(
            nn.Conv3d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, mid_ch),
            nn.GELU(),
        )
        # Upsample 24 -> 48.
        self.up = nn.Sequential(
            nn.ConvTranspose3d(mid_ch, hid_ch, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(16, hid_ch),
            nn.GELU(),
        )
        # Refine at 48^3.
        self.refine = nn.Sequential(
            nn.Conv3d(hid_ch, small_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, small_ch),
            nn.GELU(),
        )
        # Per-voxel logit.
        self.cls = nn.Conv3d(small_ch, 1, kernel_size=1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, T=24, H=24, W=24, C=512) -> logits (B, 1, 48, 48, 48)."""
        # (B, T, H, W, C) -> (B, C, T, H, W). Treat T as depth so the head
        # upsamples along the SAME axis as the display volume's depth.
        x = feats.permute(0, 4, 1, 2, 3).contiguous()
        x = self.reduce(x)
        x = self.up(x)
        x = self.refine(x)
        return self.cls(x)


# ===========================================================================
# Loss functions
# ===========================================================================
def soft_dice_loss(probs: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """probs in [0,1], target in {0,1}; both (B, 1, D, H, W). Returns scalar."""
    p = probs.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(dim=1)
    denom = p.sum(dim=1) + t.sum(dim=1)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self, pos_weight: float = 30.0, dice_weight: float = 1.0,
                 bce_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        # BCEWithLogitsLoss creates pos_weight as a buffer; move it to logits.device once.
        if self.bce.pos_weight.device != logits.device:
            self.bce.pos_weight = self.bce.pos_weight.to(logits.device)
        bce = self.bce(logits, target)
        dice = soft_dice_loss(torch.sigmoid(logits), target)
        loss = self.bce_weight * bce + self.dice_weight * dice
        return loss, {"bce": float(bce.detach()), "dice": float(dice.detach())}


# ===========================================================================
# Dataset wrapping CachedFeatureDataset with GT segmentation
# ===========================================================================
class FeaturesWithSegDataset(Dataset):
    """Iterate (cached features, downsampled GT seg, name) for volumes that
    BOTH have cached features AND have a `.nii.gz` segmentation file.

    GT is loaded from `chestctdataset/segmentations/`, run through the same
    CT-CLIP crop/pad as the features (so they are spatially aligned), then
    trilinearly downsampled to HEAD_OUT_DHW = (48, 48, 48) as a SOFT mask
    in [0, 1] (proportion of original voxels in the bin that were annotated).
    A soft target is friendlier to the Dice loss than a hard binarised one.
    """

    def __init__(self, names: List[str], cache_dir: Path = SHARED_FEATURE_CACHE,
                 head_out_dhw: Tuple[int, int, int] = HEAD_OUT_DHW,
                 verbose: bool = True):
        self.cache_dir = cache_dir
        self.head_out_dhw = head_out_dhw
        kept = []
        for n in names:
            stem = Path(n).stem
            if not (cache_dir / f"{stem}.npz").exists():
                continue
            if not (CHESTCT_SEG_DIR / n).exists():
                continue
            kept.append(n)
        self.names = kept
        if verbose:
            print(f"[seg-data] {len(self.names)} volumes with features+seg "
                  f"(from {len(names)} candidates)")

    def __len__(self) -> int:
        return len(self.names)

    def _load_gt_soft(self, name: str) -> np.ndarray:
        """Read the (D,H,W) soft GT mask from the disk cache (built once at
        startup by `precompute_gt_cache`). Falls back to the slow nibabel
        path on a cache miss (and writes the cache for next time)."""
        return _gt_soft_from_disk_or_compute(name, self.head_out_dhw)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        stem = Path(name).stem
        with np.load(self.cache_dir / f"{stem}.npz") as nz:
            feats = nz["feats"].copy()                # (24, 24, 24, 512) fp16
        x = torch.from_numpy(feats).float()           # (T, H, W, C)
        y = torch.from_numpy(self._load_gt_soft(name))[None]  # (1, D, H, W)
        return x, y, name


# ===========================================================================
# Train / eval loops
# ===========================================================================
def _voxel_metrics(prob_dhw: np.ndarray, gt_dhw: np.ndarray,
                   thr_grid: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
                   ) -> Dict[str, float]:
    """Voxel-level scores at the head's native resolution (48^3).

    Returns dice@bestThr, iou@bestThr, voxel-AUC, plus the best threshold.
    """
    p = prob_dhw.ravel()
    g = (gt_dhw > 0.5).astype(np.uint8).ravel()
    if g.sum() == 0:
        return {"dice": float("nan"), "iou": float("nan"),
                "auc": float("nan"), "best_thr": float("nan")}
    # AUC (Mann-Whitney trick). Ranks must be assigned in ASCENDING order of
    # the score (rank 1 = lowest probability) for the standard formula
    # AUC = (sum_rank(pos) - n_pos*(n_pos+1)/2) / (n_pos*n_neg) to give the
    # probability that a random positive scores higher than a random negative.
    # (Earlier versions used argsort(-p), which inverted the result.)
    pos = g == 1
    n_pos = int(pos.sum()); n_neg = int((~pos).sum())
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    # Best Dice over a small grid.
    best_dice, best_iou, best_thr = -1.0, 0.0, 0.5
    for t in thr_grid:
        pred = (p >= t).astype(np.uint8)
        inter = int((pred & g).sum())
        if inter == 0:
            continue
        union = int((pred | g).sum())
        denom = int(pred.sum()) + n_pos
        dice = 2.0 * inter / denom if denom > 0 else 0.0
        iou  = inter / union if union > 0 else 0.0
        if dice > best_dice:
            best_dice, best_iou, best_thr = dice, iou, t
    if best_dice < 0:
        best_dice = 0.0
    return {"dice": float(best_dice), "iou": float(best_iou),
            "auc": auc, "best_thr": float(best_thr)}


def train_one_epoch(head: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer,
                    loss_fn: CombinedLoss, device: torch.device, epoch: int) -> Dict[str, float]:
    head.train()
    running = {"loss": 0.0, "bce": 0.0, "dice": 0.0, "n": 0}
    pbar = tqdm(loader, desc=f"train ep{epoch}", dynamic_ncols=True)
    for x, y, _names in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = head(x)                              # (B, 1, 48, 48, 48)
        loss, parts = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
        bs = x.shape[0]
        loss_v = float(loss.detach())
        running["loss"] += loss_v * bs
        running["bce"]  += parts["bce"]   * bs
        running["dice"] += parts["dice"]  * bs
        running["n"]    += bs
        pbar.set_postfix(loss=f"{loss_v:.3f}", dice_loss=f"{parts['dice']:.3f}")
    n = max(running["n"], 1)
    return {"loss": running["loss"] / n,
            "bce":  running["bce"]  / n,
            "dice_loss": running["dice"] / n}


@torch.no_grad()
def evaluate(head: nn.Module, loader: DataLoader, loss_fn: CombinedLoss,
             device: torch.device) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str]]:
    head.eval()
    losses, parts_b, parts_d = [], [], []
    per_vol_metrics: List[Dict[str, float]] = []
    y_true_vol: List[int] = []
    y_score_vol: List[float] = []
    names_all: List[str] = []
    for x, y, names in tqdm(loader, desc="val", dynamic_ncols=True):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = head(x)
        loss, parts = loss_fn(logits, y)
        losses.append(float(loss)); parts_b.append(parts["bce"]); parts_d.append(parts["dice"])
        probs = torch.sigmoid(logits).cpu().numpy()        # (B, 1, 48, 48, 48)
        gt    = y.cpu().numpy()
        for b in range(probs.shape[0]):
            m = _voxel_metrics(probs[b, 0], gt[b, 0])
            per_vol_metrics.append(m)
            # Volume-level "any-lesion" classification score = max-pool prob.
            y_score_vol.append(float(probs[b, 0].max()))
            y_true_vol.append(int((gt[b, 0] > 0.5).any()))
            names_all.append(names[b])
    # Aggregate.
    def _agg(key):
        v = [m[key] for m in per_vol_metrics if not math.isnan(m[key])]
        return float(sum(v) / len(v)) if v else float("nan")
    out = {
        "loss":      float(np.mean(losses)) if losses else float("nan"),
        "bce":       float(np.mean(parts_b)) if parts_b else float("nan"),
        "dice_loss": float(np.mean(parts_d)) if parts_d else float("nan"),
        "voxel_dice": _agg("dice"),
        "voxel_iou":  _agg("iou"),
        "voxel_auc":  _agg("auc"),
        "n_with_gt":  int(sum(1 for m in per_vol_metrics if not math.isnan(m["dice"]))),
        "n_volumes":  int(len(per_vol_metrics)),
    }
    return out, np.array(y_true_vol)[:, None], np.array(y_score_vol)[:, None], names_all


# ===========================================================================
# Splits / probe selection
# ===========================================================================
def _patient_id(name: str) -> str:
    """e.g. 'train_0002_c_2.nii.gz' -> 'train_0002'."""
    stem = name.replace(".nii.gz", "").replace(".nii", "")
    bits = stem.split("_")
    return "_".join(bits[:2]) if len(bits) >= 2 else stem


def split_val_into_val_test(val_names: List[str], seed: int = 42,
                            test_frac: float = 0.5) -> Tuple[List[str], List[str]]:
    """Patient-grouped 50/50 split of rex80's val list so val (early-stop)
    and test (final reporting) NEVER share a patient."""
    rng = random.Random(seed)
    by_pat: Dict[str, List[str]] = {}
    for n in val_names:
        by_pat.setdefault(_patient_id(n), []).append(n)
    pats = sorted(by_pat.keys())
    rng.shuffle(pats)
    n_test = max(1, int(round(len(pats) * test_frac)))
    test_pats = set(pats[:n_test])
    val, test = [], []
    for p, ns in by_pat.items():
        (test if p in test_pats else val).extend(ns)
    val.sort(); test.sort()
    return val, test


def _eligible_names(names: List[str]) -> List[str]:
    """Names that have BOTH cached features AND a GT seg mask."""
    out = []
    for n in names:
        stem = Path(n).stem
        if not (SHARED_FEATURE_CACHE / f"{stem}.npz").exists():
            continue
        if not (CHESTCT_SEG_DIR / n).exists():
            continue
        out.append(n)
    return out


def _build_probes(names: List[str]) -> List[_Probe]:
    """Construct _Probe records (features + viz volume + GT) for the given names.
    Names that fail any IO step are skipped with a warning."""
    labels = _load_ctrate_labels()
    chosen: List[_Probe] = []
    for n in names:
        stem = Path(n).stem
        if not (SHARED_FEATURE_CACHE / f"{stem}.npz").exists():
            print(f"[probe] cache missing for {n}, skipping")
            continue
        with np.load(SHARED_FEATURE_CACHE / f"{stem}.npz") as nz:
            feats = nz["feats"].copy()
        x = torch.from_numpy(feats).float()
        y = labels.get(n, np.zeros(len(CATEGORIES), dtype=np.float32))
        pos = np.where(y > 0.5)[0]
        target = int(pos[0]) if pos.size else 0
        label_str = ",".join(CATEGORIES[k] for k in pos.tolist()) if pos.size else "(none)"
        # Use the contrast-preserving preview (not _v2._preview_volume, which
        # HU-saturates raw int16 CT-RATE volumes to all-white). The output is in
        # [-1, 1] so `_v2._ct_window` and `_v2._render_single_image` work
        # exactly as they do in run3.
        try:
            viz = _preview_volume_display(n)
        except Exception as e:
            print(f"[probe] preview failed for {n}: {type(e).__name__}: {e}; skipping")
            continue
        gt = _load_gt_segmentation(n)
        gt_mask, gt_findings = (gt[0], gt[1]) if gt is not None else (None, [])
        chosen.append(_Probe(name=n, feats=x.contiguous(), label=y,
                             target_class=target, label_str=label_str,
                             viz_volume=viz, gt_mask=gt_mask, gt_findings=gt_findings))
    return chosen


def _saliency_for_probes(head: nn.Module, probes: List[_Probe],
                        device: torch.device) -> List[np.ndarray]:
    """Forward the head once for all probes; return list of (48,48,48) probs."""
    head.eval()
    feats = torch.stack([p.feats for p in probes], dim=0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(head(feats)).cpu().numpy()
    return [probs[i, 0] for i in range(len(probes))]


def _render_epoch_strip(probe: _Probe,
                        sal_by_epoch: Dict[int, np.ndarray],
                        out_path: Path,
                        val_dice_by_epoch: Optional[Dict[int, float]] = None) -> None:
    """One PNG: a grid showing how the spatial-head saliency for ONE training
    volume evolves across snapshot epochs.

        rows = 3 anatomical slices (axial-low, axial-mid, axial-high through
               the GT lesion -- so the user sees the FULL lesion extent),
               or 3 evenly-spread axial slices around the saliency peak if
               no GT is available.
        cols = one snapshot epoch each.

    Each cell shows: properly-windowed CT in grayscale + percentile-masked
    heatmap overlay + GT lesion contoured in green. Column titles report
    the epoch (and val dice if available); row titles report the slice index.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    epochs = sorted(sal_by_epoch.keys())
    n = len(epochs)
    # probe.viz_volume is already a contrast-preserving preview in [-1, 1]
    # (built by _build_probes via _preview_volume_display), so _ct_window
    # below recovers a properly windowed grayscale image.
    vol = probe.viz_volume
    gt = probe.gt_mask                                  # (D, H, W) bool or None
    D = vol.shape[0]

    # Pick a SINGLE fixed set of 3 axial slices for the whole strip so the
    # eye can compare across epochs cell-for-cell.
    if gt is not None and gt.any():
        z_idxs = _pick_axial_slices(gt, np.zeros_like(vol, dtype=np.float32), n=3)
    else:
        # Fall back: use the first epoch's saliency to find the peak slice.
        first_sal = _upsample_to_volume(sal_by_epoch[epochs[0]], vol.shape)
        first_sal = _gaussian_smooth_3d(_normalise01(first_sal), sigma=2.0)
        z_idxs = _pick_axial_slices(None, first_sal, n=3)
    # Spread evenly if dedup collapsed them to <3.
    while len(z_idxs) < 3:
        z_idxs.append(z_idxs[-1])

    fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 3.2 * 3), squeeze=False)
    cmap_name = "turbo"
    for ci, e in enumerate(epochs):
        sal_full = _upsample_to_volume(sal_by_epoch[e], vol.shape)
        sal_full = _gaussian_smooth_3d(sal_full, sigma=2.0)
        sal_full = _normalise01(sal_full)
        # Warn (once per probe-epoch) if the head's saliency is essentially
        # constant -- there's nothing meaningful to overlay in that case.
        if float(sal_by_epoch[e].max() - sal_by_epoch[e].min()) < 1e-3:
            print(f"  [warn] degenerate saliency for {probe.name} @ epoch {e:02d} "
                  f"(range={float(sal_by_epoch[e].max() - sal_by_epoch[e].min()):.4f}); "
                  f"overlay will look uniform -- train for more epochs.")
        for ri, z in enumerate(z_idxs):
            ax = axes[ri][ci]
            # Identical CT + heatmap blending to run3 (`_v2._render_single_image`).
            ax.imshow(_ct_window(vol[z]), cmap="gray", vmin=0.0, vmax=1.0,
                      interpolation="bilinear")
            ax.imshow(_heatmap_rgba(sal_full[z], cmap_name=cmap_name),
                      interpolation="bilinear")
            if gt is not None:
                gt_slice = gt[z].astype(np.float32)
                if gt_slice.any():
                    ax.contour(gt_slice, levels=[0.5], colors="lime", linewidths=1.4)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                title = f"epoch {e:02d}"
                if val_dice_by_epoch and e in val_dice_by_epoch \
                   and not math.isnan(val_dice_by_epoch[e]):
                    title += f"\nval dice={val_dice_by_epoch[e]:.3f}"
                ax.set_title(title, fontsize=11)
            if ci == 0:
                ax.set_ylabel(f"axial z={z}", fontsize=10)

    sm = plt.cm.ScalarMappable(cmap=cmap_name,
                               norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(),
                        shrink=0.7, location="right", pad=0.012)
    cbar.set_label("spatial-head saliency  (normalised 0..1)", fontsize=10)

    stem = Path(probe.name).stem
    fig.suptitle(
        f"{stem}   spatial-head saliency over training   "
        f"(green = ReXGroundingCT lesion)",
        fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.92, bottom=0.04, left=0.06, right=0.91,
                        wspace=0.06, hspace=0.10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor="white")
    plt.close(fig)


def _ct_window_robust(slice2d: np.ndarray, lo_pct: float = 1.0,
                      hi_pct: float = 99.0) -> np.ndarray:
    """Per-slice percentile windowing used as a fallback if no display volume
    is supplied. Maps [1st, 99th] percentile to [0, 1]."""
    s = slice2d.astype(np.float32)
    lo, hi = np.percentile(s, [lo_pct, hi_pct])
    if hi - lo < 1e-6:
        return np.zeros_like(s)
    return np.clip((s - lo) / (hi - lo), 0.0, 1.0)


def _preview_volume_display(name: str,
                            target_dhw: Tuple[int, int, int] = VIZ_DHW
                            ) -> np.ndarray:
    """Display-only CT preview that PRESERVES contrast and returns the SAME
    [-1, 1] value range as `_v2._preview_volume` (so it can be substituted
    into `probe.viz_volume` and used by run3's renderer unchanged).

    Why we need a replacement for `_v2._preview_volume`
    --------------------------------------------------
    `_v2._preview_volume` clips to HU [-1000, 1000] and divides by 1000.
    CT-RATE NIfTIs store raw int16 (slope/intercept live in a separate CSV),
    so a body slice has values in the thousands and the HU clip saturates
    every tissue voxel to +1.0. The slice ends up a white block.

    We instead percentile-normalise the RAW values, then map to [-1, 1]
    (linear, so `_v2._ct_window(slice) = (slice + 1) / 2` recovers a
    well-contrasted grayscale image). The CT-CLIP center-crop + pad and the
    resize to `target_dhw` are kept identical to `_v2._preview_volume` so
    the display grid lines up 1:1 with the saliency and the GT segmentation.
    """
    vol = load_ct_volume(name)                       # (H, W, D) raw int16-like
    lo, hi = np.percentile(vol, [1.0, 99.0])
    if hi - lo < 1e-6:
        unit = np.zeros_like(vol, dtype=np.float32)
    else:
        unit = np.clip((vol - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    unit = _ctclip_crop_pad(unit, fill=0.0)          # (480, 480, 240)
    unit = np.transpose(unit, (2, 0, 1))             # (D, H, W)
    t = torch.from_numpy(unit)[None, None]
    t = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    out = t[0, 0].numpy().astype(np.float32)
    return out * 2.0 - 1.0                           # [0, 1] -> [-1, 1]


# ===========================================================================
# XAI rendering: re-use 3dvit2's renderer with method="spatial_head"
# ===========================================================================
def _select_probes_for_head(val_names: List[str], num_probes: int,
                            image_names: Optional[List[str]] = None) -> List[_Probe]:
    """Pick val volumes with GT seg to render. Mirrors 3dvit2's _select_probes
    semantics but works directly off a list of names since we don't need
    classification labels (the head is class-agnostic).
    """
    labels = _load_ctrate_labels()
    candidates: List[str]
    if image_names:
        candidates = [n if n.endswith(".nii.gz") else n + ".nii.gz" for n in image_names]
    else:
        candidates = [n for n in val_names if (CHESTCT_SEG_DIR / n).exists()]
    chosen: List[_Probe] = []
    for n in candidates:
        if len(chosen) >= num_probes:
            break
        stem = Path(n).stem
        if not (SHARED_FEATURE_CACHE / f"{stem}.npz").exists():
            print(f"[xai] cache missing for {n}, skipping")
            continue
        with np.load(SHARED_FEATURE_CACHE / f"{stem}.npz") as nz:
            feats = nz["feats"].copy()
        x = torch.from_numpy(feats).float()
        y = labels.get(n, np.zeros(len(CATEGORIES), dtype=np.float32))
        pos = np.where(y > 0.5)[0]
        target = int(pos[0]) if pos.size else 0
        label_str = ",".join(CATEGORIES[k] for k in pos.tolist()) if pos.size else "(none)"
        try:
            viz = _preview_volume(n)
        except Exception as e:
            print(f"[xai] preview failed for {n}: {type(e).__name__}: {e}; skipping")
            continue
        gt = _load_gt_segmentation(n)
        gt_mask, gt_findings = (gt[0], gt[1]) if gt is not None else (None, [])
        chosen.append(_Probe(name=n, feats=x.contiguous(), label=y,
                             target_class=target, label_str=label_str,
                             viz_volume=viz, gt_mask=gt_mask, gt_findings=gt_findings))
    return chosen


def render_spatial_head(head: nn.Module, probes: List[_Probe], out_dir: Path,
                        device: torch.device, method_label: Optional[str] = None,
                        image_filename: str = "final.png",
                        save_npy: bool = True,
                        ) -> Tuple[List[Dict[str, float]], List[float]]:
    """Run the trained head on each probe, save final.png + sal.npy, return
    per-probe metric dicts (computed inside `_render_single_image` against
    the GT seg in the display frame -- so directly comparable to run3's
    metrics_summary.csv)."""
    if method_label is None:
        method_label = "Spatial head  (trained 3D upsampler on cached CT-CLIP features)"
    method = "spatial_head"
    head.eval()
    all_metrics: List[Dict[str, float]] = []
    scores: List[float] = []
    feats = torch.stack([p.feats for p in probes], dim=0).to(device)
    with torch.no_grad():
        logits = head(feats)                                   # (n, 1, 48, 48, 48)
        probs = torch.sigmoid(logits).cpu().numpy()
    for i, probe in enumerate(probes):
        sal = probs[i, 0]                                      # (48, 48, 48)
        # Volume-level "score" reported in the figure header.
        score = float(sal.max())
        scores.append(score)
        stem = Path(probe.name).stem
        per_image_dir = out_dir / stem / method
        per_image_dir.mkdir(parents=True, exist_ok=True)
        m = _render_single_image(per_image_dir / image_filename, method_label,
                                 probe, sal, score)
        if save_npy:
            np.save(per_image_dir / "sal.npy", sal.astype(np.float32))
        all_metrics.append(m)
    print(f"[xai] spatial_head -> {out_dir}/<image>/spatial_head/{image_filename}  ({len(probes)} images)")
    return all_metrics, scores


# ===========================================================================
# Driver
# ===========================================================================
def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu"); gpu_name = "cpu"
    print(f"[env] device={device} ({gpu_name})", flush=True)
    print(f"[env] feature cache = {SHARED_FEATURE_CACHE}")
    print(f"[env] seg dir       = {CHESTCT_SEG_DIR}")

    run_dir = Path(args.out_dir) if args.out_dir else RUN_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    training_out = run_dir / "training"
    test_out     = run_dir / "test"

    # ---- splits (patient-grouped, NO LEAKAGE) ----------------------------
    # rex80 already gives a patient-disjoint train/val. We further split val
    # 50/50 by patient into:
    #   val  -> early-stopping / per-epoch metrics
    #   test -> ONLY touched at the very end, used for the 5 final figures
    split = get_rex80_split()
    tr_names = split["train"]
    val_pool = split["val"]
    va_names, te_names = split_val_into_val_test(val_pool, seed=args.seed,
                                                 test_frac=args.test_frac)
    if args.max_train is not None: tr_names = tr_names[: args.max_train]
    if args.max_val   is not None: va_names = va_names[: args.max_val]
    if args.max_test  is not None: te_names = te_names[: args.max_test]
    # Sanity: zero patient overlap across the three splits.
    tr_pats = {_patient_id(n) for n in tr_names}
    va_pats = {_patient_id(n) for n in va_names}
    te_pats = {_patient_id(n) for n in te_names}
    assert tr_pats.isdisjoint(va_pats), "patient leakage train<->val"
    assert tr_pats.isdisjoint(te_pats), "patient leakage train<->test"
    assert va_pats.isdisjoint(te_pats), "patient leakage val<->test"

    tr_ds = FeaturesWithSegDataset(tr_names, verbose=False)
    va_ds = FeaturesWithSegDataset(va_names, verbose=False)
    te_eligible = _eligible_names(te_names)
    print(f"[data] patient-grouped split  (no leakage):")
    print(f"        train  volumes_with_feats+seg = {len(tr_ds):4d}   (patients={len(tr_pats)})")
    print(f"        val    volumes_with_feats+seg = {len(va_ds):4d}   (patients={len(va_pats)})  [early-stopping]")
    print(f"        test   eligible volumes       = {len(te_eligible):4d}   (patients={len(te_pats)})  [final figures only]")
    if len(tr_ds) == 0 and not args.no_train:
        raise SystemExit(
            "No training volumes have BOTH cached features and a seg mask.\n"
            "Run `python ../precompute_features.py --gpu N` first."
        )

    # One-time precompute of downsampled GT masks to disk. After this every
    # DataLoader worker just reads tiny .npz files -- no nibabel, no leak.
    precompute_gt_cache(sorted(set(tr_ds.names) | set(va_ds.names)))

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.workers, pin_memory=(device.type == "cuda"),
                           persistent_workers=(args.workers > 0))
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers, pin_memory=(device.type == "cuda"),
                           persistent_workers=(args.workers > 0))

    # ---- model -----------------------------------------------------------
    head = SpatialHead().to(device)
    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"[model] SpatialHead trainable params = {n_params/1e6:.2f}M  "
          f"(CT-CLIP backbone is NOT used here -- we operate on cached features)")

    loss_fn = CombinedLoss(pos_weight=args.pos_weight,
                           dice_weight=args.dice_weight,
                           bce_weight=args.bce_weight).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)

    # ---- resume ----------------------------------------------------------
    # `best_score` tracks the metric we use to pick best.pt. We now use
    # voxel_auc (more stable + actually reflects localisation quality);
    # accept either "best_score" or the legacy "best_dice" key from older ckpts.
    start_epoch = 0
    best_score = -1.0
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location=device)
        head.load_state_dict(ck["head"])
        if "optimizer" in ck and not args.no_train:
            opt.load_state_dict(ck["optimizer"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_score = float(ck.get("best_score", ck.get("best_dice", -1.0)))
        print(f"[ckpt] loaded {args.checkpoint} (epoch={start_epoch-1}, best_score={best_score:.3f})")

    # ---- training-time XAI probes (2 from TRAIN, watched across epochs) ----
    history: List[Dict[str, float]] = []
    snapshot_probes: List[_Probe] = []
    snap_epochs: List[int] = []
    sals_by_probe: Dict[str, Dict[int, np.ndarray]] = {}
    val_dice_by_epoch: Dict[int, float] = {}
    if not args.no_train and args.num_train_probes > 0:
        tr_eligible = _eligible_names(tr_names)
        if args.train_image_names:
            forced = [s.strip() if s.strip().endswith(".nii.gz") else s.strip() + ".nii.gz"
                      for s in args.train_image_names.split(",") if s.strip()]
            forced = [n for n in forced if n in tr_eligible]
            picks = forced[: args.num_train_probes]
        else:
            picks = []
        if len(picks) < args.num_train_probes:
            rng = random.Random(args.seed)
            pool = [n for n in tr_eligible if n not in picks]
            rng.shuffle(pool)
            picks.extend(pool[: args.num_train_probes - len(picks)])
        print(f"[train-xai] selected {len(picks)} TRAINING probes for per-epoch snapshots:")
        for n in picks:
            print(f"             {n}")
        snapshot_probes = _build_probes(picks)
        sals_by_probe = {p.name: {} for p in snapshot_probes}
        # Snapshot epochs: either a fixed stride (--snapshot-every) or N
        # evenly-spaced points across the run.
        if args.snapshot_every > 0:
            snap_epochs = list(range(0, args.epochs, args.snapshot_every))
            if snap_epochs[-1] != args.epochs - 1:
                snap_epochs.append(args.epochs - 1)
        elif args.epochs <= 1:
            snap_epochs = [0]
        else:
            snap_epochs = sorted(set(int(round(x)) for x in
                                     np.linspace(0, args.epochs - 1, args.num_snapshots)))
        print(f"[train-xai] snapshot epochs = {snap_epochs}")

    if not args.no_train:
        t0 = time.time()
        for epoch in range(start_epoch, args.epochs):
            tr_log = train_one_epoch(head, tr_loader, opt, loss_fn, device, epoch)
            va_log, _, _, _ = evaluate(head, va_loader, loss_fn, device)
            rec = {"epoch": epoch, **{f"train/{k}": v for k, v in tr_log.items()},
                                  **{f"val/{k}":   v for k, v in va_log.items()}}
            history.append(rec)
            val_dice_by_epoch[epoch] = va_log["voxel_dice"]
            print(f"[ep {epoch:02d}]  train loss {tr_log['loss']:.3f}  "
                  f"|  val loss {va_log['loss']:.3f}  voxel_dice {va_log['voxel_dice']:.3f}  "
                  f"voxel_iou {va_log['voxel_iou']:.3f}  voxel_auc {va_log['voxel_auc']:.3f}",
                  flush=True)
            torch.save({"head": head.state_dict(), "optimizer": opt.state_dict(),
                        "epoch": epoch, "best_score": best_score,
                        "args": vars(args)}, ckpt_dir / "last.pt")
            # Select best.pt by val/voxel_auc -- soft localisation quality.
            # voxel_dice is too sensitive to thresholding on tiny lesions.
            cur_score = va_log["voxel_auc"]
            if not math.isnan(cur_score) and cur_score > best_score:
                best_score = cur_score
                torch.save({"head": head.state_dict(), "optimizer": opt.state_dict(),
                            "epoch": epoch, "best_score": best_score,
                            "args": vars(args)}, ckpt_dir / "best.pt")
                print(f"  [ckpt] new best (voxel_auc={best_score:.3f}) -> best.pt")
            # Cache the head's saliency for the snapshot epochs.
            if snapshot_probes and epoch in snap_epochs:
                try:
                    sals = _saliency_for_probes(head, snapshot_probes, device)
                    for p, s in zip(snapshot_probes, sals):
                        sals_by_probe[p.name][epoch] = s
                    print(f"  [snap] cached saliency for epoch {epoch:02d}  "
                          f"({len(snapshot_probes)} probes)")
                except Exception as e:
                    print(f"  [snap] failed: {type(e).__name__}: {e}")
        print(f"[train] done in {(time.time()-t0)/60:.1f} min. best voxel_auc = {best_score:.3f}")
        # Load best for the test-set figures + metrics.
        best_path = ckpt_dir / "best.pt"
        if best_path.exists():
            ck = torch.load(best_path, map_location=device)
            head.load_state_dict(ck["head"])
            sc = ck.get("best_score", ck.get("best_dice"))
            sc_str = f"{sc:.3f}" if isinstance(sc, (int, float)) else str(sc)
            print(f"[ckpt] reloaded best.pt for final eval (epoch={ck.get('epoch')}, "
                  f"best_score={sc_str})")

    # ---- final val eval (used for the metrics JSON, not for figures) ----
    va_log, y_true, y_score, names = evaluate(head, va_loader, loss_fn, device)
    print(f"[final-val] loss={va_log['loss']:.3f}  "
          f"voxel_dice={va_log['voxel_dice']:.3f}  "
          f"voxel_iou={va_log['voxel_iou']:.3f}  "
          f"voxel_auc={va_log['voxel_auc']:.3f}  "
          f"(n={va_log['n_volumes']}, with_gt={va_log['n_with_gt']})")

    np.savez_compressed(run_dir / f"scores_{args.val_source}.npz",
                        y_true=y_true, y_score=y_score, names=np.array(names))
    with open(run_dir / f"metrics_{args.val_source}.json", "w") as f:
        json.dump({
            "args": vars(args),
            "metrics_val": va_log,
            "splits": {"n_train": len(tr_ds), "n_val": len(va_ds),
                       "n_test_eligible": len(te_eligible),
                       "train_image_probes": [p.name for p in snapshot_probes],
                       "snapshot_epochs": snap_epochs},
            "categories": ["AnyLesion"],
            "head_out_dhw": list(HEAD_OUT_DHW),
            "history": history,
        }, f, indent=2)
    print(f"[results] saved -> {run_dir / f'metrics_{args.val_source}.json'}")

    # ---- write training/ figures (per-epoch strips for TRAIN probes) ----
    if snapshot_probes:
        for p in snapshot_probes:
            stem = Path(p.name).stem
            sal_dict = sals_by_probe.get(p.name, {})
            if not sal_dict:
                print(f"[training-xai] no snapshots for {stem}; skipping strip")
                continue
            out_path = training_out / stem / "epochs.png"
            _render_epoch_strip(p, sal_dict, out_path,
                                val_dice_by_epoch=val_dice_by_epoch)
            for e, sal in sal_dict.items():
                np.save(training_out / stem / f"epoch_{e:02d}.npy",
                        sal.astype(np.float32))
            print(f"[training-xai] {stem} -> {out_path}  "
                  f"(epochs={sorted(sal_dict.keys())})")

    # ---- write test/ figures (final outputs on 5 unseen TEST volumes) ----
    if not args.no_xai:
        if args.test_image_names:
            forced = [s.strip() if s.strip().endswith(".nii.gz") else s.strip() + ".nii.gz"
                      for s in args.test_image_names.split(",") if s.strip()]
            picks = [n for n in forced if n in te_eligible][: args.num_test_probes]
        else:
            picks = te_eligible[: args.num_test_probes]
        test_probes = _build_probes(picks)
        if not test_probes:
            print("[test-xai] no probes selected -- skipping")
        else:
            print(f"[test-xai] rendering {len(test_probes)} TEST probes:")
            sals = _saliency_for_probes(head, test_probes, device)
            metric_keys = ["pointing_game", "iou", "dice", "auc", "inside_outside_ratio"]
            test_out.mkdir(parents=True, exist_ok=True)
            csv_path = test_out / "metrics_summary.csv"
            method_label = "Spatial head  (final, on held-out TEST volume)"
            with open(csv_path, "w") as f:
                f.write("image,target_class,P_present," + ",".join(metric_keys) + "\n")
                for probe, sal in zip(test_probes, sals):
                    stem = Path(probe.name).stem
                    per_image_dir = test_out / stem
                    per_image_dir.mkdir(parents=True, exist_ok=True)
                    score = float(sal.max())
                    m = _render_single_image(per_image_dir / "final.png",
                                             method_label, probe, sal, score)
                    np.save(per_image_dir / "sal.npy", sal.astype(np.float32))
                    print(f"        {probe.name}  ->  {per_image_dir / 'final.png'}")
                    row = [probe.name, CATEGORIES[probe.target_class], f"{score:.4f}"]
                    row += [f"{m[k]:.4f}" for k in metric_keys]
                    f.write(",".join(row) + "\n")
            print(f"[test-xai] per-probe metrics -> {csv_path}")

    print("[done]")


# ===========================================================================
# CLI
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser()
    # training
    p.add_argument("--epochs",       type=int,   default=20)
    p.add_argument("--batch-size",   type=int,   default=8)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--wd",           type=float, default=1e-4)
    p.add_argument("--workers",      type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--pos-weight",   type=float, default=30.0,
                   help="BCE pos_weight to compensate for very sparse positives.")
    p.add_argument("--bce-weight",   type=float, default=1.0)
    p.add_argument("--dice-weight",  type=float, default=1.0)
    # data
    p.add_argument("--val-source",   type=str,   default="rex80",
                   choices=["rex80"],
                   help="Only rex80 is supported here: training requires per-volume "
                        "seg files which only exist for the ReXGroundingCT subset.")
    p.add_argument("--cache-dir",    type=str,   default=None)
    p.add_argument("--gpu",          type=int,   default=1)
    p.add_argument("--max-train",    type=int,   default=None)
    p.add_argument("--max-val",      type=int,   default=None)
    p.add_argument("--max-test",     type=int,   default=None)
    p.add_argument("--test-frac",    type=float, default=0.5,
                   help="Fraction of rex80 val (patient-grouped) reserved as TEST.")
    # control
    p.add_argument("--checkpoint",   type=str,   default="",
                   help="Resume / load head weights from this .pt.")
    p.add_argument("--no-train",     action="store_true",
                   help="Skip training -- requires --checkpoint.")
    p.add_argument("--no-xai",       action="store_true",
                   help="Skip writing test/ figures.")
    # XAI probes
    p.add_argument("--num-train-probes", type=int, default=2,
                   help="Number of TRAINING images watched across epochs.")
    p.add_argument("--num-test-probes",  type=int, default=5,
                   help="Number of TEST images rendered at the end.")
    p.add_argument("--num-snapshots",    type=int, default=5,
                   help="How many evenly-spaced snapshot epochs to keep "
                        "(for the side-by-side training/ strip). Ignored if "
                        "--snapshot-every > 0.")
    p.add_argument("--snapshot-every",   type=int, default=0,
                   help="If > 0, snapshot the head at epochs [0, k, 2k, ...] "
                        "with stride = this value (overrides --num-snapshots).")
    p.add_argument("--train-image-names", type=str, default="",
                   help="Comma-separated training-volume names to force as snapshot probes.")
    p.add_argument("--test-image-names",  type=str, default="",
                   help="Comma-separated test-volume names to force as test probes.")
    p.add_argument("--out-dir",        type=str, default="",
                   help="Default: this file's directory (run4/).")
    p.add_argument("--smoke-test",   action="store_true")

    args = p.parse_args()
    if args.smoke_test:
        args.epochs = 2
        args.batch_size = 2
        args.workers = 0
        args.max_train = 4
        args.max_val = 2
        args.max_test = 2
        args.num_train_probes = 2
        args.num_test_probes = 2
        args.num_snapshots = 2
    if args.no_train and not args.checkpoint:
        raise SystemExit("--no-train requires --checkpoint to load weights.")
    return args


if __name__ == "__main__":
    run(parse_args())
