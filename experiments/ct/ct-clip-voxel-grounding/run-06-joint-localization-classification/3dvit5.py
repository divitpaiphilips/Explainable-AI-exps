"""
3dvit5.py
=========

CT-CLIP features  +  trainable **spatial head**  +  trainable
**localization-guided multi-label classifier**.

What's different vs run5/3dvit4.py
----------------------------------
`run5/3dvit4.py` trains ONE head (a 3D ConvTranspose decoder) on cached
CT-CLIP features and supervises it at the voxel level with the union of
ReXGroundingCT entity masks. The CT-RATE 18-class labels are loaded but
only used for figure captions.

This script keeps that spatial head EXACTLY as it was (so the run4 and
run6 heatmaps stay directly comparable) and adds a second branch:

    cached feats  F : (B, 512, 24, 24, 24)            [frozen CT-CLIP, untouched]
       │
       ├── SpatialHead  -> logits_loc (B,1,48,48,48) -> sigmoid -> M (heatmap)
       │
       │      M is mean-pooled to 24^3 so it aligns with F.
       │
       │      v_att = sum_v M24(v) * F(v) / sum_v M24(v)        (heatmap-weighted GAP)
       │
       └── ClassifierHead( v_att ) -> logits_cls (B, 18)

Why NO global-pool bypass (changed from earlier design)
-------------------------------------------------------
The hypothesis run6 is testing is:

    "Does disease classification force spatial grounding to become more precise?"

For that hypothesis to be testable, classification gradients MUST have only
one route back into the spatial head: through the heatmap itself. If we
concatenate v_att with a global-avg-pool fallback v_gap, the classifier
can (and almost certainly will) learn to ignore v_att entirely, route every
bit of useful gradient through v_gap, and leave the spatial head untouched
by classification supervision. We'd then see classification go up while
localization stays flat -- and we wouldn't be able to tell whether the
heatmap is contributing anything at all.

Dropping v_gap forces the classifier to depend on the heatmap. If the
heatmap is broad and uninformative, classification stays bad and a strong
gradient pushes the localizer to sharpen. That is the whole point.

Joint loss:
    L = lambda_cls * BCE_per_class(logits_cls, y_cls)
      + lambda_loc * ( BCE_pw(logits_loc, y_loc) + Dice(sigmoid(logits_loc), y_loc) )

Fixes baked in (from the design discussion)
-------------------------------------------
* Mask dropout              : with prob p, replace M with uniform 1's during
  training -> classifier can't over-rely on attention.
* Mask detach (phase 1)     : for the first --cls-warmup-epochs, the spatial
  head is supervised purely by the localization loss; the mask going into
  pooling is `.detach()`'d so classification gradients don't drag the
  localizer toward "easy classification" attention before it has learned
  anything.
* Per-class pos_weight (BCE): computed from the train-set class frequency,
  capped at --cls-pos-weight-cap to avoid blow-ups on extremely rare classes.
* Optional focal loss       : --cls-focal-gamma > 0 switches to focal BCE.
* Composite best_score      : best.pt selected on
        0.5 * val/voxel_auc  +  0.5 * val/cls_macro_auroc
  so neither head silently regresses.
* Stratified eval           : voxel metrics are also reported broken down
  by classification correctness (TP / FP / FN / TN at thr=0.5, per class).
* Backward-compatible ckpts : `head_state` matches run5/3dvit4.py shape;
  `classifier_state` is loaded if present, otherwise re-initialized; old
  `best_score` / `best_dice` keys are accepted.

Pipeline (same two-stage layout as run3/run4/run5)
--------------------------------------------------
1. Stage 1 (one-time, identical cache as the previous runs):
       python ../precompute_features.py --gpu 1

2. Stage 2 (this script):
       python 3dvit5.py --gpu 1
       python 3dvit5.py --gpu 1 --no-train --checkpoint run6(+classifier)/checkpoints/best.pt
       python 3dvit5.py --gpu 1 --smoke-test

Output layout (mirrors run4/, plus classifier additions)
--------------------------------------------------------
    run6(+classifier)/
      metrics_<val_source>.json         # history, voxel metrics, cls metrics
      scores_<val_source>.npz           # y_true_loc / y_score_loc / y_true_cls / y_score_cls
      checkpoints/
        best.pt                         # head + classifier + opt + epoch + best_score
        last.pt
      training/
        <stem>/epochs.png               # per-epoch saliency strip (TRAIN probes)
        <stem>/epoch_NN.npy
      test/
        metrics_summary.csv             # one row per TEST probe (loc metrics)
        classification_summary.csv      # one row per TEST probe (top-k cls preds)
        <stem>/final.png
        <stem>/sal.npy
        <stem>/preds.json               # full 18-class probability vector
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
# Re-use everything battle-tested from run3/3dvit2.py (so figures, splits,
# GT loader, metrics and renderer are pixel-for-pixel comparable to run3 / run4).
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent                  # .../3dvit/run6(+classifier)
_PARENT   = _THIS_DIR.parent                                 # .../3dvit
_V2_PATH  = _PARENT / "run3" / "3dvit2.py"

_spec = importlib.util.spec_from_file_location("_v2", str(_V2_PATH))
_v2   = importlib.util.module_from_spec(_spec)
sys.modules["_v2"] = _v2
_spec.loader.exec_module(_v2)

GRID                  = _v2.GRID                  # (24, 24, 24)
EMBED_DIM             = _v2.EMBED_DIM             # 512
VIZ_DHW               = _v2.VIZ_DHW               # (160, 256, 256)
CATEGORIES            = _v2.CATEGORIES            # 18 CT-RATE labels
NUM_CLASSES           = len(CATEGORIES)
SHARED_FEATURE_CACHE  = _v2.SHARED_FEATURE_CACHE
CHESTCT_SEG_DIR       = _v2.CHESTCT_SEG_DIR

get_rex80_split        = _v2.get_rex80_split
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
_heatmap_rgba          = _v2._heatmap_rgba
_Probe                 = _v2._Probe
load_ct_volume         = _v2.load_ct_volume
_ctclip_crop_pad       = _v2._ctclip_crop_pad

RUN_DIR = _THIS_DIR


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
            pass  # corrupt -> rebuild
    gt = _load_gt_segmentation(name)
    if gt is None:
        arr = np.zeros(head_out_dhw, dtype=np.float32)
    else:
        mask_dhw = gt[0].astype(np.float32)
        t = torch.from_numpy(mask_dhw)[None, None]
        t = F.interpolate(t, size=head_out_dhw, mode="trilinear",
                          align_corners=False)
        arr = t[0, 0].numpy().astype(np.float32)
    # PID-unique tmp so parallel processes (run5 + run6) don't race on the
    # same filename.
    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, gt=arr.astype(np.float16))
    try:
        os.replace(tmp, cache_path)
    except OSError:
        try: os.remove(tmp)
        except OSError: pass
    return arr


def precompute_gt_cache(names: List[str],
                        head_out_dhw: Tuple[int, int, int] = None) -> None:
    """Ensure every name in `names` has a cached (D,H,W) GT mask on disk.
    Runs sequentially in the calling process so peak RAM is controlled."""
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
# Heads
# ===========================================================================
HEAD_OUT_DHW = (48, 48, 48)        # spatial-head output grid (2x upsample of 24^3)


class SpatialHead(nn.Module):
    """3D ConvTranspose decoder: (B,24,24,24,512) -> (B,1,48,48,48) logits.

    Identical architecture to run5/3dvit4.SpatialHead so the checkpoints
    are weight-compatible.
    """

    def __init__(self, in_ch: int = EMBED_DIM, mid_ch: int = 256, hid_ch: int = 128,
                 small_ch: int = 64):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv3d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, mid_ch),
            nn.GELU(),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose3d(mid_ch, hid_ch, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(16, hid_ch),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(hid_ch, small_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, small_ch),
            nn.GELU(),
        )
        self.cls = nn.Conv3d(small_ch, 1, kernel_size=1)

    def forward(self, feats_bchwd: torch.Tensor) -> torch.Tensor:
        """feats_bchwd: (B, C=512, T=24, H=24, W=24) -> (B, 1, 48, 48, 48)."""
        x = self.reduce(feats_bchwd)
        x = self.up(x)
        x = self.refine(x)
        return self.cls(x)


class ClassifierHead(nn.Module):
    """MLP on heatmap-weighted pooled features -> per-class logits.

    Input dim = EMBED_DIM (512). No global-avg-pool bypass: see the module
    docstring for why this is intentional.
    """

    def __init__(self, in_dim: int = EMBED_DIM, hidden: int = 512,
                 n_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class JointModel(nn.Module):
    """Combines SpatialHead + ClassifierHead with mask-weighted attention pooling.

    forward signature returns:
        logits_loc : (B, 1, 48, 48, 48)
        logits_cls : (B, NUM_CLASSES)
        mask24     : (B, 1, 24, 24, 24) -- the attention mask actually used
                     for pooling (after sigmoid + mean-pool to 24^3 + optional
                     mask dropout + optional detach). Saved for debugging.
    """

    def __init__(self, head: SpatialHead, classifier: ClassifierHead):
        super().__init__()
        self.head = head
        self.classifier = classifier
        # Runtime knobs, flipped by the trainer per epoch / step.
        self.detach_mask_for_cls: bool = False
        self.mask_dropout_p: float = 0.0
        self._eps = 1e-6

    @staticmethod
    def _permute_feats(feats_bthwc: torch.Tensor) -> torch.Tensor:
        """(B, T, H, W, C) -> (B, C, T, H, W)."""
        return feats_bthwc.permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, feats_bthwc: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_bchwd = self._permute_feats(feats_bthwc)              # (B, 512, 24, 24, 24)
        logits_loc = self.head(f_bchwd)                         # (B, 1, 48, 48, 48)

        # Build the attention mask used by the classifier.
        m48 = torch.sigmoid(logits_loc)                         # (B, 1, 48, 48, 48)
        # mean-pool to 24^3 (factor 2 in each dim) to align with F.
        m24 = F.avg_pool3d(m48, kernel_size=2, stride=2)        # (B, 1, 24, 24, 24)

        # Mask dropout: replace whole mask with uniform 1's with prob p
        # (per sample). Only active in training.
        if self.training and self.mask_dropout_p > 0.0:
            drop = (torch.rand(m24.shape[0], 1, 1, 1, 1,
                               device=m24.device) < self.mask_dropout_p).float()
            m24 = drop * torch.ones_like(m24) + (1.0 - drop) * m24

        m24_for_pool = m24.detach() if self.detach_mask_for_cls else m24

        # Heatmap-weighted pooling. This is the ONLY input to the classifier:
        # there is no global-avg-pool bypass on purpose, so every bit of
        # classification gradient has to flow back through the heatmap and
        # into the spatial head.
        num = (f_bchwd * m24_for_pool).flatten(2).sum(dim=2)    # (B, 512)
        den = m24_for_pool.flatten(2).sum(dim=2).clamp(min=self._eps)  # (B, 1)
        v_att = num / den                                       # (B, 512)

        logits_cls = self.classifier(v_att)                     # (B, NUM_CLASSES)
        return logits_loc, logits_cls, m24


# ===========================================================================
# Losses
# ===========================================================================
def soft_dice_loss(probs: torch.Tensor, target: torch.Tensor,
                   eps: float = 1e-6) -> torch.Tensor:
    """probs in [0,1], target in {0,1}; both (B, 1, D, H, W). Returns scalar."""
    p = probs.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(dim=1)
    denom = p.sum(dim=1) + t.sum(dim=1)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


class FocalBCEWithLogitsLoss(nn.Module):
    """Multi-label focal BCE with optional per-class pos_weight.

    L = - pos_weight * y * (1-p)^gamma * log(p)
        - (1-y) * p^gamma * log(1-p)
    Reduces to BCEWithLogitsLoss(pos_weight=...) when gamma=0.
    """

    def __init__(self, pos_weight: Optional[torch.Tensor] = None, gamma: float = 0.0):
        super().__init__()
        self.gamma = float(gamma)
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits, target: (B, C)
        p = torch.sigmoid(logits)
        # Numerically stable log-sigmoid / log(1-sigmoid).
        log_p   = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        if self.gamma > 0.0:
            mod_pos = (1.0 - p).clamp(min=1e-8).pow(self.gamma)
            mod_neg = p.clamp(min=1e-8).pow(self.gamma)
        else:
            mod_pos = mod_neg = 1.0
        loss_pos = -target * mod_pos * log_p
        loss_neg = -(1.0 - target) * mod_neg * log_1mp
        if self.pos_weight is not None:
            loss_pos = loss_pos * self.pos_weight.view(1, -1)
        return (loss_pos + loss_neg).mean()


class JointLoss(nn.Module):
    """L = lambda_cls * cls_bce + lambda_loc * (bce_loc + dice_weight * dice)."""

    def __init__(self, loc_pos_weight: float = 30.0,
                 dice_weight: float = 1.0, bce_weight: float = 1.0,
                 cls_pos_weight: Optional[torch.Tensor] = None,
                 cls_focal_gamma: float = 0.0,
                 lambda_loc: float = 1.0, lambda_cls: float = 1.0):
        super().__init__()
        self.bce_loc = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([loc_pos_weight], dtype=torch.float32))
        self.dice_weight = float(dice_weight)
        self.bce_weight  = float(bce_weight)
        self.bce_cls = FocalBCEWithLogitsLoss(
            pos_weight=cls_pos_weight, gamma=cls_focal_gamma)
        # These are tweaked per-epoch by the trainer (warmup schedule).
        self.lambda_loc = float(lambda_loc)
        self.lambda_cls = float(lambda_cls)

    def forward(self, logits_loc: torch.Tensor, target_loc: torch.Tensor,
                logits_cls: torch.Tensor, target_cls: torch.Tensor,
                has_seg: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Move pos_weight buffers to the right device once.
        if self.bce_loc.pos_weight.device != logits_loc.device:
            self.bce_loc.pos_weight = self.bce_loc.pos_weight.to(logits_loc.device)
        # ---- localization (per-sample, masked by has_seg) ----
        # BCEWithLogitsLoss has no per-sample mask, so reduce manually.
        bce_loc_per = F.binary_cross_entropy_with_logits(
            logits_loc, target_loc,
            pos_weight=self.bce_loc.pos_weight, reduction="none"
        ).flatten(1).mean(dim=1)                                 # (B,)
        # Per-sample soft dice.
        p = torch.sigmoid(logits_loc).flatten(1)
        t = target_loc.flatten(1)
        inter = (p * t).sum(dim=1)
        denom = p.sum(dim=1) + t.sum(dim=1)
        dice_per = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)   # (B,)
        loc_per  = self.bce_weight * bce_loc_per + self.dice_weight * dice_per
        # Mask out samples without a seg GT.
        if has_seg.any():
            loc_loss = (loc_per * has_seg).sum() / has_seg.sum().clamp(min=1.0)
        else:
            loc_loss = logits_loc.new_zeros(())
        # ---- classification (over the whole batch) ----
        cls_loss = self.bce_cls(logits_cls, target_cls)
        total = self.lambda_loc * loc_loss + self.lambda_cls * cls_loss
        parts = {
            "loss_total": float(total.detach()),
            "loss_loc":   float(loc_loss.detach()),
            "loss_cls":   float(cls_loss.detach()),
            "bce_loc":    float(bce_loc_per.mean().detach()),
            "dice_loc":   float(dice_per.mean().detach()),
            "lambda_loc": self.lambda_loc,
            "lambda_cls": self.lambda_cls,
        }
        return total, parts


# ===========================================================================
# Dataset
# ===========================================================================
class JointDataset(Dataset):
    """Yields (feats, gt_seg_or_zeros, has_seg, cls_label, name).

    Two modes:
      * `require_seg=True`  (default): include only volumes with BOTH cached
        features AND a ReXGroundingCT seg file. has_seg is always 1.0.
        This matches run4/run5 behavior so direct comparisons are fair.
      * `require_seg=False`: include any volume with cached features and a
        CT-RATE label row. Volumes without a seg file contribute only to
        the classification loss (has_seg=0.0). This is the "partial
        supervision" mode that lets the classifier see ~10-100x more data.
    """

    def __init__(self, names: List[str], cls_labels: Dict[str, np.ndarray],
                 cache_dir: Path = SHARED_FEATURE_CACHE,
                 head_out_dhw: Tuple[int, int, int] = HEAD_OUT_DHW,
                 require_seg: bool = True, verbose: bool = True):
        self.cache_dir = cache_dir
        self.head_out_dhw = head_out_dhw
        self.cls_labels = cls_labels
        kept: List[Tuple[str, bool]] = []        # (name, has_seg)
        n_with_seg = 0
        for n in names:
            stem = Path(n).stem
            if not (cache_dir / f"{stem}.npz").exists():
                continue
            if n not in cls_labels:
                continue
            has_seg = (CHESTCT_SEG_DIR / n).exists()
            if require_seg and not has_seg:
                continue
            if has_seg:
                n_with_seg += 1
            kept.append((n, has_seg))
        self.items = kept
        if verbose:
            print(f"[joint-data] {len(self.items)} volumes "
                  f"(with_seg={n_with_seg}, "
                  f"require_seg={require_seg}, from {len(names)} candidates)")

    def __len__(self) -> int:
        return len(self.items)

    def _load_gt_soft(self, name: str) -> np.ndarray:
        """Read soft (D,H,W) GT from disk cache (pre-built by
        `precompute_gt_cache` at startup). Falls back to nibabel on miss."""
        return _gt_soft_from_disk_or_compute(name, self.head_out_dhw)

    def __getitem__(self, idx: int):
        name, has_seg = self.items[idx]
        stem = Path(name).stem
        with np.load(self.cache_dir / f"{stem}.npz") as nz:
            feats = nz["feats"].copy()                # (24, 24, 24, 512) fp16
        x = torch.from_numpy(feats).float()
        if has_seg:
            y_seg = torch.from_numpy(self._load_gt_soft(name))[None]   # (1, D, H, W)
        else:
            y_seg = torch.zeros((1,) + self.head_out_dhw, dtype=torch.float32)
        y_cls = torch.from_numpy(self.cls_labels[name].astype(np.float32))   # (NUM_CLASSES,)
        return x, y_seg, torch.tensor(float(has_seg)), y_cls, name


# ===========================================================================
# Metrics
# ===========================================================================
def _voxel_metrics(prob_dhw: np.ndarray, gt_dhw: np.ndarray,
                   thr_grid: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
                   ) -> Dict[str, float]:
    """Voxel-level scores at head resolution (48^3): Dice / IoU / AUC."""
    p = prob_dhw.ravel()
    g = (gt_dhw > 0.5).astype(np.uint8).ravel()
    if g.sum() == 0:
        return {"dice": float("nan"), "iou": float("nan"),
                "auc": float("nan"), "best_thr": float("nan")}
    pos = g == 1
    n_pos = int(pos.sum()); n_neg = int((~pos).sum())
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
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


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney AUROC on 1-D arrays. Returns NaN if degenerate."""
    y_true = y_true.astype(np.uint8)
    n_pos = int(y_true.sum()); n_neg = int((1 - y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos = y_true == 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _binary_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision (area under PR curve), 1-D. NaN if no positives."""
    y_true = y_true.astype(np.uint8)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt)
    fp = np.cumsum(1 - yt)
    precision = tp / np.maximum(tp + fp, 1)
    recall    = tp / yt.sum()
    # AP = sum_k (recall_k - recall_{k-1}) * precision_k
    prev_r = 0.0
    ap = 0.0
    for r, pr in zip(recall, precision):
        ap += (r - prev_r) * pr
        prev_r = r
    return float(ap)


def _classification_metrics(y_true: np.ndarray, y_score: np.ndarray
                            ) -> Dict[str, float]:
    """y_true, y_score: (N, C) multi-label. Returns macro/per-class AUROC/AP."""
    per_auroc = [_binary_auroc(y_true[:, c], y_score[:, c]) for c in range(y_true.shape[1])]
    per_ap    = [_binary_ap(y_true[:, c], y_score[:, c])    for c in range(y_true.shape[1])]
    macro_auroc = float(np.nanmean(per_auroc)) if len(per_auroc) else float("nan")
    macro_ap    = float(np.nanmean(per_ap))    if len(per_ap)    else float("nan")
    return {
        "macro_auroc": macro_auroc,
        "macro_ap":    macro_ap,
        "per_class_auroc": [float(x) for x in per_auroc],
        "per_class_ap":    [float(x) for x in per_ap],
    }


def _stratified_voxel_stats(per_vol_voxel: List[Dict[str, float]],
                            y_true_cls: np.ndarray, y_score_cls: np.ndarray,
                            thr: float = 0.5) -> Dict[str, float]:
    """Group per-volume voxel_auc by classifier correctness at thr=0.5.

    A volume is classified "correctly" if argmax of its true positive set
    is also predicted positive (loose proxy on multi-label). We report
    mean voxel_auc within four buckets:
        any_TP : at least one true class predicted >= thr
        all_TN : no true class, and no class predicted >= thr
        any_FP : a non-true class predicted >= thr
        any_FN : a true class predicted < thr
    """
    buckets: Dict[str, List[float]] = {"any_TP": [], "all_TN": [],
                                       "any_FP": [], "any_FN": []}
    for i, m in enumerate(per_vol_voxel):
        if math.isnan(m["auc"]):
            continue
        yt = y_true_cls[i]; ys = y_score_cls[i]
        pred = (ys >= thr).astype(np.uint8)
        pos_idx = np.where(yt > 0.5)[0]
        if pos_idx.size == 0:
            if pred.sum() == 0:
                buckets["all_TN"].append(m["auc"])
            else:
                buckets["any_FP"].append(m["auc"])
        else:
            if pred[pos_idx].sum() > 0:
                buckets["any_TP"].append(m["auc"])
            if pred[pos_idx].sum() < pos_idx.size:
                buckets["any_FN"].append(m["auc"])
            # FP among non-true classes:
            non_idx = np.where(yt < 0.5)[0]
            if non_idx.size > 0 and pred[non_idx].sum() > 0:
                buckets["any_FP"].append(m["auc"])
    return {f"voxel_auc/{k}": (float(np.mean(v)) if v else float("nan"))
            for k, v in buckets.items()}


# ===========================================================================
# Train / eval loops
# ===========================================================================
def _phase_schedule(epoch: int, total: int, warmup: int,
                    lambda_loc_target: float, lambda_cls_target: float,
                    detach_release: int
                    ) -> Tuple[float, float, bool]:
    """Returns (lambda_loc, lambda_cls, detach_mask_for_cls) for this epoch.

    Phase 1 (epoch < warmup):
        lambda_cls = 0      -> classifier is still updated by its own grad
                               for monitoring, but contributes nothing to
                               the loss; we instead force lambda_cls=0 so
                               only the localizer trains.
        detach     = True   -> classifier input does NOT propagate into the
                               spatial head.
    Phase 2 (warmup <= epoch < detach_release):
        lambda_cls ramps linearly from 0 to target across (detach_release - warmup) epochs.
        detach     = True   -> still don't let classifier yank the localizer yet.
    Phase 3 (epoch >= detach_release):
        lambda_cls = target
        detach     = False  -> full joint training.
    """
    if epoch < warmup:
        return lambda_loc_target, 0.0, True
    if epoch < detach_release:
        span = max(1, detach_release - warmup)
        frac = (epoch - warmup + 1) / span
        return lambda_loc_target, lambda_cls_target * float(frac), True
    return lambda_loc_target, lambda_cls_target, False


def train_one_epoch(model: JointModel, loader: DataLoader,
                    opt: torch.optim.Optimizer, loss_fn: JointLoss,
                    device: torch.device, epoch: int,
                    mask_dropout_p: float = 0.0) -> Dict[str, float]:
    model.train()
    model.mask_dropout_p = mask_dropout_p
    running = {"loss": 0.0, "loc": 0.0, "cls": 0.0, "n": 0}
    pbar = tqdm(loader, desc=f"train ep{epoch}", dynamic_ncols=True)
    for x, y_seg, has_seg, y_cls, _names in pbar:
        x       = x.to(device, non_blocking=True)
        y_seg   = y_seg.to(device, non_blocking=True)
        has_seg = has_seg.to(device, non_blocking=True)
        y_cls   = y_cls.to(device, non_blocking=True)
        logits_loc, logits_cls, _m24 = model(x)
        loss, parts = loss_fn(logits_loc, y_seg, logits_cls, y_cls, has_seg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        bs = x.shape[0]
        running["loss"] += parts["loss_total"] * bs
        running["loc"]  += parts["loss_loc"]   * bs
        running["cls"]  += parts["loss_cls"]   * bs
        running["n"]    += bs
        pbar.set_postfix(L=f"{parts['loss_total']:.3f}",
                         Lloc=f"{parts['loss_loc']:.3f}",
                         Lcls=f"{parts['loss_cls']:.3f}")
    n = max(running["n"], 1)
    return {"loss": running["loss"] / n,
            "loss_loc": running["loc"] / n,
            "loss_cls": running["cls"] / n}


@torch.no_grad()
def evaluate(model: JointModel, loader: DataLoader, loss_fn: JointLoss,
             device: torch.device
             ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray,
                        np.ndarray, np.ndarray, List[str]]:
    """Returns:
        log:                aggregate metrics (loss + voxel + classification)
        y_true_loc:         (N, 1)  volume-level any-lesion ground truth
        y_score_loc:        (N, 1)  volume-level any-lesion model score (max prob)
        y_true_cls:         (N, C)  multi-hot CT-RATE labels
        y_score_cls:        (N, C)  per-class sigmoid scores
        names:              (N,)    volume filenames
    """
    model.eval()
    model.mask_dropout_p = 0.0
    losses, loc_losses, cls_losses = [], [], []
    per_vol_metrics: List[Dict[str, float]] = []
    y_true_vol: List[int] = []
    y_score_vol: List[float] = []
    y_true_cls: List[np.ndarray] = []
    y_score_cls: List[np.ndarray] = []
    names_all: List[str] = []
    for x, y_seg, has_seg, y_cls, names in tqdm(loader, desc="val", dynamic_ncols=True):
        x       = x.to(device, non_blocking=True)
        y_seg   = y_seg.to(device, non_blocking=True)
        has_seg = has_seg.to(device, non_blocking=True)
        y_cls   = y_cls.to(device, non_blocking=True)
        logits_loc, logits_cls, _m24 = model(x)
        loss, parts = loss_fn(logits_loc, y_seg, logits_cls, y_cls, has_seg)
        losses.append(parts["loss_total"])
        loc_losses.append(parts["loss_loc"])
        cls_losses.append(parts["loss_cls"])
        probs_loc = torch.sigmoid(logits_loc).cpu().numpy()        # (B, 1, 48, 48, 48)
        probs_cls = torch.sigmoid(logits_cls).cpu().numpy()        # (B, C)
        seg_np    = y_seg.cpu().numpy()
        hs_np     = has_seg.cpu().numpy()
        ycls_np   = y_cls.cpu().numpy()
        for b in range(probs_loc.shape[0]):
            if hs_np[b] > 0.5:
                m = _voxel_metrics(probs_loc[b, 0], seg_np[b, 0])
            else:
                m = {"dice": float("nan"), "iou": float("nan"),
                     "auc":  float("nan"), "best_thr": float("nan")}
            per_vol_metrics.append(m)
            y_score_vol.append(float(probs_loc[b, 0].max()))
            y_true_vol.append(int(hs_np[b] > 0.5 and (seg_np[b, 0] > 0.5).any()))
            y_true_cls.append(ycls_np[b])
            y_score_cls.append(probs_cls[b])
            names_all.append(names[b])

    y_true_cls_a = np.stack(y_true_cls, axis=0) if y_true_cls else np.zeros((0, NUM_CLASSES))
    y_score_cls_a = np.stack(y_score_cls, axis=0) if y_score_cls else np.zeros((0, NUM_CLASSES))
    cls_m = _classification_metrics(y_true_cls_a, y_score_cls_a)
    strat = _stratified_voxel_stats(per_vol_metrics, y_true_cls_a, y_score_cls_a)

    def _agg(key):
        v = [m[key] for m in per_vol_metrics if not math.isnan(m[key])]
        return float(sum(v) / len(v)) if v else float("nan")

    out = {
        "loss":           float(np.mean(losses)) if losses else float("nan"),
        "loss_loc":       float(np.mean(loc_losses)) if loc_losses else float("nan"),
        "loss_cls":       float(np.mean(cls_losses)) if cls_losses else float("nan"),
        "voxel_dice":     _agg("dice"),
        "voxel_iou":      _agg("iou"),
        "voxel_auc":      _agg("auc"),
        "cls_macro_auroc": cls_m["macro_auroc"],
        "cls_macro_ap":    cls_m["macro_ap"],
        "n_with_gt":  int(sum(1 for m in per_vol_metrics if not math.isnan(m["dice"]))),
        "n_volumes":  int(len(per_vol_metrics)),
        **strat,
        "_per_class_auroc": cls_m["per_class_auroc"],
        "_per_class_ap":    cls_m["per_class_ap"],
    }
    return (out,
            np.array(y_true_vol)[:, None], np.array(y_score_vol)[:, None],
            y_true_cls_a, y_score_cls_a, names_all)


# ===========================================================================
# Splits / probe selection (mirrors run5/3dvit4.py)
# ===========================================================================
def _patient_id(name: str) -> str:
    stem = name.replace(".nii.gz", "").replace(".nii", "")
    bits = stem.split("_")
    return "_".join(bits[:2]) if len(bits) >= 2 else stem


def split_val_into_val_test(val_names: List[str], seed: int = 42,
                            test_frac: float = 0.5) -> Tuple[List[str], List[str]]:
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
    out = []
    for n in names:
        stem = Path(n).stem
        if not (SHARED_FEATURE_CACHE / f"{stem}.npz").exists():
            continue
        if not (CHESTCT_SEG_DIR / n).exists():
            continue
        out.append(n)
    return out


def _compute_cls_pos_weight(names: List[str], cls_labels: Dict[str, np.ndarray],
                            cap: float = 50.0) -> torch.Tensor:
    """pos_weight[c] = (N - n_pos[c]) / max(n_pos[c], 1), capped at `cap`."""
    Y = np.stack([cls_labels[n] for n in names if n in cls_labels], axis=0)
    n_pos = Y.sum(axis=0)
    N = Y.shape[0]
    pw = (N - n_pos) / np.maximum(n_pos, 1.0)
    pw = np.clip(pw, 1.0, cap)
    return torch.tensor(pw, dtype=torch.float32)


def _build_probes(names: List[str]) -> List[_Probe]:
    """Build _Probe records (features + viz volume + GT) for the given names."""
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
        y = labels.get(n, np.zeros(NUM_CLASSES, dtype=np.float32))
        pos = np.where(y > 0.5)[0]
        target = int(pos[0]) if pos.size else 0
        label_str = ",".join(CATEGORIES[k] for k in pos.tolist()) if pos.size else "(none)"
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


def _saliency_for_probes(model: JointModel, probes: List[_Probe],
                         device: torch.device
                         ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Returns (list of (48,48,48) probs, (N, NUM_CLASSES) per-class probs)."""
    model.eval()
    feats = torch.stack([p.feats for p in probes], dim=0).to(device)
    with torch.no_grad():
        logits_loc, logits_cls, _ = model(feats)
        probs_loc = torch.sigmoid(logits_loc).cpu().numpy()
        probs_cls = torch.sigmoid(logits_cls).cpu().numpy()
    sals = [probs_loc[i, 0] for i in range(len(probes))]
    return sals, probs_cls


# ---- display-only CT preview (verbatim from run5/3dvit4.py) ----
def _preview_volume_display(name: str,
                            target_dhw: Tuple[int, int, int] = VIZ_DHW
                            ) -> np.ndarray:
    vol = load_ct_volume(name)
    lo, hi = np.percentile(vol, [1.0, 99.0])
    if hi - lo < 1e-6:
        unit = np.zeros_like(vol, dtype=np.float32)
    else:
        unit = np.clip((vol - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    unit = _ctclip_crop_pad(unit, fill=0.0)
    unit = np.transpose(unit, (2, 0, 1))
    t = torch.from_numpy(unit)[None, None]
    t = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    out = t[0, 0].numpy().astype(np.float32)
    return out * 2.0 - 1.0


# ---- per-epoch saliency strip (verbatim from run5/3dvit4.py) ----
def _render_epoch_strip(probe: _Probe,
                        sal_by_epoch: Dict[int, np.ndarray],
                        out_path: Path,
                        val_dice_by_epoch: Optional[Dict[int, float]] = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    epochs = sorted(sal_by_epoch.keys())
    n = len(epochs)
    vol = probe.viz_volume
    gt = probe.gt_mask
    if gt is not None and gt.any():
        z_idxs = _pick_axial_slices(gt, np.zeros_like(vol, dtype=np.float32), n=3)
    else:
        first_sal = _upsample_to_volume(sal_by_epoch[epochs[0]], vol.shape)
        first_sal = _gaussian_smooth_3d(_normalise01(first_sal), sigma=2.0)
        z_idxs = _pick_axial_slices(None, first_sal, n=3)
    while len(z_idxs) < 3:
        z_idxs.append(z_idxs[-1])
    fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 3.2 * 3), squeeze=False)
    cmap_name = "turbo"
    for ci, e in enumerate(epochs):
        sal_full = _upsample_to_volume(sal_by_epoch[e], vol.shape)
        sal_full = _gaussian_smooth_3d(sal_full, sigma=2.0)
        sal_full = _normalise01(sal_full)
        for ri, z in enumerate(z_idxs):
            ax = axes[ri][ci]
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


# ===========================================================================
# Driver
# ===========================================================================
def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    # Respect a pre-existing CUDA_VISIBLE_DEVICES (set by the user's shell, e.g.
    # `CUDA_VISIBLE_DEVICES=1 python ...`). Only if the env var is NOT set do we
    # honour --gpu, and even then we set it via assignment (not setdefault) and
    # warn if torch.cuda was already initialised, in which case the assignment
    # cannot move the process onto a different physical GPU.
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        if torch.cuda.is_initialized():
            print(f"[env] WARNING: torch.cuda was already initialised before "
                  f"CUDA_VISIBLE_DEVICES could be set. The process may still "
                  f"end up on GPU 0. Prefer prefixing the command with "
                  f"`CUDA_VISIBLE_DEVICES={args.gpu}` instead of --gpu.",
                  flush=True)
    if torch.cuda.is_available():
        device = torch.device("cuda:0")     # always 0 within CUDA_VISIBLE_DEVICES
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu"); gpu_name = "cpu"
    print(f"[env] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}  "
          f"device={device} ({gpu_name})", flush=True)
    print(f"[env] feature cache = {SHARED_FEATURE_CACHE}")
    print(f"[env] seg dir       = {CHESTCT_SEG_DIR}")

    run_dir = Path(args.out_dir) if args.out_dir else RUN_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    training_out = run_dir / "training"
    test_out     = run_dir / "test"

    # ---- splits ----------------------------------------------------------
    split = get_rex80_split()
    tr_names = split["train"]
    val_pool = split["val"]
    va_names, te_names = split_val_into_val_test(val_pool, seed=args.seed,
                                                 test_frac=args.test_frac)
    if args.max_train is not None: tr_names = tr_names[: args.max_train]
    if args.max_val   is not None: va_names = va_names[: args.max_val]
    if args.max_test  is not None: te_names = te_names[: args.max_test]
    tr_pats = {_patient_id(n) for n in tr_names}
    va_pats = {_patient_id(n) for n in va_names}
    te_pats = {_patient_id(n) for n in te_names}
    assert tr_pats.isdisjoint(va_pats), "patient leakage train<->val"
    assert tr_pats.isdisjoint(te_pats), "patient leakage train<->test"
    assert va_pats.isdisjoint(te_pats), "patient leakage val<->test"

    cls_labels = _load_ctrate_labels()

    tr_ds = JointDataset(tr_names, cls_labels,
                         require_seg=not args.cls_all_features, verbose=False)
    va_ds = JointDataset(va_names, cls_labels,
                         require_seg=not args.cls_all_features, verbose=False)
    te_eligible = _eligible_names(te_names)
    print(f"[data] patient-grouped split  (no leakage):")
    print(f"        train  volumes = {len(tr_ds):4d}   (patients={len(tr_pats)})")
    print(f"        val    volumes = {len(va_ds):4d}   (patients={len(va_pats)})  [early-stopping]")
    print(f"        test   eligible = {len(te_eligible):4d}   (patients={len(te_pats)})  [final figures only]")
    if len(tr_ds) == 0 and not args.no_train:
        raise SystemExit("No training volumes available.")

    # One-time precompute of downsampled GT masks to disk. Workers afterwards
    # only read tiny .npz files -- no nibabel, no leak.
    seg_names = sorted({n for n, has in tr_ds.items if has} |
                       {n for n, has in va_ds.items if has})
    precompute_gt_cache(seg_names)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.workers, pin_memory=(device.type == "cuda"),
                           persistent_workers=(args.workers > 0))
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers, pin_memory=(device.type == "cuda"),
                           persistent_workers=(args.workers > 0))

    # ---- model -----------------------------------------------------------
    head = SpatialHead()
    clf  = ClassifierHead(in_dim=EMBED_DIM, hidden=args.cls_hidden,
                          n_classes=NUM_CLASSES, dropout=args.cls_dropout)
    model = JointModel(head=head, classifier=clf).to(device)
    n_head = sum(p.numel() for p in head.parameters() if p.requires_grad)
    n_clf  = sum(p.numel() for p in clf.parameters()  if p.requires_grad)
    print(f"[model] SpatialHead = {n_head/1e6:.2f}M  ClassifierHead = {n_clf/1e6:.2f}M  "
          f"(CT-CLIP backbone frozen / not loaded)")

    # ---- losses ----------------------------------------------------------
    cls_pos_weight = _compute_cls_pos_weight(
        [n for n, _ in tr_ds.items], cls_labels, cap=args.cls_pos_weight_cap)
    print(f"[loss] cls_pos_weight  min={cls_pos_weight.min().item():.2f}  "
          f"max={cls_pos_weight.max().item():.2f}  mean={cls_pos_weight.mean().item():.2f}")
    loss_fn = JointLoss(
        loc_pos_weight=args.pos_weight,
        dice_weight=args.dice_weight,
        bce_weight=args.bce_weight,
        cls_pos_weight=cls_pos_weight,
        cls_focal_gamma=args.cls_focal_gamma,
        lambda_loc=args.lambda_loc,
        lambda_cls=args.lambda_cls,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # ---- resume ----------------------------------------------------------
    start_epoch = 0
    best_score = -1.0
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location=device)
        head.load_state_dict(ck["head"])
        if "classifier" in ck:
            try:
                clf.load_state_dict(ck["classifier"])
                print("[ckpt] loaded classifier weights")
            except Exception as e:
                print(f"[ckpt] classifier load failed ({e}); re-initialised")
        else:
            print("[ckpt] no classifier in checkpoint (older format); re-initialised")
        if "optimizer" in ck and not args.no_train:
            try:
                opt.load_state_dict(ck["optimizer"])
            except Exception as e:
                print(f"[ckpt] optimizer load failed ({e}); starting fresh")
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_score = float(ck.get("best_score", ck.get("best_dice", -1.0)))
        print(f"[ckpt] loaded {args.checkpoint} (epoch={start_epoch-1}, best_score={best_score:.3f})")

    # ---- training-time XAI probes ----------------------------------------
    history: List[Dict[str, float]] = []
    snapshot_probes: List[_Probe] = []
    snap_epochs: List[int] = []
    sals_by_probe: Dict[str, Dict[int, np.ndarray]] = {}
    val_dice_by_epoch: Dict[int, float] = {}
    if not args.no_train and args.num_train_probes > 0:
        tr_eligible = _eligible_names(tr_names)
        picks: List[str] = []
        if args.train_image_names:
            forced = [s.strip() if s.strip().endswith(".nii.gz") else s.strip() + ".nii.gz"
                      for s in args.train_image_names.split(",") if s.strip()]
            picks = [n for n in forced if n in tr_eligible][: args.num_train_probes]
        if len(picks) < args.num_train_probes:
            rng = random.Random(args.seed)
            pool = [n for n in tr_eligible if n not in picks]
            rng.shuffle(pool)
            picks.extend(pool[: args.num_train_probes - len(picks)])
        print(f"[train-xai] selected {len(picks)} TRAINING probes:")
        for n in picks:
            print(f"             {n}")
        snapshot_probes = _build_probes(picks)
        sals_by_probe = {p.name: {} for p in snapshot_probes}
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
            # Phase schedule: warmup loc only, ramp cls, then full joint.
            lam_loc, lam_cls, detach_mask = _phase_schedule(
                epoch, args.epochs, args.cls_warmup_epochs,
                args.lambda_loc, args.lambda_cls, args.detach_release_epoch)
            loss_fn.lambda_loc = lam_loc
            loss_fn.lambda_cls = lam_cls
            model.detach_mask_for_cls = detach_mask
            print(f"[phase] epoch {epoch:02d}  lambda_loc={lam_loc:.2f}  "
                  f"lambda_cls={lam_cls:.2f}  detach_mask={detach_mask}  "
                  f"mask_dropout={args.mask_dropout_p:.2f}")
            tr_log = train_one_epoch(model, tr_loader, opt, loss_fn, device, epoch,
                                     mask_dropout_p=args.mask_dropout_p)
            va_log, _, _, _, _, _ = evaluate(model, va_loader, loss_fn, device)
            rec = {"epoch": epoch,
                   "phase": {"lambda_loc": lam_loc, "lambda_cls": lam_cls,
                             "detach_mask": detach_mask,
                             "mask_dropout_p": args.mask_dropout_p},
                   **{f"train/{k}": v for k, v in tr_log.items()},
                   **{f"val/{k}":   v for k, v in va_log.items()
                      if not k.startswith("_")}}
            history.append(rec)
            val_dice_by_epoch[epoch] = va_log["voxel_dice"]
            print(f"[ep {epoch:02d}]  train L {tr_log['loss']:.3f}  |  "
                  f"val L {va_log['loss']:.3f}  "
                  f"vox_dice {va_log['voxel_dice']:.3f}  "
                  f"vox_auc {va_log['voxel_auc']:.3f}  "
                  f"cls_AUROC {va_log['cls_macro_auroc']:.3f}  "
                  f"cls_AP {va_log['cls_macro_ap']:.3f}",
                  flush=True)
            torch.save({"head": head.state_dict(),
                        "classifier": clf.state_dict(),
                        "optimizer": opt.state_dict(),
                        "epoch": epoch,
                        "best_score": best_score,
                        "args": vars(args),
                        "version": 2}, ckpt_dir / "last.pt")
            # Composite best-score: 0.5 * voxel_auc + 0.5 * cls_macro_auroc.
            v_auc = va_log["voxel_auc"]; c_auc = va_log["cls_macro_auroc"]
            if math.isnan(v_auc) and math.isnan(c_auc):
                cur_score = float("nan")
            elif math.isnan(v_auc):
                cur_score = c_auc
            elif math.isnan(c_auc):
                cur_score = v_auc
            else:
                cur_score = 0.5 * v_auc + 0.5 * c_auc
            if not math.isnan(cur_score) and cur_score > best_score:
                best_score = cur_score
                torch.save({"head": head.state_dict(),
                            "classifier": clf.state_dict(),
                            "optimizer": opt.state_dict(),
                            "epoch": epoch,
                            "best_score": best_score,
                            "args": vars(args),
                            "version": 2}, ckpt_dir / "best.pt")
                print(f"  [ckpt] new best (score={best_score:.3f}) -> best.pt")
            if snapshot_probes and epoch in snap_epochs:
                try:
                    sals, _ = _saliency_for_probes(model, snapshot_probes, device)
                    for p, s in zip(snapshot_probes, sals):
                        sals_by_probe[p.name][epoch] = s
                    print(f"  [snap] cached saliency for epoch {epoch:02d}  "
                          f"({len(snapshot_probes)} probes)")
                except Exception as e:
                    print(f"  [snap] failed: {type(e).__name__}: {e}")
        print(f"[train] done in {(time.time()-t0)/60:.1f} min. best score = {best_score:.3f}")
        best_path = ckpt_dir / "best.pt"
        if best_path.exists():
            ck = torch.load(best_path, map_location=device)
            head.load_state_dict(ck["head"])
            if "classifier" in ck:
                clf.load_state_dict(ck["classifier"])
            sc = ck.get("best_score", ck.get("best_dice"))
            sc_str = f"{sc:.3f}" if isinstance(sc, (int, float)) else str(sc)
            print(f"[ckpt] reloaded best.pt for final eval (epoch={ck.get('epoch')}, "
                  f"best_score={sc_str})")

    # ---- final val eval --------------------------------------------------
    (va_log, y_true_loc, y_score_loc,
     y_true_cls, y_score_cls, names) = evaluate(model, va_loader, loss_fn, device)
    print(f"[final-val] loss={va_log['loss']:.3f}  "
          f"vox_dice={va_log['voxel_dice']:.3f}  vox_auc={va_log['voxel_auc']:.3f}  "
          f"cls_AUROC={va_log['cls_macro_auroc']:.3f}  cls_AP={va_log['cls_macro_ap']:.3f}  "
          f"(n={va_log['n_volumes']}, with_gt={va_log['n_with_gt']})")

    np.savez_compressed(run_dir / f"scores_{args.val_source}.npz",
                        y_true=y_true_loc, y_score=y_score_loc,
                        y_true_cls=y_true_cls, y_score_cls=y_score_cls,
                        names=np.array(names),
                        categories=np.array(CATEGORIES))
    per_class_dump = {
        c: {"auroc": va_log["_per_class_auroc"][i],
            "ap":    va_log["_per_class_ap"][i]}
        for i, c in enumerate(CATEGORIES)
    }
    with open(run_dir / f"metrics_{args.val_source}.json", "w") as f:
        json.dump({
            "args": vars(args),
            "metrics_val": {k: v for k, v in va_log.items() if not k.startswith("_")},
            "metrics_val_per_class": per_class_dump,
            "splits": {"n_train": len(tr_ds), "n_val": len(va_ds),
                       "n_test_eligible": len(te_eligible),
                       "train_image_probes": [p.name for p in snapshot_probes],
                       "snapshot_epochs": snap_epochs},
            "categories": CATEGORIES,
            "head_out_dhw": list(HEAD_OUT_DHW),
            "history": history,
        }, f, indent=2)
    print(f"[results] saved -> {run_dir / f'metrics_{args.val_source}.json'}")

    # ---- training/ figures ----------------------------------------------
    if snapshot_probes:
        for p in snapshot_probes:
            stem = Path(p.name).stem
            sal_dict = sals_by_probe.get(p.name, {})
            if not sal_dict:
                continue
            out_path = training_out / stem / "epochs.png"
            _render_epoch_strip(p, sal_dict, out_path,
                                val_dice_by_epoch=val_dice_by_epoch)
            for e, sal in sal_dict.items():
                np.save(training_out / stem / f"epoch_{e:02d}.npy",
                        sal.astype(np.float32))
            print(f"[training-xai] {stem} -> {out_path}")

    # ---- test/ figures ---------------------------------------------------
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
            test_out.mkdir(parents=True, exist_ok=True)
            sals, probs_cls = _saliency_for_probes(model, test_probes, device)
            metric_keys = ["pointing_game", "iou", "dice", "auc", "inside_outside_ratio"]
            csv_path = test_out / "metrics_summary.csv"
            cls_csv  = test_out / "classification_summary.csv"
            with open(csv_path, "w") as f_loc, open(cls_csv, "w") as f_cls:
                f_loc.write("image,target_class,P_present," + ",".join(metric_keys) + "\n")
                f_cls.write("image,top1_class,top1_p,top3,positive_classes,top1_hit\n")
                for probe, sal, p_cls in zip(test_probes, sals, probs_cls):
                    stem = Path(probe.name).stem
                    per_image_dir = test_out / stem
                    per_image_dir.mkdir(parents=True, exist_ok=True)
                    score = float(sal.max())
                    # Classifier predictions for this probe.
                    order = np.argsort(-p_cls)
                    top1 = int(order[0])
                    top3 = [(CATEGORIES[int(k)], float(p_cls[int(k)])) for k in order[:3]]
                    true_pos = [CATEGORIES[i] for i in
                                np.where(probe.label > 0.5)[0].tolist()]
                    top1_hit = int(CATEGORIES[top1] in true_pos)
                    # Surface the classifier's prediction in the figure header.
                    method_label = (
                        f"Spatial head + classifier (held-out TEST)   "
                        f"cls top1: {CATEGORIES[top1]}  p={float(p_cls[top1]):.2f}"
                        f"{'  [HIT]' if top1_hit else '  [miss]'}"
                    )
                    m = _render_single_image(per_image_dir / "final.png",
                                             method_label, probe, sal, score)
                    np.save(per_image_dir / "sal.npy", sal.astype(np.float32))
                    preds_dump = {
                        "name": probe.name,
                        "per_class": {CATEGORIES[i]: float(p_cls[i])
                                      for i in range(NUM_CLASSES)},
                        "top1": {"class": CATEGORIES[top1],
                                 "p": float(p_cls[top1]),
                                 "hit": bool(top1_hit)},
                        "top3": [{"class": c, "p": p} for c, p in top3],
                        "true_positive_classes": true_pos,
                    }
                    with open(per_image_dir / "preds.json", "w") as fp:
                        json.dump(preds_dump, fp, indent=2)
                    print(f"        {probe.name}  ->  {per_image_dir / 'final.png'}  "
                          f"top1={CATEGORIES[top1]} ({float(p_cls[top1]):.2f}) "
                          f"{'HIT' if top1_hit else 'miss'}")
                    row = [probe.name, CATEGORIES[probe.target_class], f"{score:.4f}"]
                    row += [f"{m[k]:.4f}" for k in metric_keys]
                    f_loc.write(",".join(row) + "\n")
                    pos_str = "|".join(true_pos) or "(none)"
                    top3_str = "|".join(f"{c}:{p:.2f}" for c, p in top3)
                    f_cls.write(
                        f"{probe.name},{CATEGORIES[top1]},{float(p_cls[top1]):.4f},"
                        f"{top3_str},{pos_str},{top1_hit}\n")
            print(f"[test-xai] localization metrics -> {csv_path}")
            print(f"[test-xai] classification preds -> {cls_csv}")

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
    # localization loss
    p.add_argument("--pos-weight",   type=float, default=30.0,
                   help="BCE pos_weight for the (sparse) lesion voxels.")
    p.add_argument("--bce-weight",   type=float, default=1.0)
    p.add_argument("--dice-weight",  type=float, default=1.0)
    p.add_argument("--lambda-loc",   type=float, default=1.0)
    # classification loss
    p.add_argument("--lambda-cls",         type=float, default=1.0)
    p.add_argument("--cls-pos-weight-cap", type=float, default=50.0,
                   help="Cap per-class BCE pos_weight at this value.")
    p.add_argument("--cls-focal-gamma",    type=float, default=0.0,
                   help="Focal-loss gamma for classification BCE (0 = plain BCE).")
    p.add_argument("--cls-hidden",         type=int,   default=512)
    p.add_argument("--cls-dropout",        type=float, default=0.3)
    # joint-training schedule
    p.add_argument("--cls-warmup-epochs",     type=int, default=2,
                   help="Train localizer only for this many epochs (lambda_cls=0).")
    p.add_argument("--detach-release-epoch",  type=int, default=4,
                   help="From this epoch on, classifier gradients flow into the head.")
    p.add_argument("--mask-dropout-p",        type=float, default=0.0,
                   help="Prob of replacing the attention mask with 1's per sample. "
                        "Default 0.0 -- we WANT the classifier to depend on the heatmap.")
    # data
    p.add_argument("--val-source",   type=str,   default="rex80", choices=["rex80"])
    p.add_argument("--gpu",          type=int,   default=1)
    p.add_argument("--max-train",    type=int,   default=None)
    p.add_argument("--max-val",      type=int,   default=None)
    p.add_argument("--max-test",     type=int,   default=None)
    p.add_argument("--test-frac",    type=float, default=0.5)
    p.add_argument("--cls-all-features", action="store_true",
                   help="Partial-supervision mode: include volumes without seg "
                        "files in the joint dataset (they contribute only to cls).")
    # control
    p.add_argument("--checkpoint",   type=str,   default="")
    p.add_argument("--no-train",     action="store_true")
    p.add_argument("--no-xai",       action="store_true")
    # XAI probes
    p.add_argument("--num-train-probes",   type=int, default=2)
    p.add_argument("--num-test-probes",    type=int, default=5)
    p.add_argument("--num-snapshots",      type=int, default=5)
    p.add_argument("--snapshot-every",     type=int, default=0)
    p.add_argument("--train-image-names",  type=str, default="")
    p.add_argument("--test-image-names",   type=str, default="")
    p.add_argument("--out-dir",            type=str, default="")
    p.add_argument("--smoke-test",         action="store_true")

    args = p.parse_args()
    if args.smoke_test:
        args.epochs = 3
        args.batch_size = 2
        args.workers = 0
        args.max_train = 4
        args.max_val = 2
        args.max_test = 2
        args.num_train_probes = 2
        args.num_test_probes = 2
        args.num_snapshots = 2
        args.cls_warmup_epochs = 1
        args.detach_release_epoch = 2
    if args.no_train and not args.checkpoint:
        raise SystemExit("--no-train requires --checkpoint to load weights.")
    if args.detach_release_epoch < args.cls_warmup_epochs:
        raise SystemExit("--detach-release-epoch must be >= --cls-warmup-epochs.")
    return args


if __name__ == "__main__":
    run(parse_args())
