"""
3dvit9.py  (run10: MaskCLIP-style text-conditioned head on CT-CLIP features)
============================================================================

Follow-up to `run9(class-specific3)/3dvit8.py`. Run9's tiny class-attention
head (random per-class queries) still underperformed run7's larger conv head
because the random queries have no prior knowledge of what each CT-RATE class
*means*. The CT-CLIP encoder, however, was trained CONTRASTIVELY with the
BiomedVLP-CXR-BERT text encoder in a shared 512-d latent space, so every
class name has a meaningful "anchor" vector in that space -- we just never
asked for it.

This run replaces the random class queries with the CT-CLIP TEXT EMBEDDINGS
of the 18 CT-RATE class names, following the MaskCLIP / CLIP-Seg recipe:

  1. Tokenize prompts like "an axial chest CT showing cardiomegaly" with
     CT-CLIP's BertTokenizer.
  2. Run them through CT-CLIP's frozen text transformer -> CLS token (768).
  3. Project to the shared latent with CT-CLIP's `to_text_latent` Linear
     (768 -> 512) and L2-normalize. Result: a frozen (18, 512) matrix
     `text_latents` -- one anchor per class in CT-CLIP's joint space.
  4. For the vision side, CT-CLIP's `to_visual_latent` Linear has shape
     (512, 294912) and is normally applied to the flattened
     mean-over-time tokens. We RESHAPE its weight to (512, 24, 24, 512)
     so it can be applied as a PER-SPATIAL-POSITION value projection
     `v[b, t, h, w, l] = sum_d W[l, h, w, d] * feats[b, t, h, w, d]`
     -- mathematically identical to the pooled projection when averaged
     over (t, h, w), but exposing per-voxel class signal. This is exactly
     the MaskCLIP "drop the final pooling, keep value embeddings" trick.
  5. Per-voxel logits = cos_sim(text_latents[c], v[b, t, h, w]) * temp + bias[c].
  6. A small shared 1-channel decoder upsamples 24^3 -> 96^3 (identical
     structure to run9 so checkpoints can interoperate).

Three head modes (`--head-mode`):
  - `zero_shot`     : text_latents + vis_proj_w both frozen. Only the
                      per-class bias, log_temp, and upsampler train.
                      Smallest model (~3 K core params + upsampler).
  - `finetune_proj` : adds a zero-init residual Linear(512, 512) on top
                      of the per-position value embedding so the model
                      can correct CT-CLIP's space slightly without
                      destroying it.
  - `finetune_full` : text_latents and vis_proj_w become trainable
                      parameters (cosine-init from CT-CLIP). Risk of
                      forgetting; use only with very low LR.

Inherited from run9 (unchanged)
-------------------------------
- 96^3 per-class head output + `seg_cache_48_per_class` GT.
- 18 CT-RATE classes via `_v2.CATEGORIES`. 6 cardiac/mediastinal classes
  remain unsupervised (ReXGroundingCT has no GT for them) -- their AUC/PG
  stay `n/a`.
- `load_finding_mapping` case-fix.
- Absolute-probability rendering (`_prob_heatmap_rgba`).
- Anti-overfit: dropout(0.2), wd 5e-2, peak_w 0.3, gamma 0.
- Early stopping (patience=5) on val macro voxel AUC.

Freezing / weights
------------------
CT-CLIP vision encoder is NEVER touched (frozen, cached).
CT-CLIP text encoder is loaded ONCE at startup, used to encode the 18
class names, then released -- the per-class text latents are baked into
the head as a buffer (or parameter, in `finetune_full` mode).

Usage
-----
    CUDA_VISIBLE_DEVICES=1 python 3dvit9.py --epochs 25 --batch-size 4
    python 3dvit9.py --no-train --checkpoint <path>/best.pt
    python 3dvit9.py --head-mode finetune_proj --lr 5e-4   # gentle finetune

Required CT-CLIP weights
------------------------
    local/3dxai/customvlm/checkpoints/CT-RATE/
        models/CT-CLIP-Related/CT-CLIP_v2.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import random
import re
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
CATEGORIES            = _v2.CATEGORIES            # 18 CT-RATE labels
NUM_CLASSES           = len(CATEGORIES)
SHARED_FEATURE_CACHE  = _v2.SHARED_FEATURE_CACHE
CHESTCT_SEG_DIR       = _v2.CHESTCT_SEG_DIR
CHESTCT_DIR           = _v2.CHESTCT_DIR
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
# Run9 fix: absolute-probability heatmap rendering.
# ---------------------------------------------------------------------------
# Run7/run8 used `_v2._normalise01` + `_v2._heatmap_rgba` everywhere. That
# pipeline does a min-max stretch on each volume to [0, 1] and then sets a
# non-zero floor alpha across the whole map. For a class with no real signal
# (uniform low sigmoid), the stretch amplifies noise to [0, 1] and the floor
# alpha makes the entire slice colored -- producing the "yellow / blue solid
# square" overlays we saw in run8. Below we render the RAW sigmoid prob on an
# absolute scale [vmin..vmax] so values < vmin are fully transparent.
# ===========================================================================
def _prob_heatmap_rgba(prob2d: np.ndarray,
                       vmin: float = 0.30,
                       vmax: float = 0.95,
                       cmap_name: str = "turbo",
                       alpha_gamma: float = 1.0) -> np.ndarray:
    """Render a 2D probability map [0,1] as an RGBA overlay with absolute
    color scale. Pixels with prob <= vmin become fully transparent.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    p = np.asarray(prob2d, dtype=np.float32)
    # Color mapping uses absolute thresholds, so a "flat low" map stays dark.
    norm = np.clip((p - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    rgba = plt.get_cmap(cmap_name)(norm)
    alpha = np.where(p > vmin, np.power(norm, float(alpha_gamma)), 0.0)
    rgba[..., 3] = alpha
    return rgba


def _render_single_image_prob(out_path: Path, method_name: str, probe: "_Probe",
                              sal: np.ndarray, score: float,
                              target_dhw: Tuple[int, int, int] = None,
                              cmap_name: str = "turbo",
                              smooth_sigma: float = 2.0,
                              vmin: float = 0.30,
                              vmax: float = 0.95,
                              top_frac: float = 0.05) -> Dict[str, float]:
    """Drop-in replacement for `_v2._render_single_image` that treats the
    incoming `sal` as a sigmoid probability in [0, 1] and renders it on an
    absolute scale. Skips the buggy `_normalise01` step.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    if target_dhw is None:
        target_dhw = VIZ_DHW
    sal_up = _upsample_to_volume(sal, target_dhw)
    sal_up = _gaussian_smooth_3d(sal_up, sigma=float(smooth_sigma))
    # Clamp into [0, 1] -- the head outputs sigmoid probs, but the smoother
    # can push them slightly outside numerically. NO min-max stretch.
    sal_up = np.clip(sal_up, 0.0, 1.0)

    vol = probe.viz_volume
    gt  = probe.gt_mask
    has_gt = gt is not None and gt.any()

    metrics = _localization_metrics(sal_up, gt, top_frac=top_frac)

    z_idxs = _pick_axial_slices(gt, sal_up, n=3)
    y_cor  = _pick_one_index(gt, sal_up, axis=1)
    x_sag  = _pick_one_index(gt, sal_up, axis=2)

    panels = [
        ("axial",    z_idxs[0]),
        ("axial",    z_idxs[1]),
        ("axial",    z_idxs[2]),
        ("coronal",  y_cor),
        ("sagittal", x_sag),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 9.5), squeeze=False)
    for c, (vname, sidx) in enumerate(panels):
        ct_slice  = _slice_view(vol,    vname, sidx)
        sal_slice = _slice_view(sal_up, vname, sidx)
        gt_slice  = _slice_view(gt.astype(np.float32), vname, sidx) if has_gt else None

        ax_raw = axes[0][c]
        ax_raw.imshow(_ct_window(ct_slice), cmap="gray", vmin=0.0, vmax=1.0,
                      interpolation="bilinear")
        if gt_slice is not None and gt_slice.any():
            ax_raw.contour(gt_slice, levels=[0.5], colors="lime", linewidths=2.0)
        ax_raw.set_xticks([]); ax_raw.set_yticks([])
        gt_tag = ""
        if gt_slice is not None:
            n_gt = int((gt_slice > 0.5).sum())
            gt_tag = f"   GT px: {n_gt}" if n_gt > 0 else "   (no GT on this slice)"
        ax_raw.set_title(f"{vname}   slice {sidx}{gt_tag}", fontsize=11)

        ax_ov = axes[1][c]
        ax_ov.imshow(_ct_window(ct_slice), cmap="gray", vmin=0.0, vmax=1.0,
                     interpolation="bilinear")
        rgba = _prob_heatmap_rgba(sal_slice, vmin=vmin, vmax=vmax, cmap_name=cmap_name)
        ax_ov.imshow(rgba, interpolation="bilinear")
        ax_ov.set_xticks([]); ax_ov.set_yticks([])
        ax_ov.set_title(f"{method_name}  overlay   slice {sidx}", fontsize=11)

    sm = plt.cm.ScalarMappable(cmap=cmap_name,
                               norm=mcolors.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.82,
                        location="right", pad=0.012)
    cbar.set_label(f"{method_name}  (sigmoid prob; transparent < {vmin:.2f})",
                   fontsize=10)

    target_name = CATEGORIES[probe.target_class]
    header = (f"{method_name}\n"
              f"file: {probe.name}    TARGET: {target_name}    "
              f"P(present) = {score:.3f}")
    fig.suptitle(header, fontsize=13, fontweight="bold", y=0.995)

    caption_lines: List[str] = []
    caption_lines.append("GT positive labels: " + probe.label_str)
    if has_gt:
        findings_str = "  |  ".join(probe.gt_findings) if probe.gt_findings else "(no text)"
        caption_lines.append(
            "ReXGroundingCT findings (green contour in raw row): " + findings_str
        )
        caption_lines.append(
            f"Localisation metrics (saliency vs GT, top {int(top_frac*100)}% binarised) -- "
            f"IoU={metrics['iou']:.3f}  Dice={metrics['dice']:.3f}  "
            f"in/out={metrics['inside_outside_ratio']:.2f}"
        )
    else:
        caption_lines.append("(no GT segmentation available for this volume)")
    caption_lines.append(
        f"Overlay uses ABSOLUTE prob scale: vmin={vmin:.2f}, vmax={vmax:.2f}; "
        f"pixels with prob <= vmin are fully transparent (no spurious colored square)."
    )
    fig.text(0.5, 0.02, "\n".join(caption_lines), ha="center", va="bottom",
             fontsize=9, wrap=True)

    plt.subplots_adjust(top=0.93, bottom=0.18, left=0.02, right=0.93,
                        hspace=0.05, wspace=0.05)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return metrics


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


HEAD_OUT_DHW = (96, 96, 96)        # output grid: 4x upsample of the 24^3 feature grid (run8)


# ===========================================================================
# Phase 1.1: Free-text finding -> CT-RATE class mapping
# ===========================================================================
# Each ReXGroundingCT segmentation file has F per-finding sheets. Per-finding
# free-text descriptions live in `chestctdataset/dataset.json` under the
# volume's `findings` dict, keyed by sheet index as a string.
#
# Each rule is (regex, [class names]). A finding string is matched against
# EVERY rule and we union all matching classes -- a single finding can map
# to multiple classes ("ground-glass opacity with consolidation" -> both
# Lung opacity and Consolidation).
#
# Rules are ordered most-specific-first so log lines like "Cardiomegaly"
# don't get accidentally swallowed by a generic "calcification" rule.
FINDING_TO_CLASS_JSON = CHESTCT_DIR / "finding_to_class.json"

_FINDING_RULES: List[Tuple[str, List[str]]] = [
    # cardiac / pericardial
    (r"\bpericardial effusion\b",                      ["Pericardial effusion"]),
    (r"\bcardiomegal\w*\b",                            ["Cardiomegaly"]),
    # pleural
    (r"\bpleural effusion\b|\bhydrothorax\b",          ["Pleural effusion"]),
    # calcifications  (must come before generic 'calcification' words)
    (r"\bcoronary\b[^\n]*\bcalcif|\bcalcif[^\n]*\bcoronary\b",
                                                        ["Coronary artery wall calcification"]),
    (r"\baort\w*\b[^\n]*\bcalcif|\bcalcif[^\n]*\baort\w*\b",
                                                        ["Arterial wall calcification"]),
    (r"\b(arter\w*|vascular)\b[^\n]*\bcalcif|\bcalcif[^\n]*\b(arter\w*|vascular)\b",
                                                        ["Arterial wall calcification"]),
    # hernia
    (r"\bhiatal hernia\b|\bhiatus hernia\b",            ["Hiatal hernia"]),
    # lymphadenopathy
    (r"\blymphadenopath\w*\b|\b(enlarged|prominent) lymph node\w*\b",
                                                        ["Lymphadenopathy"]),
    # emphysema
    (r"\bemphysema\w*\b|\bbull(a|ae|ous)\b|\bblebs?\b", ["Emphysema"]),
    # atelectasis
    (r"\batelecta\w*\b|\b(lobar|subsegmental) collapse\b",
                                                        ["Atelectasis"]),
    # ground-glass  (BEFORE generic 'opacity'; a 'ground-glass nodule'
    # also matches the nodule rule below -> both classes)
    (r"\bground.?glass\b|\bggo\b",                     ["Lung opacity"]),
    # nodules  (incl. 'peripheral lesion' / 'mass' shorthand commonly used
    # for nodular lesions; mass alone is ambiguous so we keep it specific)
    (r"\b(nodul\w*|micronodul\w*)\b",                  ["Lung nodule"]),
    (r"\bperipheral lesion\b|\bsolitary mass\b|\bpulmonary mass\b",
                                                        ["Lung nodule"]),
    # mosaic attenuation / air trapping
    (r"\bmosaic\b|\bair.?trapping\b",                  ["Mosaic attenuation pattern"]),
    # peribronchial thickening / bronchiectasis  (+ tree-in-bud,
    # peribronchovascular)
    (r"\bperibronchial thicken\w*\b|\bbronchial wall thicken\w*\b|\bthicken\w* bronchial wall\w*\b|\btree.?in.?bud\b|\bbud branch\w*\b|\bperibronchovascular\b|\bperibronchial\b|\bbronchovascular\b[^\n]{0,40}\bthicken\w*\b|\bthicken\w*\b[^\n]{0,40}\bbronchovascular\b",
                                                        ["Peribronchial thickening"]),
    (r"\bbronchiect\w*\b|\bectatic bronch\w*\b|\bbronchial ectasi\w*\b|\bectasi\w*\b[^\n]{0,60}\bbronch\w*\b|\bbronch\w*\b[^\n]{0,60}\bectasi\w*\b",
                                                        ["Bronchiectasis"]),
    # septal thickening + crazy-paving (crazy-paving = GGO + septal lines,
    # so map to BOTH)
    (r"\b(interlobular )?septal thicken\w*\b",         ["Interlobular septal thickening"]),
    (r"\bcrazy.?paving\b",                             ["Lung opacity",
                                                        "Interlobular septal thickening"]),
    # fibrotic family
    (r"\bhoneycomb\w*\b",                              ["Pulmonary fibrotic sequela"]),
    (r"\b(reticulonodular|reticulation|reticular)\b",  ["Pulmonary fibrotic sequela"]),
    (r"\b(fibrosis|fibrotic|fibroatelecta\w*)\b",      ["Pulmonary fibrotic sequela"]),
    (r"\b(scarring|fibrotic scar|scar(s|red)?)\b",     ["Pulmonary fibrotic sequela"]),
    (r"\b(old (involvement|sequela|inflammation)|sequel\w* of (tuberculosis|tb)|(tuberculosis|tb) sequel\w*|parenchymal band\w*|subpleural striation\w*)\b",
                                                        ["Pulmonary fibrotic sequela"]),
    # consolidation / infiltrate / pneumonia / air-bronchogram  (BEFORE
    # generic 'opacity' so air-bronchograms inside infiltrates get
    # primarily labelled consolidation)
    (r"\b(consolidat\w*|infiltrat\w*|bronchopneumon\w*|pneumon\w*|air.?bronchogram\w*)\b",
                                                        ["Consolidation"]),
    # generic opacity / density / parenchymal infiltration / halo
    # (LAST so the more specific rules above take priority)
    (r"\b(opacit\w*|density|densities|infiltrat\w*)\b", ["Lung opacity"]),
    (r"\bhalo sign\b|\binverted halo\b",               ["Lung opacity"]),
    (r"\bparenchymal (finding|spread|involvement|change|infiltrat\w*)\b",
                                                        ["Lung opacity"]),
    # pleural-space effusion shorthand (catches "effusion in the right
    # pleural space" / "pleural space ... effusion")
    (r"\beffusion\w*\b[^\n]*\bpleural\b|\bpleural\b[^\n]*\beffusion\w*\b",
                                                        ["Pleural effusion"]),
    # mass / metastasis / generic 'lesion' -> Lung nodule
    # (CT-RATE has no separate 'mass' class)
    (r"\b(metasta\w*|mass(es)?|pulmonary lesion|lesion)\b",
                                                        ["Lung nodule"]),
    # atelectasis family: volume loss, loss of aeration, collapse
    (r"\b(atelecta\w*|volume loss|loss of aeration|aeration loss|collapse(d)?)\b",
                                                        ["Atelectasis"]),
    # emphysema family: cysts / cavitation / bullae / hyperinflation
    (r"\b(emphysem\w*|bulla(e)?|bullou\w*|air cyst|cavitat\w*|hyperinflat\w*)\b",
                                                        ["Emphysema"]),
    # structural distortion / sequelae / fissural thickening -> fibrotic
    (r"\bstructural distortion\b|\barchitectural distortion\b|\bsequel\w* change\w*\b|\bfissural thicken\w*\b",
                                                        ["Pulmonary fibrotic sequela"]),
    # medical material / foreign bodies
    (r"\b(stent|graft|coil|clip|prosthes\w*|surgical (material|clip|staple)s?|hardware|wire|tube|catheter|line|port|pacemaker|icd|implant|metal\w*|valve replacement|nephrostomy)\b",
                                                        ["Medical material"]),
]


def _name_to_idx() -> Dict[str, int]:
    return {n: i for i, n in enumerate(CATEGORIES)}


def _apply_finding_rules(text: str) -> List[int]:
    """Match `text` against every rule, return de-duplicated class indices."""
    name_to_idx = _name_to_idx()
    t = text.lower()
    classes: List[int] = []
    for pattern, class_names in _FINDING_RULES:
        if re.search(pattern, t):
            for cn in class_names:
                ci = name_to_idx.get(cn)
                if ci is not None and ci not in classes:
                    classes.append(ci)
    return classes


def build_finding_mapping(verbose: bool = True, force: bool = False
                          ) -> Dict[str, List[int]]:
    """Build (and cache to disk) `{free-text-string: [class_idx, ...]}` for
    every unique finding string in `chestctdataset/dataset.json`.

    Logs coverage stats (#matched / #unique, #matched-occurrences /
    #total-occurrences) and a sample of UNMATCHED strings -- look at
    them and extend `_FINDING_RULES` until coverage is acceptable.
    Re-run with `--build-mapping-only` after editing the rules.
    """
    if FINDING_TO_CLASS_JSON.exists() and not force:
        with open(FINDING_TO_CLASS_JSON) as f:
            return json.load(f)
    idx = _v2._build_chestct_index()
    seen: Dict[str, List[int]] = {}
    counts = {"unique": 0, "matched": 0,
              "occurrences": 0, "matched_occurrences": 0}
    unmatched_samples: List[str] = []
    for _vol_name, entry in idx.items():
        findings = entry.get("findings", {}) or {}
        for k in sorted(findings.keys(), key=lambda s: int(s)):
            raw = findings[k]
            if not isinstance(raw, str):
                continue
            txt = raw.strip().lower()
            if not txt:
                continue
            counts["occurrences"] += 1
            if txt in seen:
                if seen[txt]:
                    counts["matched_occurrences"] += 1
                continue
            counts["unique"] += 1
            classes = _apply_finding_rules(txt)
            seen[txt] = classes
            if classes:
                counts["matched"] += 1
                counts["matched_occurrences"] += 1
            elif len(unmatched_samples) < 30:
                unmatched_samples.append(txt)
    if verbose:
        u, m = counts["unique"], counts["matched"]
        oc, mo = counts["occurrences"], counts["matched_occurrences"]
        print(f"[mapping] unique findings   = {u}  matched = {m}  ({m/max(u,1)*100:.1f}%)")
        print(f"[mapping] total occurrences = {oc}  matched = {mo}  ({mo/max(oc,1)*100:.1f}%)")
        if unmatched_samples:
            print(f"[mapping] sample of UNMATCHED finding strings (first {len(unmatched_samples)}):")
            for s in unmatched_samples:
                print(f"          - {s}")
    FINDING_TO_CLASS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = FINDING_TO_CLASS_JSON.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(seen, f, indent=1, sort_keys=True)
    os.replace(tmp, FINDING_TO_CLASS_JSON)
    if verbose:
        print(f"[mapping] saved -> {FINDING_TO_CLASS_JSON}")
    return seen


def load_finding_mapping() -> Dict[str, List[int]]:
    if not FINDING_TO_CLASS_JSON.exists():
        return build_finding_mapping(verbose=True, force=True)
    with open(FINDING_TO_CLASS_JSON) as f:
        raw = json.load(f)
    # Run9 fix: older finding_to_class.json files were saved with case-preserved
    # keys while every consumer in this module lowercases the lookup text. That
    # silently dropped ~97% of per-class positive supervision (only ~238 / 8028
    # finding sheets matched). Normalising keys here is idempotent and safe.
    return {k.strip().lower(): v for k, v in raw.items()}


# ===========================================================================
# Phase 1.2: Per-class GT segmentation cache  (at HEAD_OUT_DHW resolution)
# ===========================================================================
PER_CLASS_SEG_CACHE_DIR = (CHESTCT_SEG_DIR.parent / "seg_cache_48_per_class")
PER_CLASS_SEG_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _perclass_cache_path(name: str, head_out_dhw: Tuple[int, int, int]) -> Path:
    stem = Path(name).stem
    return PER_CLASS_SEG_CACHE_DIR / f"{stem}_{head_out_dhw[0]}_C{NUM_CLASSES}.npz"


def _perclass_gt_from_disk_or_compute(
        name: str,
        head_out_dhw: Tuple[int, int, int],
        mapping: Optional[Dict[str, List[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (per_class_mask, present_from_seg).

    per_class_mask    : float32 (C, D, H, W) in [0, 1]
    present_from_seg  : bool (C,) -- True iff the channel has positive voxels

    On a cache miss: loads the (F, H, W, D) per-finding nifti, looks each
    sheet's free-text up in the mapping, ORs the binary sheet into every
    matching class channel, applies the CT-CLIP canonical crop+pad,
    transposes to (D, H, W), and trilinear-resizes to `head_out_dhw`.
    Writes the cache atomically.
    """
    cache_path = _perclass_cache_path(name, head_out_dhw)
    if cache_path.exists():
        try:
            with np.load(cache_path) as nz:
                m = nz["mask"].astype(np.float32, copy=False)
                p = nz["present"].astype(bool, copy=False)
                return m, p
        except Exception:
            pass

    if mapping is None:
        mapping = load_finding_mapping()

    import nibabel as nib
    seg_path = CHESTCT_SEG_DIR / name
    zeros = np.zeros((NUM_CLASSES, *head_out_dhw), dtype=np.float32)
    if not seg_path.exists():
        return zeros, np.zeros(NUM_CLASSES, dtype=bool)
    try:
        seg = nib.load(str(seg_path)).get_fdata()             # (F, H, W, D)
    except Exception as e:
        print(f"[perclass-gt] FAILED to load {name}: {type(e).__name__}: {e}")
        return zeros, np.zeros(NUM_CLASSES, dtype=bool)
    if seg.ndim != 4 or seg.shape[0] == 0:
        return zeros, np.zeros(NUM_CLASSES, dtype=bool)

    entry = _v2._build_chestct_index().get(name, {})
    findings_dict = entry.get("findings", {}) or {}
    F_, H, W, D = seg.shape
    per_class_hwd = np.zeros((NUM_CLASSES, H, W, D), dtype=np.float32)
    for fi in range(F_):
        text = findings_dict.get(str(fi), "")
        if not isinstance(text, str):
            continue
        text = text.strip().lower()
        if not text:
            continue
        classes = mapping.get(text)
        if classes is None:
            classes = _apply_finding_rules(text)
        if not classes:
            continue
        sheet = (seg[fi] > 0).astype(np.float32)              # (H, W, D)
        for c in classes:
            np.maximum(per_class_hwd[c], sheet, out=per_class_hwd[c])

    canon = np.stack(
        [_ctclip_crop_pad(per_class_hwd[c], fill=0.0) for c in range(NUM_CLASSES)],
        axis=0,
    )                                                          # (C, H, W, D)
    canon_dhw = np.transpose(canon, (0, 3, 1, 2))              # (C, D, H, W)
    t = torch.from_numpy(canon_dhw)[None].float()              # (1, C, D, H, W)
    t = F.interpolate(t, size=head_out_dhw, mode="trilinear", align_corners=False)
    arr = t[0].numpy().astype(np.float32)                      # (C, D, H, W)
    present = (arr > 0.5).reshape(NUM_CLASSES, -1).any(axis=1)

    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, mask=arr.astype(np.float16), present=present)
    try:
        os.replace(tmp, cache_path)
    except OSError:
        try: os.remove(tmp)
        except OSError: pass
    return arr, present


def precompute_perclass_gt_cache(names: List[str],
                                 head_out_dhw: Tuple[int, int, int] = None
                                 ) -> None:
    """Build per-class GT for every name with a seg file on disk. Sequential
    to keep peak RAM bounded (one nibabel decode in flight)."""
    if head_out_dhw is None:
        head_out_dhw = HEAD_OUT_DHW
    mapping = load_finding_mapping()
    eligible = [n for n in names if (CHESTCT_SEG_DIR / n).exists()]
    todo = [n for n in eligible if not _perclass_cache_path(n, head_out_dhw).exists()]
    if not todo:
        print(f"[perclass-gt-cache] all {len(eligible)} per-class masks already cached at {PER_CLASS_SEG_CACHE_DIR}")
        return
    print(f"[perclass-gt-cache] building {len(todo)} / {len(eligible)} per-class masks at {PER_CLASS_SEG_CACHE_DIR}")
    import gc
    from tqdm.auto import tqdm as _tqdm
    for i, n in enumerate(_tqdm(todo, desc="[perclass-gt-cache]", dynamic_ncols=True)):
        try:
            _perclass_gt_from_disk_or_compute(n, head_out_dhw, mapping=mapping)
        except Exception as e:
            print(f"  [perclass-gt-cache] FAILED on {n}: {type(e).__name__}: {e}")
        if (i + 1) % 32 == 0:
            gc.collect()
    gc.collect()


# ===========================================================================
# CT-CLIP text-encoder loader  (run10)
# ---------------------------------------------------------------------------
# We need three things from the CT-CLIP_v2.pt checkpoint:
#   1. The BiomedVLP-CXR-BERT text transformer weights (to encode class names).
#   2. The (512, 768) `to_text_latent` weight (project CLS -> shared 512 latent).
#   3. The (512, 294912) `to_visual_latent` weight, which we RESHAPE to
#      (512, 24, 24, 512) so it can be applied per spatial position.
#   4. The scalar `temperature` (a log-temperature, applied as `.exp()`
#      in CT-CLIP's contrastive loss).
# CTViT (the vision tower) is NOT instantiated here -- features are cached.
# ===========================================================================
CTCLIP_DEFAULT_CKPT = (_PARENT.parent / "customvlm" /
                       "checkpoints" / "CT-RATE" /
                       "models" / "CT-CLIP-Related" / "CT-CLIP_v2.pt")
CTCLIP_TEXT_HF_NAME = "microsoft/BiomedVLP-CXR-BERT-specialized"
CTCLIP_DIM_LATENT   = 512                     # CT-CLIP joint space
CTCLIP_DIM_TEXT     = 768                     # BERT hidden size
CTCLIP_VIS_GRID     = (24, 24, 24)            # (T, H, W) of cached features


def _load_ctclip_text_components(ckpt_path: Path):
    """Load CT-CLIP text encoder + the two latent projections + temperature.

    Returns:
        tokenizer:    BertTokenizer
        text_encoder: BertModel (CPU, eval mode, all params frozen)
        to_text_W:    fp32 tensor (512, 768)   -- text CLS -> joint latent
        to_visual_W: fp32 tensor (512, 24, 24, 512) -- per-position value projection
        log_temp:     float                     -- CT-CLIP `temperature` parameter
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"CT-CLIP weights not found at {ckpt_path}.\n"
            f"Run: hf download ibrahimhamamci/CT-RATE --repo-type dataset "
            f"--include 'models/CT-CLIP-Related/CT-CLIP_v2.pt' "
            f"--local-dir {ckpt_path.parents[2]}"
        )
    from transformers import BertTokenizer, BertModel
    tokenizer = BertTokenizer.from_pretrained(CTCLIP_TEXT_HF_NAME,
                                              do_lower_case=True)
    text_encoder = BertModel.from_pretrained(CTCLIP_TEXT_HF_NAME)
    # CT-CLIP resizes the token embeddings to len(tokenizer) at construction;
    # we mirror that so the saved weights line up shape-wise.
    text_encoder.resize_token_embeddings(len(tokenizer))

    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    text_sd = {k[len("text_transformer."):]: v
               for k, v in sd.items() if k.startswith("text_transformer.")}
    missing, unexpected = text_encoder.load_state_dict(text_sd, strict=False)
    print(f"  [CT-CLIP/text] loaded {len(text_sd)} text-transformer keys "
          f"(missing={len(missing)}, unexpected={len(unexpected)}) "
          f"from {ckpt_path.name}")

    if "to_text_latent.weight" not in sd or "to_visual_latent.weight" not in sd \
            or "temperature" not in sd:
        raise RuntimeError(
            f"CT-CLIP checkpoint missing one of: "
            f"to_text_latent.weight, to_visual_latent.weight, temperature.  "
            f"Found keys count: {len(sd)}.")

    to_text_W   = sd["to_text_latent.weight"].detach().float().clone()      # (512, 768)
    to_visual_W = sd["to_visual_latent.weight"].detach().float().clone()    # (512, 294912)
    log_temp    = float(sd["temperature"].detach().float().item())
    expected = CTCLIP_DIM_LATENT * np.prod(CTCLIP_VIS_GRID[1:]) * EMBED_DIM
    if to_visual_W.numel() != expected:
        raise RuntimeError(
            f"to_visual_latent.weight has unexpected numel "
            f"{to_visual_W.numel()} (expected {expected} = "
            f"{CTCLIP_DIM_LATENT}*24*24*{EMBED_DIM}).")
    # CT-CLIP applies `view(B, -1)` to mean-over-T tokens of shape (B, 24, 24, 512)
    # so the flatten order is (h, w, d). Reshape weight accordingly.
    to_visual_W = to_visual_W.view(CTCLIP_DIM_LATENT, 24, 24, EMBED_DIM).contiguous()

    # Drop the full 1.7 GB CT-CLIP state-dict now that we have the three
    # tensors we needed -- text_sd entries are already copied into the encoder.
    del sd, text_sd
    import gc as _gc; _gc.collect()

    for p in text_encoder.parameters():
        p.requires_grad_(False)
    text_encoder.eval()
    return tokenizer, text_encoder, to_text_W, to_visual_W, log_temp


def encode_class_names_with_ctclip(
        tokenizer, text_encoder, to_text_W: torch.Tensor,
        categories: List[str], device: torch.device,
        prompt_template: str = "an axial chest CT showing {}",
        max_length: int = 64,
        ) -> torch.Tensor:
    """Tokenize each class name with `prompt_template`, run the frozen
    text encoder, take CLS, project with `to_text_latent`, and L2-normalize.

    Returns: fp32 tensor (len(categories), 512) on CPU, L2-normalized.
    """
    prompts = [prompt_template.format(c.lower()) for c in categories]
    tok = tokenizer(prompts, return_tensors="pt",
                    padding="max_length", truncation=True,
                    max_length=max_length)
    text_encoder = text_encoder.to(device).eval()
    W = to_text_W.to(device)
    with torch.no_grad():
        out = text_encoder(input_ids=tok["input_ids"].to(device),
                           attention_mask=tok["attention_mask"].to(device))
        cls = out.last_hidden_state[:, 0, :].float()              # (C, 768)
        latents = F.linear(cls, W)                                 # (C, 512)
        latents = F.normalize(latents, dim=-1)
    print(f"  [CT-CLIP/text] encoded {len(categories)} class prompts "
          f"(template: {prompt_template!r}, max_length={max_length})")
    return latents.detach().cpu()


# ===========================================================================
# MaskCLIP-style spatial head  (run10)
# ===========================================================================


class MaskClipHead(nn.Module):
    """Text-conditioned per-voxel logit head (MaskCLIP / CLIP-Seg style).

    For each spatial position of the cached CT-CLIP features
    `F in (B, T=24, H=24, W=24, 512)`, compute a per-position value
    embedding using a RESHAPE of CT-CLIP's `to_visual_latent` weight:

        v[b, t, h, w, l] = sum_{d=0..511} W_vis[l, h, w, d] * F[b, t, h, w, d]

    This is exactly the linear projection CT-CLIP applies to its
    mean-over-T flattened tokens, but factored over the (h, w) axis so
    each spatial position has its own learned 512x512 slab. Mathematically:
    averaging `v` over (t, h, w) reproduces CT-CLIP's pooled latent (up to
    the 1/T factor from `mean`). This is the "drop the final pooling"
    trick from MaskCLIP (Zhou et al. 2021).

    Per-class logits are cosine similarity * temperature + per-class bias:

        sim[b, c, t, h, w] = <text_latents[c], normalize(v[b, t, h, w])>
        logit_24[b, c, t, h, w] = sim * exp(log_temp) + bias[c]

    A shared 1-channel decoder upsamples 24^3 -> 96^3 (same structure as
    run9 so figures + GT cache stay compatible).

    Head modes
    ----------
    - zero_shot:     text_latents + W_vis frozen. Trains:
                     bias (C,), log_temp (1,), upsampler (~K params).
    - finetune_proj: as zero_shot, plus a zero-init residual Linear(512,512)
                     applied to v BEFORE normalize. Lets the model nudge
                     the joint space without destroying it.
    - finetune_full: text_latents and W_vis become trainable parameters
                     (initialized from CT-CLIP). Use ONLY with very low LR.

    Init bias is 0.0 so the initial logit is `temp * cos_sim in [-temp, temp]`
    (CT-CLIP's learned temperature is ~ exp(2.5) so logits are in a sensible
    [-12, +12] range -> sigmoid is well-spread, not saturated).
    """

    def __init__(self,
                 text_latents: torch.Tensor,                # (C, 512) L2-normed
                 vis_proj_weight: torch.Tensor,             # (512, 24, 24, 512)
                 log_temp: float,
                 num_classes: Optional[int] = None,
                 head_mode: str = "zero_shot",
                 dropout: float = 0.2,
                 init_bias: float = 0.0):
        super().__init__()
        if num_classes is None:
            num_classes = NUM_CLASSES
        self.num_classes = int(num_classes)
        if text_latents.shape != (self.num_classes, CTCLIP_DIM_LATENT):
            raise ValueError(
                f"text_latents has shape {tuple(text_latents.shape)}, "
                f"expected ({self.num_classes}, {CTCLIP_DIM_LATENT}).")
        if vis_proj_weight.shape != (CTCLIP_DIM_LATENT, 24, 24, EMBED_DIM):
            raise ValueError(
                f"vis_proj_weight has shape {tuple(vis_proj_weight.shape)}, "
                f"expected ({CTCLIP_DIM_LATENT}, 24, 24, {EMBED_DIM}).")
        head_mode = head_mode.lower()
        if head_mode not in ("zero_shot", "finetune_proj", "finetune_full"):
            raise ValueError(f"head_mode={head_mode!r} not understood.")
        self.head_mode = head_mode

        is_full = (head_mode == "finetune_full")
        if is_full:
            self.text_latents = nn.Parameter(text_latents.clone().float())
            self.vis_proj_w   = nn.Parameter(vis_proj_weight.clone().float())
        else:
            # Frozen buffers: store the 151 M-element visual projection as
            # fp16 to halve GPU residency (~604 MB -> ~302 MB). Upcast in
            # forward for numerical parity with the fp32 path.
            self.register_buffer("text_latents", text_latents.clone().float())
            self.register_buffer("vis_proj_w",   vis_proj_weight.clone().half())

        if head_mode == "finetune_proj":
            # Zero-init residual adapter -> at init, v_out == v_in.
            self.adapter = nn.Linear(CTCLIP_DIM_LATENT, CTCLIP_DIM_LATENT, bias=False)
            nn.init.zeros_(self.adapter.weight)
            self._use_adapter = True
        else:
            self.adapter = None
            self._use_adapter = False

        self.bias     = nn.Parameter(torch.full((self.num_classes,), float(init_bias)))
        self.log_temp = nn.Parameter(torch.tensor(float(log_temp)))
        self.dropout  = nn.Dropout3d(float(dropout))

        # Shared 1-channel decoder: 24 -> 48 -> 96 (same as run9).
        self.up = nn.Sequential(
            nn.ConvTranspose3d(1, 8, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(4, 8), nn.GELU(),
            nn.Conv3d(8, 8, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 8), nn.GELU(),
            nn.ConvTranspose3d(8, 4, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(2, 4), nn.GELU(),
            nn.Conv3d(4, 1, kernel_size=3, padding=1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, T=24, H=24, W=24, C=512) -> logits (B, NUM_CLASSES, 96, 96, 96)."""
        # Per-spatial-position value projection (factored Linear). fp32 for
        # numerical stability; the einsum is the dominant compute.
        # vis_proj_w may be stored as fp16 (frozen modes) -- upcast on the fly.
        vis_w = self.vis_proj_w if self.vis_proj_w.dtype == torch.float32 else self.vis_proj_w.float()
        v = torch.einsum('lhwd,bthwd->bthwl',
                         vis_w, feats.float())                          # (B, T, H, W, 512)
        if self._use_adapter:
            v = v + self.adapter(v)                                      # residual
        v = F.normalize(v, dim=-1)                                       # cosine on L2-normed
        t = self.text_latents
        if self.head_mode == "finetune_full":
            t = F.normalize(t, dim=-1)
        # Per-class logits at 24^3.
        sims = torch.einsum('cl,bthwl->bcthw', t, v)                     # (B, C, 24, 24, 24)
        logits_24 = sims * self.log_temp.exp() + self.bias.view(1, -1, 1, 1, 1)
        # Channel-wise dropout (drops some of the 18 class maps entirely each step).
        logits_24 = self.dropout(logits_24)
        # Refine each (b, c) map independently through the shared decoder.
        B, C, D, H, W = logits_24.shape
        x_in = logits_24.reshape(B * C, 1, D, H, W)
        x_up = self.up(x_in)                                              # (B*C, 1, 96, 96, 96)
        return x_up.reshape(B, C, *HEAD_OUT_DHW)


# Back-compat alias so older code referring to `SpatialHead` keeps working.
SpatialHead = MaskClipHead


# ===========================================================================
# Loss functions
# ===========================================================================
class PerClassLoss(nn.Module):
    """Per-class BCE + soft Dice with per-(sample, class) supervision mask.

    For each (sample b, class c):
      - present[b,c]=True  AND has_seg[b]=True  -> positive supervision
        (BCE with pos_weight + soft Dice against the per-class GT mask).
      - present[b,c]=False  (any has_seg)        -> negative supervision
        (BCE pushing the channel to ~0 everywhere; weighted by
        `neg_loss_weight` so the dense per-volume zero target does not
        drown out the sparse positives).
      - present[b,c]=True  AND has_seg[b]=False -> SKIP (disease known
        present, location unknown -- no useful per-voxel signal).

    The negative-supervision branch is what makes per-class learning
    feasible: it works on EVERY CT-RATE labelled volume (~2410 in train),
    not just the ~270 with ReXGroundingCT masks. Dice is computed only
    on positive-supervision (b, c) pairs (Dice on an all-zero target
    saturates to 1).
    """

    def __init__(self, pos_weight: float = 8.0, dice_weight: float = 1.0,
                 bce_weight: float = 1.0, neg_loss_weight: float = 0.2,
                 focal_gamma: float = 0.0, peak_weight: float = 0.3,
                 sparse_weight: float = 0.05):
        super().__init__()
        self.register_buffer("pos_weight",
                             torch.tensor([pos_weight], dtype=torch.float32))
        self.dice_weight     = float(dice_weight)
        self.bce_weight      = float(bce_weight)
        self.neg_loss_weight = float(neg_loss_weight)
        self.focal_gamma     = float(focal_gamma)
        self.peak_weight     = float(peak_weight)
        self.sparse_weight   = float(sparse_weight)

    @staticmethod
    def _soft_dice(probs: torch.Tensor, target: torch.Tensor,
                   mask_bc: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """probs, target: (B, C, D, H, W); mask_bc: (B, C) float in {0, 1}.
        Mean Dice loss over (b, c) where mask_bc == 1."""
        if mask_bc.sum() == 0:
            return probs.new_zeros(())
        p = probs.flatten(2)                           # (B, C, V)
        t = target.flatten(2)
        inter = (p * t).sum(dim=2)                     # (B, C)
        denom = p.sum(dim=2) + t.sum(dim=2)
        dice = (2.0 * inter + eps) / (denom + eps)
        loss = 1.0 - dice                              # (B, C)
        return (loss * mask_bc).sum() / mask_bc.sum().clamp(min=1.0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                present: torch.Tensor, has_seg: torch.Tensor):
        """
        logits  : (B, C, D, H, W) raw
        target  : (B, C, D, H, W) float in [0, 1]
        present : (B, C) bool -- CT-RATE label
        has_seg : (B,)   bool -- True iff a ReXGroundingCT seg exists
        """
        pres_f = present.float()
        seg_f  = has_seg.float().unsqueeze(1)              # (B, 1)
        pos_mask_bc = pres_f * seg_f                       # positive supervision (B, C)
        neg_mask_bc = (1.0 - pres_f)                       # negative supervision (B, C)

        # Per-voxel BCE with `pos_weight` on the positive target term.
        bce_per_voxel = F.binary_cross_entropy_with_logits(
            logits, target,
            pos_weight=self.pos_weight,
            reduction="none",
        )                                                  # (B, C, D, H, W)

        # Focal modulation on the POSITIVE-supervision pairs only:
        # factor = (1 - p_t)^gamma  where p_t = sigmoid(logits) if target>0.5
        #                                       else 1 - sigmoid(logits)
        # Drives the gradient toward hard / boundary voxels and away from
        # the easy background, which produces sharper peaks in practice.
        probs = torch.sigmoid(logits)
        if self.focal_gamma > 0.0:
            p_t = torch.where(target > 0.5, probs, 1.0 - probs).clamp(min=1e-6, max=1.0)
            focal_factor = (1.0 - p_t).pow(self.focal_gamma)
        else:
            focal_factor = torch.ones_like(bce_per_voxel)
        pos_factor_bc = pos_mask_bc.view(*pos_mask_bc.shape, 1, 1, 1)
        neg_factor_bc = neg_mask_bc.view(*neg_mask_bc.shape, 1, 1, 1)
        # Positive pairs: focal-BCE. Negative pairs: plain BCE (no focal).
        bce_eff = (pos_factor_bc * focal_factor + self.neg_loss_weight * neg_factor_bc) * bce_per_voxel
        bce_mean_bc = bce_eff.mean(dim=(2, 3, 4))          # (B, C)
        w_bc = pos_mask_bc + self.neg_loss_weight * neg_mask_bc
        denom = w_bc.sum().clamp(min=1.0)
        bce_loss = bce_mean_bc.sum() / denom

        dice_loss = self._soft_dice(probs, target, pos_mask_bc)

        # Peak loss: inside the GT mask of each positive (b, c) pair, take
        # the MAX logit and push it toward target=1 via BCE-with-logits.
        # This explicitly trains the argmax voxel that pointing-game scores.
        if self.peak_weight > 0.0 and pos_mask_bc.sum() > 0:
            mask_bool = target > 0.5                       # (B, C, D, H, W)
            very_neg = logits.detach().min() - 1e4
            masked_logits = torch.where(mask_bool, logits, torch.full_like(logits, very_neg))
            max_logits_bc = masked_logits.flatten(2).amax(dim=2)        # (B, C)
            any_pos_bc = mask_bool.flatten(2).any(dim=2).float()        # (B, C)
            sel = pos_mask_bc * any_pos_bc                              # (B, C)
            if sel.sum() > 0:
                peak_bce = F.binary_cross_entropy_with_logits(
                    max_logits_bc, torch.ones_like(max_logits_bc),
                    reduction="none",
                )
                peak_loss = (peak_bce * sel).sum() / sel.sum().clamp(min=1.0)
            else:
                peak_loss = logits.new_zeros(())
        else:
            peak_loss = logits.new_zeros(())

        # Sparsity (entropy) regularizer. For each positive (b, c) pair,
        # take softmax(logits)_spatial and penalise its entropy. A peaky
        # distribution has low entropy; a flat "blob" has high entropy.
        # Entropy is normalised by log(V) so it lives in [0, 1].
        if self.sparse_weight > 0.0 and pos_mask_bc.sum() > 0:
            B, C, D, H, W = logits.shape
            V = D * H * W
            log_p = F.log_softmax(logits.flatten(2), dim=2)             # (B, C, V)
            ent_bc = -(log_p.exp() * log_p).sum(dim=2) / math.log(max(V, 2))
            sparse_loss = (ent_bc * pos_mask_bc).sum() / pos_mask_bc.sum().clamp(min=1.0)
        else:
            sparse_loss = logits.new_zeros(())

        loss = (self.bce_weight * bce_loss
                + self.dice_weight * dice_loss
                + self.peak_weight * peak_loss
                + self.sparse_weight * sparse_loss)
        return loss, {
            "bce":       float(bce_loss.detach()),
            "dice":      float(dice_loss.detach()),
            "peak":      float(peak_loss.detach()),
            "sparse":    float(sparse_loss.detach()),
            "n_pos_bc":  float(pos_mask_bc.sum().detach()),
            "n_neg_bc":  float(neg_mask_bc.sum().detach()),
        }


# ===========================================================================
# Dataset wrapping CachedFeatureDataset with per-class GT
# ===========================================================================
class FeaturesWithPerClassDataset(Dataset):
    """Iterate (features, per-class target, present, has_seg, name).

    INCLUDES every volume that has cached CT-CLIP features AND a CT-RATE
    label, regardless of whether a ReXGroundingCT segmentation exists.
    Volumes without seg still provide valid NEGATIVE supervision (for
    every class the CT-RATE label marks absent, the channel must be
    ~0 everywhere). That ~9x sample multiplier is what makes per-class
    learning feasible.

    `__getitem__` returns:
        x        : (T=24, H=24, W=24, C=512) float32 features
        target   : (NUM_CLASSES, D, H, W) float32 in [0, 1]
                   -- zeros if has_seg is False
        present  : (NUM_CLASSES,) float32 in {0, 1} (CT-RATE label)
        has_seg  : torch.bool scalar
        name     : str
    """

    def __init__(self, names: List[str], cache_dir: Path = SHARED_FEATURE_CACHE,
                 head_out_dhw: Tuple[int, int, int] = HEAD_OUT_DHW,
                 mapping: Optional[Dict[str, List[int]]] = None,
                 verbose: bool = True):
        self.cache_dir    = cache_dir
        self.head_out_dhw = head_out_dhw
        self.labels       = _load_ctrate_labels()
        self.mapping      = mapping if mapping is not None else load_finding_mapping()
        kept: List[str] = []
        n_with_seg = 0
        for n in names:
            stem = Path(n).stem
            if not (cache_dir / f"{stem}.npz").exists():
                continue
            if n not in self.labels:
                continue
            kept.append(n)
            if (CHESTCT_SEG_DIR / n).exists():
                n_with_seg += 1
        self.names = kept
        if verbose:
            print(f"[perclass-data] {len(self.names)} volumes "
                  f"({n_with_seg} with seg / {len(self.names) - n_with_seg} negative-only) "
                  f"from {len(names)} candidates")

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        stem = Path(name).stem
        with np.load(self.cache_dir / f"{stem}.npz") as nz:
            feats = nz["feats"].copy()                     # (24, 24, 24, 512) fp16
        x = torch.from_numpy(feats)                        # keep fp16; head upcasts in forward
        present = torch.from_numpy(self.labels[name].astype(np.float32))   # (C,)
        if (CHESTCT_SEG_DIR / name).exists():
            arr, _present_seg = _perclass_gt_from_disk_or_compute(
                name, self.head_out_dhw, mapping=self.mapping)
            target = torch.from_numpy(arr.astype(np.float32))   # (C, D, H, W)
            has_seg = torch.tensor(True)
        else:
            target = torch.zeros(NUM_CLASSES, *self.head_out_dhw, dtype=torch.float32)
            has_seg = torch.tensor(False)
        return x, target, present, has_seg, name


# ===========================================================================
# Train / eval loops
# ===========================================================================
def _voxel_metrics(prob_dhw: np.ndarray, gt_dhw: np.ndarray,
                   thr_grid: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
                   ) -> Dict[str, float]:
    """Voxel-level scores at the head's native resolution (48^3) for ONE
    (prob, gt) channel. Returns dice@bestThr, iou@bestThr, voxel-AUC,
    plus the best threshold. NaN when GT is all-zero. Used for the
    union-mask snapshot strips, not for per-class metrics."""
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


def _per_class_voxel_auc(prob_bcdhw: np.ndarray, target_bcdhw: np.ndarray,
                          present_bc: np.ndarray, has_seg_b: np.ndarray
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Per-volume per-class voxel AUC, NaN where not computable.

    Eligibility: present_bc[b,c] AND has_seg_b[b] AND target has BOTH
    positives and negatives. Returns (aucs[B,C], valid[B,C] bool).
    """
    B, C = prob_bcdhw.shape[:2]
    aucs  = np.full((B, C), np.nan, dtype=np.float64)
    valid = np.zeros((B, C), dtype=bool)
    for b in range(B):
        if not has_seg_b[b]:
            continue
        for c in range(C):
            if not present_bc[b, c]:
                continue
            t = (target_bcdhw[b, c] > 0.5).astype(np.uint8).ravel()
            n_pos = int(t.sum()); total = int(t.size)
            if n_pos == 0 or n_pos == total:
                continue
            n_neg = total - n_pos
            p = prob_bcdhw[b, c].astype(np.float64).ravel()
            pos = t == 1
            order = np.argsort(p, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(1, total + 1)
            aucs[b, c]  = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0)
                                / (n_pos * n_neg))
            valid[b, c] = True
    return aucs, valid


def _per_class_pointing_game(prob_bcdhw: np.ndarray, target_bcdhw: np.ndarray,
                              present_bc: np.ndarray, has_seg_b: np.ndarray
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """Class-conditional pointing game: argmax voxel of class c's heatmap
    must lie inside class c's GT mask. Same eligibility as per-class AUC.
    hits: int8 (1 hit / 0 miss / -1 ineligible).  valid: bool (B, C).
    """
    B, C = prob_bcdhw.shape[:2]
    hits  = np.full((B, C), -1, dtype=np.int8)
    valid = np.zeros((B, C), dtype=bool)
    for b in range(B):
        if not has_seg_b[b]:
            continue
        for c in range(C):
            if not present_bc[b, c]:
                continue
            t = target_bcdhw[b, c] > 0.5
            if not t.any():
                continue
            p = prob_bcdhw[b, c]
            flat = int(np.argmax(p))
            idx = np.unravel_index(flat, p.shape)
            hits[b, c]  = int(bool(t[idx]))
            valid[b, c] = True
    return hits, valid


def _inter_class_cosine(prob_cdhw: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity (C x C) between class heatmaps of ONE
    volume. Heatmaps are L2-normalised per class before cosine. Low
    off-diagonal entries -> class-specific localisation (good)."""
    C = prob_cdhw.shape[0]
    flat = prob_cdhw.reshape(C, -1).astype(np.float64)
    norm = np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12
    n = flat / norm
    return n @ n.T


def _save_inter_class_sim_figure(matrix: np.ndarray, categories: List[str],
                                  out_path: Path, title_suffix: str = "") -> None:
    """Save a labelled C x C heatmap PNG of the inter-class cosine similarity
    matrix (averaged over volumes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(0.55 * C + 4, 0.55 * C + 3))
    im = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="magma")
    ax.set_xticks(range(C)); ax.set_yticks(range(C))
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(categories, fontsize=8)
    for i in range(C):
        for j in range(C):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v < 0.55 else "black", fontsize=7)
    title = "Inter-class heatmap cosine similarity"
    if title_suffix:
        title += f"  ({title_suffix})"
    title += "\nlow off-diagonal => class-specific localisation (good)"
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor="white")
    plt.close(fig)


def train_one_epoch(head: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer,
                    loss_fn: PerClassLoss, device: torch.device, epoch: int
                    ) -> Dict[str, float]:
    head.train()
    running = {"loss": 0.0, "bce": 0.0, "dice": 0.0, "peak": 0.0, "sparse": 0.0, "n": 0,
               "n_pos_bc": 0.0, "n_neg_bc": 0.0, "batches": 0}
    pbar = tqdm(loader, desc=f"train ep{epoch}", dynamic_ncols=True)
    for x, target, present, has_seg, _names in pbar:
        x       = x.to(device, non_blocking=True)
        target  = target.to(device, non_blocking=True)
        present = present.to(device, non_blocking=True).bool()
        has_seg = has_seg.to(device, non_blocking=True).bool()
        logits = head(x)                                  # (B, C, D, H, W)
        loss, parts = loss_fn(logits, target, present, has_seg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
        bs = x.shape[0]
        loss_v = float(loss.detach())
        running["loss"]     += loss_v * bs
        running["bce"]      += parts["bce"]  * bs
        running["dice"]     += parts["dice"] * bs
        running["peak"]     += parts.get("peak", 0.0) * bs
        running["sparse"]   += parts.get("sparse", 0.0) * bs
        running["n_pos_bc"] += parts["n_pos_bc"]
        running["n_neg_bc"] += parts["n_neg_bc"]
        running["n"]        += bs
        running["batches"]  += 1
        pbar.set_postfix(loss=f"{loss_v:.3f}",
                         dice=f"{parts['dice']:.3f}",
                         peak=f"{parts.get('peak', 0.0):.3f}",
                         sparse=f"{parts.get('sparse', 0.0):.3f}",
                         pos_bc=f"{int(parts['n_pos_bc'])}")
    n = max(running["n"], 1)
    nb = max(running["batches"], 1)
    return {"loss": running["loss"] / n,
            "bce":  running["bce"]  / n,
            "dice_loss": running["dice"] / n,
            "peak": running["peak"] / n,
            "sparse": running["sparse"] / n,
            "n_pos_bc_per_batch": running["n_pos_bc"] / nb,
            "n_neg_bc_per_batch": running["n_neg_bc"] / nb}


@torch.no_grad()
def evaluate(head: nn.Module, loader: DataLoader, loss_fn: PerClassLoss,
             device: torch.device) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    head.eval()
    losses, parts_b, parts_d, parts_p, parts_s = [], [], [], [], []
    per_class_auc_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
    per_class_auc_n   = np.zeros(NUM_CLASSES, dtype=np.int64)
    per_class_pg_hit  = np.zeros(NUM_CLASSES, dtype=np.int64)
    per_class_pg_n    = np.zeros(NUM_CLASSES, dtype=np.int64)
    sim_sum = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    sim_n   = 0
    per_class_max_pool:  List[np.ndarray] = []
    per_class_mean_pool: List[np.ndarray] = []
    per_volume_auc_full: List[np.ndarray] = []
    per_volume_pg_full:  List[np.ndarray] = []
    y_present_all: List[np.ndarray] = []
    has_seg_all:   List[bool] = []
    names_all:     List[str] = []
    for x, target, present, has_seg, names in tqdm(loader, desc="val", dynamic_ncols=True):
        x       = x.to(device, non_blocking=True)
        target  = target.to(device, non_blocking=True)
        present_t = present.to(device, non_blocking=True).bool()
        has_seg_t = has_seg.to(device, non_blocking=True).bool()
        logits = head(x)
        loss, parts = loss_fn(logits, target, present_t, has_seg_t)
        losses.append(float(loss))
        parts_b.append(parts["bce"]); parts_d.append(parts["dice"])
        parts_p.append(parts.get("peak", 0.0))
        parts_s.append(parts.get("sparse", 0.0))
        probs = torch.sigmoid(logits).cpu().numpy()        # (B, C, D, H, W)
        tgt_np = target.cpu().numpy()
        pres_np = present.numpy().astype(bool)
        seg_np  = has_seg.numpy().astype(bool)
        # Per-volume per-class AUC + pointing game.
        aucs, auc_valid = _per_class_voxel_auc(probs, tgt_np, pres_np, seg_np)
        hits, hit_valid = _per_class_pointing_game(probs, tgt_np, pres_np, seg_np)
        B = probs.shape[0]
        for b in range(B):
            for c in range(NUM_CLASSES):
                if auc_valid[b, c]:
                    per_class_auc_sum[c] += aucs[b, c]
                    per_class_auc_n[c]   += 1
                if hit_valid[b, c]:
                    per_class_pg_hit[c] += int(hits[b, c])
                    per_class_pg_n[c]   += 1
            sim_sum += _inter_class_cosine(probs[b])
            sim_n   += 1
        per_class_max_pool.append(probs.max(axis=(2, 3, 4)))   # (B, C)
        per_class_mean_pool.append(probs.mean(axis=(2, 3, 4))) # (B, C)
        per_volume_auc_full.append(aucs.astype(np.float32))    # (B, C) NaN where N/A
        per_volume_pg_full.append(hits.astype(np.int8))        # (B, C) -1 where N/A
        y_present_all.append(pres_np)
        has_seg_all.extend([bool(s) for s in seg_np.tolist()])
        names_all.extend([str(n) for n in names])
    per_class_auc = np.where(per_class_auc_n > 0,
                              per_class_auc_sum / np.maximum(per_class_auc_n, 1),
                              np.nan)
    per_class_pg  = np.where(per_class_pg_n > 0,
                              per_class_pg_hit / np.maximum(per_class_pg_n, 1),
                              np.nan)
    sim_mean = sim_sum / max(sim_n, 1)
    out = {
        "loss":       float(np.mean(losses)) if losses else float("nan"),
        "bce":        float(np.mean(parts_b)) if parts_b else float("nan"),
        "dice_loss":  float(np.mean(parts_d)) if parts_d else float("nan"),
        "peak":       float(np.mean(parts_p)) if parts_p else float("nan"),
        "sparse":     float(np.mean(parts_s)) if parts_s else float("nan"),
        "macro_voxel_auc":     float(np.nanmean(per_class_auc))
                               if np.isfinite(per_class_auc).any() else float("nan"),
        "macro_pointing_game": float(np.nanmean(per_class_pg))
                               if np.isfinite(per_class_pg).any() else float("nan"),
        "n_volumes":  int(len(names_all)),
        "n_with_seg": int(sum(has_seg_all)),
        "per_class_voxel_auc":       [None if not np.isfinite(v) else float(v)
                                       for v in per_class_auc],
        "per_class_voxel_auc_n":     per_class_auc_n.tolist(),
        "per_class_pointing_game":   [None if not np.isfinite(v) else float(v)
                                       for v in per_class_pg],
        "per_class_pointing_game_n": per_class_pg_n.tolist(),
        "inter_class_cosine_mean":   sim_mean.tolist(),
    }
    arrays = {
        "per_class_max":           np.concatenate(per_class_max_pool, axis=0)
                                   if per_class_max_pool else np.zeros((0, NUM_CLASSES), dtype=np.float32),
        "per_class_mean":          np.concatenate(per_class_mean_pool, axis=0)
                                   if per_class_mean_pool else np.zeros((0, NUM_CLASSES), dtype=np.float32),
        "per_volume_voxel_auc":    np.concatenate(per_volume_auc_full, axis=0)
                                   if per_volume_auc_full else np.zeros((0, NUM_CLASSES), dtype=np.float32),
        "per_volume_pointing_game": np.concatenate(per_volume_pg_full, axis=0)
                                   if per_volume_pg_full else np.zeros((0, NUM_CLASSES), dtype=np.int8),
        "y_present":               np.concatenate(y_present_all, axis=0)
                                   if y_present_all else np.zeros((0, NUM_CLASSES), dtype=bool),
        "has_seg":                 np.array(has_seg_all, dtype=bool),
        "names":                   np.array(names_all),
        "inter_class_cosine_mean": sim_mean,
        "per_class_voxel_auc":     per_class_auc,
        "per_class_pointing_game": per_class_pg,
    }
    return out, arrays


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


def _eligible_names(names: List[str], require_seg: bool = True) -> List[str]:
    """Names that have cached features and (optionally) a GT seg mask.

    For training/val we set `require_seg=False` so volumes without a
    ReXGroundingCT mask still contribute negative supervision. For test
    rendering we keep `require_seg=True` (default) so per-class voxel
    metrics are computable.
    """
    out = []
    for n in names:
        stem = Path(n).stem
        if not (SHARED_FEATURE_CACHE / f"{stem}.npz").exists():
            continue
        if require_seg and not (CHESTCT_SEG_DIR / n).exists():
            continue
        out.append(n)
    return out


def _load_perclass_gt_viz(name: str,
                          viz_dhw: Tuple[int, int, int],
                          mapping: Optional[Dict[str, List[int]]] = None
                          ) -> Optional[np.ndarray]:
    """Per-class GT at *visualisation* resolution (no cache; called only for
    the 5 test probes). Returns (NUM_CLASSES, D, H, W) bool or None when
    no seg file exists. Used by `render_spatial_head` to overlay class-
    specific GT outlines on the high-res CT preview."""
    if mapping is None:
        mapping = load_finding_mapping()
    seg_path = CHESTCT_SEG_DIR / name
    if not seg_path.exists():
        return None
    import nibabel as nib
    try:
        seg = nib.load(str(seg_path)).get_fdata()             # (F, H, W, D)
    except Exception as e:
        print(f"[perclass-gt-viz] FAILED to load {name}: {type(e).__name__}: {e}")
        return None
    if seg.ndim != 4 or seg.shape[0] == 0:
        return None
    entry = _v2._build_chestct_index().get(name, {})
    findings_dict = entry.get("findings", {}) or {}
    F_, H, W, D = seg.shape
    per_class_hwd = np.zeros((NUM_CLASSES, H, W, D), dtype=np.float32)
    for fi in range(F_):
        text = findings_dict.get(str(fi), "")
        if not isinstance(text, str):
            continue
        text = text.strip().lower()
        if not text:
            continue
        classes = mapping.get(text)
        if classes is None:
            classes = _apply_finding_rules(text)
        if not classes:
            continue
        sheet = (seg[fi] > 0).astype(np.float32)
        for c in classes:
            np.maximum(per_class_hwd[c], sheet, out=per_class_hwd[c])
    canon = np.stack(
        [_ctclip_crop_pad(per_class_hwd[c], fill=0.0) for c in range(NUM_CLASSES)],
        axis=0,
    )                                                          # (C, H, W, D)
    canon_dhw = np.transpose(canon, (0, 3, 1, 2))              # (C, D, H, W)
    t = torch.from_numpy(canon_dhw)[None].float()
    t = F.interpolate(t, size=viz_dhw, mode="nearest")
    arr = t[0].numpy() > 0.5                                   # (C, D, H, W) bool
    return arr


def _build_probes(names: List[str],
                  load_per_class_viz: bool = False
                  ) -> List[_Probe]:
    """Construct _Probe records (features + viz volume + union GT + optional
    per-class viz GT) for the given names.

    When `load_per_class_viz=True`, each returned probe carries an extra
    attribute `per_class_gt_viz` (NUM_CLASSES, D, H, W) bool or None
    (set via object.__setattr__ since _Probe is a dataclass without that
    field). Used for the per-class test rendering."""
    labels = _load_ctrate_labels()
    mapping = load_finding_mapping() if load_per_class_viz else None
    chosen: List[_Probe] = []
    for n in names:
        stem = Path(n).stem
        if not (SHARED_FEATURE_CACHE / f"{stem}.npz").exists():
            print(f"[probe] cache missing for {n}, skipping")
            continue
        with np.load(SHARED_FEATURE_CACHE / f"{stem}.npz") as nz:
            feats = nz["feats"].copy()
        x = torch.from_numpy(feats)                        # keep fp16; head upcasts in forward
        y = labels.get(n, np.zeros(len(CATEGORIES), dtype=np.float32))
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
        probe = _Probe(name=n, feats=x.contiguous(), label=y,
                       target_class=target, label_str=label_str,
                       viz_volume=viz, gt_mask=gt_mask, gt_findings=gt_findings)
        if load_per_class_viz:
            try:
                probe.per_class_gt_viz = _load_perclass_gt_viz(
                    n, viz_dhw=viz.shape, mapping=mapping)
            except Exception as e:
                print(f"[probe] per-class viz GT failed for {n}: {type(e).__name__}: {e}")
                probe.per_class_gt_viz = None
        chosen.append(probe)
    return chosen


def _saliency_for_probes(head: nn.Module, probes: List[_Probe],
                         device: torch.device) -> List[np.ndarray]:
    """Forward the head once for all probes; return list of
    (NUM_CLASSES, 48, 48, 48) per-class probability tensors."""
    head.eval()
    feats = torch.stack([p.feats for p in probes], dim=0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(head(feats)).cpu().numpy()      # (B, C, 48, 48, 48)
    return [probs[i] for i in range(len(probes))]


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
    # Run9: render absolute sigmoid prob; transparent below vmin.
    vmin_prob, vmax_prob = 0.30, 0.95
    for ci, e in enumerate(epochs):
        sal_full = _upsample_to_volume(sal_by_epoch[e], vol.shape)
        sal_full = _gaussian_smooth_3d(sal_full, sigma=2.0)
        sal_full = np.clip(sal_full, 0.0, 1.0)
        # Warn (once per probe-epoch) if the head's saliency is essentially
        # constant -- there's nothing meaningful to overlay in that case.
        if float(sal_by_epoch[e].max() - sal_by_epoch[e].min()) < 1e-3:
            print(f"  [warn] degenerate saliency for {probe.name} @ epoch {e:02d} "
                  f"(range={float(sal_by_epoch[e].max() - sal_by_epoch[e].min()):.4f}); "
                  f"overlay will look uniform -- train for more epochs.")
        for ri, z in enumerate(z_idxs):
            ax = axes[ri][ci]
            # CT grayscale + ABSOLUTE-prob overlay (see _prob_heatmap_rgba).
            ax.imshow(_ct_window(vol[z]), cmap="gray", vmin=0.0, vmax=1.0,
                      interpolation="bilinear")
            ax.imshow(_prob_heatmap_rgba(sal_full[z], vmin=vmin_prob,
                                         vmax=vmax_prob, cmap_name=cmap_name),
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
                               norm=mcolors.Normalize(vmin=vmin_prob, vmax=vmax_prob))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(),
                        shrink=0.7, location="right", pad=0.012)
    cbar.set_label(f"spatial-head saliency  (sigmoid prob; transparent < {vmin_prob:.2f})",
                   fontsize=10)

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
        x = torch.from_numpy(feats)                        # keep fp16; head upcasts in forward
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
                        device: torch.device,
                        method_label: Optional[str] = None,
                        max_classes_per_scan: int = 0,
                        ) -> Dict[str, object]:
    """Per-CLASS test rendering.

    For each probe, run the head once -> (NUM_CLASSES, 48, 48, 48) probability
    tensor. Then, for every class `c` that is GT-positive in this scan
    (CT-RATE label==1), save one PNG showing that class's heatmap overlaid
    on the high-res CT preview, with the per-class GT outline if available.

    `max_classes_per_scan` (0 = unlimited): cap the number of PNGs per scan
    when rendering becomes expensive.

    Also writes one `sal_per_class.npy` per scan with shape
    (NUM_CLASSES, 48, 48, 48), plus a per-scan JSON of per-class summary
    statistics. Returns a dict carrying the per-scan per-class voxel AUC
    and pointing-game grid so the caller can write a single combined CSV.
    """
    if method_label is None:
        method_label = "Spatial head  (class-specific, trained on CT-CLIP features)"
    head.eval()
    feats = torch.stack([p.feats for p in probes], dim=0).to(device)
    with torch.no_grad():
        logits = head(feats)                                   # (n, C, 48, 48, 48)
        probs = torch.sigmoid(logits).cpu().numpy()
    n_probes = len(probes)
    per_scan_auc = np.full((n_probes, NUM_CLASSES), np.nan, dtype=np.float32)
    per_scan_pg  = np.full((n_probes, NUM_CLASSES), -1, dtype=np.int8)
    per_scan_max = np.zeros((n_probes, NUM_CLASSES), dtype=np.float32)
    per_scan_mean = np.zeros((n_probes, NUM_CLASSES), dtype=np.float32)
    per_scan_names = [p.name for p in probes]
    classes_rendered: List[List[int]] = []
    for i, probe in enumerate(probes):
        sal_per_class = probs[i]                               # (C, 48, 48, 48)
        per_scan_max[i]  = sal_per_class.max(axis=(1, 2, 3))
        per_scan_mean[i] = sal_per_class.mean(axis=(1, 2, 3))
        stem = Path(probe.name).stem
        scan_dir = out_dir / stem
        scan_dir.mkdir(parents=True, exist_ok=True)
        np.save(scan_dir / "sal_per_class.npy", sal_per_class.astype(np.float32))

        # Load per-class GT at HEAD_OUT_DHW (48^3) for metrics.
        gt_per_class_48 = None
        if (CHESTCT_SEG_DIR / probe.name).exists():
            arr, _present_seg = _perclass_gt_from_disk_or_compute(
                probe.name, HEAD_OUT_DHW)
            gt_per_class_48 = arr                              # (C, 48, 48, 48) float32

        # Determine which classes are GT-positive (CT-RATE label==1).
        pos_classes = np.where(probe.label > 0.5)[0].tolist()
        if max_classes_per_scan > 0:
            pos_classes = pos_classes[:max_classes_per_scan]
        classes_rendered.append(pos_classes)

        # Per-class metrics for THIS scan.
        if gt_per_class_48 is not None:
            present_bc = np.array(probe.label > 0.5, dtype=bool)[None]    # (1, C)
            has_seg_b  = np.array([True], dtype=bool)
            aucs, _ = _per_class_voxel_auc(sal_per_class[None],
                                           gt_per_class_48[None],
                                           present_bc, has_seg_b)
            hits, _ = _per_class_pointing_game(sal_per_class[None],
                                                gt_per_class_48[None],
                                                present_bc, has_seg_b)
            per_scan_auc[i] = aucs[0].astype(np.float32)
            per_scan_pg[i]  = hits[0]

        # Per-class GT at viz resolution for the overlay (optional).
        gt_viz = getattr(probe, "per_class_gt_viz", None)

        # Render one PNG per GT-positive class.
        preds_summary: Dict[str, object] = {
            "name": probe.name,
            "ct_rate_present_classes": [CATEGORIES[c] for c in pos_classes],
            "per_class_max":  {CATEGORIES[c]: float(per_scan_max[i, c])
                                for c in range(NUM_CLASSES)},
            "per_class_mean": {CATEGORIES[c]: float(per_scan_mean[i, c])
                                for c in range(NUM_CLASSES)},
            "per_class_voxel_auc": {
                CATEGORIES[c]: (None if not np.isfinite(per_scan_auc[i, c])
                                else float(per_scan_auc[i, c]))
                for c in range(NUM_CLASSES)
            },
            "per_class_pointing_hit": {
                CATEGORIES[c]: (None if per_scan_pg[i, c] < 0
                                else int(per_scan_pg[i, c]))
                for c in range(NUM_CLASSES)
            },
            "top5_predicted_classes":
                [CATEGORIES[k] for k in np.argsort(-per_scan_max[i])[:5].tolist()],
        }
        with open(scan_dir / "preds.json", "w") as f:
            json.dump(preds_summary, f, indent=2)

        for c in pos_classes:
            sal_c = sal_per_class[c]                                # (48, 48, 48)
            # Build a per-class probe so the renderer's caption + overlay use
            # the right class info.
            class_gt_mask = None
            if gt_viz is not None:
                class_gt_mask = gt_viz[c]                           # (D, H, W) bool
            elif probe.gt_mask is not None:
                # Fall back to the union (rare; happens only when viz GT failed).
                class_gt_mask = probe.gt_mask
            probe_c = dataclasses.replace(
                probe,
                target_class=int(c),
                label_str=CATEGORIES[c],
                gt_mask=class_gt_mask,
                gt_findings=[CATEGORIES[c]],
            )
            class_dir = scan_dir / f"{c:02d}_{CATEGORIES[c].replace(' ', '_')}"
            class_dir.mkdir(parents=True, exist_ok=True)
            score = float(sal_c.max())
            _render_single_image_prob(class_dir / "final.png", method_label,
                                      probe_c, sal_c, score)

    print(f"[xai] per-class spatial_head -> {out_dir}/<image>/<class>/final.png  ({n_probes} scans)")
    return {
        "per_scan_voxel_auc":     per_scan_auc,
        "per_scan_pointing_game": per_scan_pg,
        "per_scan_max":           per_scan_max,
        "per_scan_mean":          per_scan_mean,
        "per_scan_names":         per_scan_names,
        "classes_rendered":       classes_rendered,
    }


# ===========================================================================
# Driver
# ===========================================================================
def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    # Cap CPU thread fan-out so torch + numpy BLAS + N dataloader workers
    # don't compete and spawn dozens of threads (which has been observed
    # to wedge the box when paired with the persistent-workers loader).
    _n_cpu_threads = max(1, min(4, (os.cpu_count() or 4) // max(1, args.workers + 1)))
    torch.set_num_threads(_n_cpu_threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(_n_cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(_n_cpu_threads))

    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu"); gpu_name = "cpu"
    print(f"[env] device={device} ({gpu_name})  "
          f"torch_threads={_n_cpu_threads}", flush=True)
    print(f"[env] feature cache       = {SHARED_FEATURE_CACHE}")
    print(f"[env] seg dir             = {CHESTCT_SEG_DIR}")
    print(f"[env] per-class seg cache = {PER_CLASS_SEG_CACHE_DIR}")
    print(f"[env] NUM_CLASSES         = {NUM_CLASSES}  (CT-RATE)")

    run_dir = Path(args.out_dir) if args.out_dir else RUN_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    training_out = run_dir / "training"
    test_out     = run_dir / "test"

    # ---- Phase 1.1: ensure free-text -> CT-RATE mapping is built ----------
    mapping = load_finding_mapping()
    print(f"[mapping] {len(mapping)} unique finding strings loaded "
          f"from {FINDING_TO_CLASS_JSON.name}")
    # Report per-CT-RATE-class coverage of the mapping itself (sanity
    # check; the per-class GT cache must agree with this).
    _cls_count = [0] * NUM_CLASSES
    for _cls_list in mapping.values():
        if not _cls_list:
            continue
        for _c in _cls_list:
            if isinstance(_c, int) and 0 <= _c < NUM_CLASSES:
                _cls_count[_c] += 1
    _supervised = [c for c in range(NUM_CLASSES) if _cls_count[c] > 0]
    print(f"[mapping] supervised classes: {len(_supervised)} / {NUM_CLASSES}  "
          f"(unique-text counts: min={min(_cls_count)}, max={max(_cls_count)})")
    if max(_cls_count) < 5:
        print(f"[mapping] WARNING: very low per-class coverage -- check that "
              f"finding_to_class.json keys are lowercased.")

    # ---- splits (patient-grouped, NO LEAKAGE) ----------------------------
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

    # NEW: include volumes WITHOUT seg for negative supervision.
    tr_ds = FeaturesWithPerClassDataset(tr_names, mapping=mapping, verbose=False)
    va_ds = FeaturesWithPerClassDataset(va_names, mapping=mapping, verbose=False)
    te_eligible = _eligible_names(te_names, require_seg=True)
    tr_with_seg = sum(1 for n in tr_ds.names if (CHESTCT_SEG_DIR / n).exists())
    va_with_seg = sum(1 for n in va_ds.names if (CHESTCT_SEG_DIR / n).exists())
    print(f"[data] patient-grouped split (no leakage):")
    print(f"        train  total/with-seg = {len(tr_ds):4d} / {tr_with_seg:4d}  (patients={len(tr_pats)})")
    print(f"        val    total/with-seg = {len(va_ds):4d} / {va_with_seg:4d}  (patients={len(va_pats)})  [early-stopping]")
    print(f"        test   eligible       = {len(te_eligible):4d}                 (patients={len(te_pats)})  [final figures only]")
    if len(tr_ds) == 0 and not args.no_train:
        raise SystemExit(
            "No training volumes have cached features + CT-RATE labels.\n"
            "Run `python ../precompute_features.py --gpu N` first."
        )

    # One-time precompute of (a) union soft masks (used for union-overlay
    # visualisations & legacy metrics) and (b) per-class soft masks for the
    # head's training signal.
    seg_names_for_cache = sorted({n for n in tr_ds.names + va_ds.names
                                  if (CHESTCT_SEG_DIR / n).exists()})
    precompute_gt_cache(seg_names_for_cache)
    precompute_perclass_gt_cache(seg_names_for_cache)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.workers, pin_memory=(device.type == "cuda"),
                           persistent_workers=(args.workers > 0))
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers, pin_memory=(device.type == "cuda"),
                           persistent_workers=(args.workers > 0))

    # ---- CT-CLIP text-encoder (run10): one-shot encode class names -------
    ctclip_ckpt = Path(args.ctclip_ckpt) if args.ctclip_ckpt else CTCLIP_DEFAULT_CKPT
    print(f"[ct-clip] loading text components from {ctclip_ckpt}")
    (tokenizer, text_encoder, to_text_W,
     vis_proj_w, ctclip_log_temp) = _load_ctclip_text_components(ctclip_ckpt)
    print(f"[ct-clip] temperature (log) from checkpoint = {ctclip_log_temp:.3f} "
          f"(scale = exp(.) = {np.exp(ctclip_log_temp):.2f})")
    text_latents = encode_class_names_with_ctclip(
        tokenizer, text_encoder, to_text_W,
        list(CATEGORIES), device,
        prompt_template=args.prompt_template,
        max_length=args.text_max_length,
    )                                                                # (C, 512) cpu fp32
    # Free the text encoder from GPU/CPU memory -- we only needed it once.
    del tokenizer, text_encoder, to_text_W
    torch.cuda.empty_cache()
    import gc as _gc; _gc.collect()

    # ---- model -----------------------------------------------------------
    head = MaskClipHead(
        text_latents=text_latents,
        vis_proj_weight=vis_proj_w,
        log_temp=ctclip_log_temp,
        num_classes=NUM_CLASSES,
        head_mode=args.head_mode,
        dropout=args.head_dropout,
        init_bias=args.head_init_bias,
    ).to(device)
    # MaskClipHead now owns its own clones -- free the local fp32 originals
    # (~604 MB for vis_proj_w + ~36 KB for text_latents) before training.
    del vis_proj_w, text_latents
    torch.cuda.empty_cache()
    _gc.collect()
    n_train = sum(p.numel() for p in head.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in head.parameters())
    n_buf   = sum(b.numel() for b in head.buffers())
    print(f"[model] MaskClipHead (C={NUM_CLASSES}, mode={args.head_mode})  "
          f"trainable={n_train/1e6:.3f}M  total_params={n_total/1e6:.3f}M  "
          f"frozen_buffers={n_buf/1e6:.3f}M")

    loss_fn = PerClassLoss(pos_weight=args.pos_weight,
                           dice_weight=args.dice_weight,
                           bce_weight=args.bce_weight,
                           neg_loss_weight=args.neg_loss_weight,
                           focal_gamma=args.focal_gamma,
                           peak_weight=args.peak_weight,
                           sparse_weight=args.sparse_weight).to(device)
    print(f"[loss] PerClassLoss  pos_weight={args.pos_weight}  bce_w={args.bce_weight}  "
          f"dice_w={args.dice_weight}  neg_loss_w={args.neg_loss_weight}  "
          f"focal_gamma={args.focal_gamma}  peak_w={args.peak_weight}  "
          f"sparse_w={args.sparse_weight}")
    print(f"[head] MaskClipHead  mode={args.head_mode}  "
          f"dropout={args.head_dropout}  init_bias={args.head_init_bias}  "
          f"prompt_template={args.prompt_template!r}")
    # Only step on parameters that actually require grad (avoids AdamW
    # warnings on the frozen text_latents/vis_proj_w buffers in zero-shot mode).
    trainable_params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.wd)

    # ---- resume ----------------------------------------------------------
    start_epoch = 0
    best_score = -1.0
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location=device)
        # Older checkpoints have a 1-channel head -> skip strict loading.
        try:
            head.load_state_dict(ck["head"])
        except RuntimeError as e:
            print(f"[ckpt] strict load failed ({e}); loading with strict=False")
            head.load_state_dict(ck["head"], strict=False)
        if "optimizer" in ck and not args.no_train:
            try:
                opt.load_state_dict(ck["optimizer"])
            except Exception as e:
                print(f"[ckpt] optimizer state incompatible; reinitialising ({e})")
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_score = float(ck.get("best_score", -1.0))
        print(f"[ckpt] loaded {args.checkpoint}  (epoch={start_epoch-1}, best_score={best_score:.3f})")

    # ---- training-time XAI probes (2 from TRAIN, watched across epochs) ----
    # Per-epoch snapshots use the UNION (max-over-classes) heatmap so the
    # epoch strip remains the simple "any-lesion" view. Per-class snapshots
    # are written to test/ only.
    history: List[Dict[str, object]] = []
    snapshot_probes: List[_Probe] = []
    snap_epochs: List[int] = []
    sals_by_probe: Dict[str, Dict[int, np.ndarray]] = {}
    val_dice_by_epoch: Dict[int, float] = {}
    if not args.no_train and args.num_train_probes > 0:
        tr_eligible = _eligible_names(tr_names, require_seg=True)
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
        epochs_since_best = 0
        stopped_early = False
        for epoch in range(start_epoch, args.epochs):
            tr_log = train_one_epoch(head, tr_loader, opt, loss_fn, device, epoch)
            va_log, _va_arrays = evaluate(head, va_loader, loss_fn, device)
            rec = {"epoch": epoch,
                   **{f"train/{k}": v for k, v in tr_log.items()},
                   "val/loss":                va_log["loss"],
                   "val/bce":                 va_log["bce"],
                   "val/dice_loss":           va_log["dice_loss"],
                   "val/peak":                va_log["peak"],
                   "val/sparse":              va_log["sparse"],
                   "val/macro_voxel_auc":     va_log["macro_voxel_auc"],
                   "val/macro_pointing_game": va_log["macro_pointing_game"],
                   "val/n_with_seg":          va_log["n_with_seg"]}
            history.append(rec)
            val_dice_by_epoch[epoch] = va_log["macro_voxel_auc"]
            print(f"[ep {epoch:02d}]  train loss {tr_log['loss']:.3f}  "
                  f"|  val loss {va_log['loss']:.3f}  "
                  f"macro_auc {va_log['macro_voxel_auc']:.3f}  "
                  f"macro_PG {va_log['macro_pointing_game']:.3f}  "
                  f"(n_with_seg={va_log['n_with_seg']})", flush=True)
            torch.save({"head": head.state_dict(), "optimizer": opt.state_dict(),
                        "epoch": epoch, "best_score": best_score,
                        "args": vars(args)}, ckpt_dir / "last.pt")
            cur_score = va_log["macro_voxel_auc"]
            if not (cur_score is None or math.isnan(cur_score)) and cur_score > best_score:
                best_score = cur_score
                torch.save({"head": head.state_dict(), "optimizer": opt.state_dict(),
                            "epoch": epoch, "best_score": best_score,
                            "args": vars(args)}, ckpt_dir / "best.pt")
                print(f"  [ckpt] new best (macro_voxel_auc={best_score:.3f}) -> best.pt")
                epochs_since_best = 0
            else:
                epochs_since_best += 1
                if args.patience > 0 and epochs_since_best >= args.patience:
                    print(f"  [early-stop] no val AUC improvement for {epochs_since_best} "
                          f"epochs (patience={args.patience}); stopping at epoch {epoch}", flush=True)
                    stopped_early = True
            if snapshot_probes and epoch in snap_epochs:
                try:
                    sals_per_class = _saliency_for_probes(head, snapshot_probes, device)
                    for p, sal_c in zip(snapshot_probes, sals_per_class):
                        # Reduce per-class to union view (max-over-classes)
                        # for the strip.
                        sals_by_probe[p.name][epoch] = sal_c.max(axis=0)
                    print(f"  [snap] cached saliency for epoch {epoch:02d}  "
                          f"({len(snapshot_probes)} probes)")
                except Exception as e:
                    print(f"  [snap] failed: {type(e).__name__}: {e}")
            if stopped_early:
                break
        print(f"[train] done in {(time.time()-t0)/60:.1f} min. "
              f"best macro_voxel_auc = {best_score:.3f}")
        best_path = ckpt_dir / "best.pt"
        if best_path.exists():
            ck = torch.load(best_path, map_location=device)
            head.load_state_dict(ck["head"])
            sc = ck.get("best_score")
            sc_str = f"{sc:.3f}" if isinstance(sc, (int, float)) else str(sc)
            print(f"[ckpt] reloaded best.pt for final eval (epoch={ck.get('epoch')}, "
                  f"best_score={sc_str})")

    # ---- final val eval (metrics + scores) ----
    va_log, va_arrays = evaluate(head, va_loader, loss_fn, device)
    print(f"[final-val] loss={va_log['loss']:.3f}  "
          f"macro_voxel_auc={va_log['macro_voxel_auc']:.3f}  "
          f"macro_pointing_game={va_log['macro_pointing_game']:.3f}  "
          f"(n={va_log['n_volumes']}, n_with_seg={va_log['n_with_seg']})")
    print(f"[final-val] per-class voxel AUC:")
    for c, name in enumerate(CATEGORIES):
        v = va_log["per_class_voxel_auc"][c]
        n_v = va_log["per_class_voxel_auc_n"][c]
        v_str = "  n/a" if v is None else f"{v:.3f}"
        print(f"            {c:2d}  {name:<40s}  AUC={v_str}  (n={n_v})")

    # Inter-class similarity figure -- THE diagnostic for class-specificity.
    sim_mean = va_arrays["inter_class_cosine_mean"]
    _save_inter_class_sim_figure(sim_mean, list(CATEGORIES),
                                 run_dir / "inter_class_similarity_val.png",
                                 title_suffix=f"val, n={va_log['n_volumes']}")
    print(f"[results] inter-class similarity figure -> "
          f"{run_dir / 'inter_class_similarity_val.png'}")

    # Compact .npz of per-volume per-class summary stats (NO voxel-level
    # tensors -- those would be GBs).
    np.savez_compressed(
        run_dir / f"scores_{args.val_source}.npz",
        per_class_max=va_arrays["per_class_max"].astype(np.float16),
        per_class_mean=va_arrays["per_class_mean"].astype(np.float16),
        per_volume_voxel_auc=va_arrays["per_volume_voxel_auc"],
        per_volume_pointing_game=va_arrays["per_volume_pointing_game"],
        y_present=va_arrays["y_present"],
        has_seg=va_arrays["has_seg"],
        per_class_voxel_auc=va_arrays["per_class_voxel_auc"],
        per_class_pointing_game=va_arrays["per_class_pointing_game"],
        inter_class_cosine_mean=va_arrays["inter_class_cosine_mean"],
        names=va_arrays["names"],
    )

    with open(run_dir / f"metrics_{args.val_source}.json", "w") as f:
        json.dump({
            "args": vars(args),
            "metrics_val": va_log,
            "splits": {"n_train": len(tr_ds), "n_train_with_seg": tr_with_seg,
                       "n_val": len(va_ds),   "n_val_with_seg":   va_with_seg,
                       "n_test_eligible": len(te_eligible),
                       "train_image_probes": [p.name for p in snapshot_probes],
                       "snapshot_epochs": snap_epochs},
            "categories": list(CATEGORIES),
            "head_out_dhw": list(HEAD_OUT_DHW),
            "history": history,
        }, f, indent=2)
    print(f"[results] saved -> {run_dir / f'metrics_{args.val_source}.json'}")

    # ---- write training/ figures (union-view per-epoch strips) ----
    if snapshot_probes:
        for p in snapshot_probes:
            stem = Path(p.name).stem
            sal_dict = sals_by_probe.get(p.name, {})
            if not sal_dict:
                print(f"[training-xai] no snapshots for {stem}; skipping strip")
                continue
            out_path = training_out / stem / "epochs.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _render_epoch_strip(p, sal_dict, out_path,
                                val_dice_by_epoch=val_dice_by_epoch)
            for e, sal in sal_dict.items():
                np.save(out_path.parent / f"epoch_{e:02d}.npy",
                        sal.astype(np.float32))
            print(f"[training-xai] {stem} -> {out_path}  "
                  f"(epochs={sorted(sal_dict.keys())})")

    # ---- write test/ figures (per-CLASS heatmaps on 5 unseen TEST scans) ----
    if not args.no_xai:
        if args.test_image_names:
            forced = [s.strip() if s.strip().endswith(".nii.gz") else s.strip() + ".nii.gz"
                      for s in args.test_image_names.split(",") if s.strip()]
            picks = [n for n in forced if n in te_eligible][: args.num_test_probes]
        else:
            picks = te_eligible[: args.num_test_probes]
        test_probes = _build_probes(picks, load_per_class_viz=True)
        if not test_probes:
            print("[test-xai] no probes selected -- skipping")
        else:
            test_out.mkdir(parents=True, exist_ok=True)
            print(f"[test-xai] rendering {len(test_probes)} TEST probes:")
            for p in test_probes:
                print(f"             {p.name}  ({CATEGORIES[p.target_class]})")
            test_results = render_spatial_head(
                head, test_probes, test_out, device,
                max_classes_per_scan=args.max_test_classes_per_scan,
            )
            # Per-scan per-class CSV (one row per (scan, class)).
            csv_path = test_out / "per_class_metrics.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(csv_path, "w") as f:
                f.write("image,class_idx,class,present,voxel_auc,pointing_hit,"
                        "max_prob,mean_prob\n")
                names_arr = test_results["per_scan_names"]
                pg = test_results["per_scan_pointing_game"]
                aucs = test_results["per_scan_voxel_auc"]
                mx = test_results["per_scan_max"]
                mn = test_results["per_scan_mean"]
                for i, n in enumerate(names_arr):
                    probe = test_probes[i]
                    present = (probe.label > 0.5)
                    for c in range(NUM_CLASSES):
                        au = aucs[i, c]
                        pgv = pg[i, c]
                        f.write(",".join([
                            n,
                            str(c),
                            CATEGORIES[c],
                            str(int(bool(present[c]))),
                            "" if not np.isfinite(au) else f"{au:.4f}",
                            "" if pgv < 0 else str(int(pgv)),
                            f"{mx[i, c]:.4f}",
                            f"{mn[i, c]:.4f}",
                        ]) + "\n")
            print(f"[test-xai] per-class CSV -> {csv_path}")

            # Compute + save TEST inter-class similarity figure (per-volume
            # average across the test probes' per-class heatmaps).
            sim_acc = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
            sim_cnt = 0
            head.eval()
            with torch.no_grad():
                for probe in test_probes:
                    p_probs = torch.sigmoid(head(probe.feats[None].to(device)))[0].cpu().numpy()
                    sim_acc += _inter_class_cosine(p_probs)
                    sim_cnt += 1
            sim_test = sim_acc / max(sim_cnt, 1)
            _save_inter_class_sim_figure(sim_test, list(CATEGORIES),
                                         test_out / "inter_class_similarity_test.png",
                                         title_suffix=f"test, n={sim_cnt}")
            print(f"[test-xai] inter-class similarity figure -> "
                  f"{test_out / 'inter_class_similarity_test.png'}")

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
    p.add_argument("--wd",           type=float, default=5e-2,
                   help="AdamW weight decay. Run9 bumps from 1e-4 -> 5e-2 to\n"
                        "                   regularise the small attention head.")
    p.add_argument("--workers",      type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--pos-weight",   type=float, default=8.0,
                   help="BCE pos_weight (run8 default 8.0; run7 used 30 which "
                        "produced broad blobby maps).")
    p.add_argument("--bce-weight",   type=float, default=1.0)
    p.add_argument("--dice-weight",  type=float, default=1.0)
    p.add_argument("--focal-gamma",  type=float, default=0.0,
                   help="Focal-BCE gamma. Run9 disables focal (was 2.0 in run8) -- "
                        "focal sharpens *confidence* not *location* and contributed "
                        "to run8's overfit. Sparsity loss replaces it.")
    p.add_argument("--peak-weight",  type=float, default=0.3,
                   help="Weight of the max-in-mask BCE term. Run8 used 1.0 which "
                        "was the dominant overfit lever (val/peak rose 0.09 -> 0.34).")
    p.add_argument("--sparse-weight", type=float, default=0.05,
                   help="Weight of the softmax-entropy sparsity regularizer on "
                        "positive-supervision (b, c) pairs. 0 disables.")
    p.add_argument("--head-dropout", type=float, default=0.2,
                   help="Dropout3d probability inside MaskClipHead (applied "
                        "channel-wise on the 18-class logit stack).")
    p.add_argument("--head-mode",    type=str,   default="zero_shot",
                   choices=["zero_shot", "finetune_proj", "finetune_full"],
                   help="zero_shot: text_latents + vis_proj_w frozen (only bias + "
                        "log_temp + upsampler train). finetune_proj: add zero-init "
                        "residual Linear(512, 512) on the value embedding. "
                        "finetune_full: text_latents and vis_proj_w become "
                        "trainable parameters (use very low LR).")
    p.add_argument("--head-init-bias", type=float, default=0.0,
                   help="Initial per-class bias added AFTER similarity * temp. "
                        "0.0 keeps initial sigmoid roughly centered (CT-CLIP "
                        "cosine sims are typically small, so initial logits are "
                        "in [-temp, +temp]).")
    p.add_argument("--ctclip-ckpt", type=str, default="",
                   help="Path to CT-CLIP_v2.pt. Default: "
                        f"{CTCLIP_DEFAULT_CKPT}.")
    p.add_argument("--prompt-template", type=str,
                   default="an axial chest CT showing {}",
                   help="Prompt template for class names. The class name (lowercased) "
                        "is substituted into {}.")
    p.add_argument("--text-max-length", type=int, default=64,
                   help="Tokenizer max_length for class-name prompts.")
    # Legacy run9 args (kept so old shell scripts still parse; unused in run10).
    p.add_argument("--head-key-dim", type=int,   default=128,
                   help="[legacy / unused in run10] kept for shell-script compat.")
    p.add_argument("--patience",     type=int,   default=5,
                   help="Early stopping: stop if val macro_voxel_auc fails to "
                        "improve for this many consecutive epochs. 0 disables.")
    p.add_argument("--neg-loss-weight", type=float, default=0.2,
                   help="Weight on per-(b,c) BCE for NEGATIVE supervision "
                        "(present[b,c]=False). Lower => sparse positives dominate. "
                        "0.0 disables negative supervision entirely.")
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
    p.add_argument("--num-train-probes", type=int, default=4,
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
    p.add_argument("--max-test-classes-per-scan", type=int, default=0,
                   help="Cap the number of per-class PNGs rendered per test scan. "
                        "0 = unlimited (render every GT-positive class).")
    p.add_argument("--build-mapping-only", action="store_true",
                   help="Build (or rebuild with --force-rebuild-mapping) the "
                        "finding_to_class.json mapping and exit. Use this after "
                        "editing _FINDING_RULES to inspect coverage.")
    p.add_argument("--force-rebuild-mapping", action="store_true",
                   help="With --build-mapping-only, ignore any existing "
                        "finding_to_class.json and rebuild from scratch.")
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
    _args = parse_args()
    if _args.build_mapping_only:
        build_finding_mapping(verbose=True, force=_args.force_rebuild_mapping)
        sys.exit(0)
    run(_args)
