"""
3dvit2.py
=========

Zero-shot multi-label classification on the ReXGroundingCT split of CT-RATE
using the **pretrained CT-CLIP (CTViT + BERT) classifier** directly. No
training at all -- we just run inference and compute the same metrics +
XAI maps that `3dvit.py` produces for the trained linear head.

Pipeline
--------
1. Stage 1 (one-time, run separately):
       python precompute_features.py --gpu 1
   Same shared CTViT feature cache as `3dvit.py` (24, 24, 24, 512) fp16.

2. Stage 2 (this script):
       python 3dvit2.py --gpu 1
   For every val volume we:
     * load cached features,
     * run CT-CLIP's image projection (`to_visual_latent`),
     * compare against the 18 pathology text prompts
       ("X is present." vs "X is not present."),
     * softmax over {present, absent} -> P(present) per class.
   We then compute AUROC/AP per class (same metric impl as `3dvit.py`).

Zero-shot scoring
-----------------
Following CT-CLIP's `scripts/zero_shot.py`:
    img_feats = CTViT(volume)                   # (1, 24, 24, 24, 512)   <-- cached
    img_mean  = img_feats.mean(dim=1)           # (1, 24, 24, 512)       <-- temporal mean
    img_flat  = img_mean.reshape(1, -1)         # (1, 294912)
    z_img     = l2norm(to_visual_latent(img_flat))            # (1, 512)
    z_txt[c]  = l2norm(to_text_latent(BERT(prompt)[:, 0]))    # (2, 512) per class
    sim       = (z_img @ z_txt[c].T) * exp(temperature)       # (1, 2)
    P_present = softmax(sim, dim=-1)[..., 0]                  # in (0, 1)
We use logit = sim[present] - sim[absent] as the "classifier logit" for
gradients (a strictly monotone transform of P_present, equivalent under
AUROC/AP).

Splits / labels
---------------
Identical to `3dvit.py`:
  * `--val-source rex80` (default): patient-grouped 80/20 split of the full
    ReXGroundingCT pool. We score the val half (~632 vols) -- the train half
    is irrelevant here (no training).
  * `--val-source ctrate`: full leakage-filtered CT-RATE valid (~2062 vols).
  * `--val-source rexgrounding`: legacy ReXGroundingCT 50-vol val.
Labels: CT-RATE multi_abnormality_labels (18 pathology classes).

XAI
---
Seven saliency methods, all applied to the zero-shot classifier
(cached features -> per-class logits). All XAI code is inlined here.

  * `pool`        : class-agnostic latent-contribution magnitude (analog of
                    3dvit.py's `head_attention`).
  * `filip`       : fine-grained text–image similarity per spatial token --
                    decomposes CT-CLIP's own contrastive logit into per-(t,h,w)
                    contributions. Model-native, class-specific, no gradients.
  * `gradcam`     : Grad-CAM-style Σ_c ReLU(∂y/∂f_c) * f_c .
  * `smoothgrad`  : |∂y/∂f| averaged over N Gaussian-noised copies of feats.
  * `ig`          : integrated gradients with zero baseline.
  * `eg`          : expected gradients (IG with dataset-mean baseline).
                    Zero is not "absence" after a non-linear encoder; the
                    mean baseline is more faithful.
  * `occlusion`   : zero a 4³4³4 cube of features, measure drop in class-c
                    logit. 216 forwards per probe.

Snapshots
---------
All outputs land under `run3/` (override with --out-dir). Layout:
    run3/
      metrics_<val_source>.json
      scores_<val_source>.npz
      xai/
        pool/        final.png   + per-probe .npy raw saliencies
        filip/       final.png   + .npy        (NEW)
        gradcam/     final.png   + .npy
        smoothgrad/  final.png   + .npy        (NEW)
        ig/          final.png   + .npy
        eg/          final.png   + .npy        (NEW)
        occlusion/   final.png   + .npy

Visualization differences vs `xai_callbacks.py`:
  * full CT resized (not center-cropped) so the whole chest is visible;
  * slice indices chosen at the saliency peak per axis (axial / coronal /
    sagittal) instead of fixed 30 / 50 / 70 % fractions;
  * heatmaps use `turbo` with **per-pixel alpha = saliency value** (low
    saliency = fully transparent), avoiding the "all-blue" wash from
    `jet + alpha=0.45`;
  * raw and overlay views are shown side-by-side per probe;
  * 3D Gaussian smoothing on the upsampled (24,24,24) saliency so the map
    is no longer blocky;
  * each row labelled with probe filename, target class, P(present), and
    all positive ground-truth labels.

CLI
---
    python 3dvit2.py --gpu 1
    python 3dvit2.py --gpu 1 --no-xai
    python 3dvit2.py --gpu 1 --smoke-test
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import textwrap
import time

# Disable HF's parallel transfer helper (same rationale as 3dvit.py).
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **k): return x


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_THIS_DIR       = Path(__file__).resolve().parent
_CUSTOMVLM_DIR = Path(__file__).resolve().parents[2] / "ct-clip-report-projector"
_CTCLIP_REPO = Path("local/third-party/ct-clip").resolve()

# Make the CT-CLIP source packages importable (they are not pip-installed
# globally; the egg-info shipped in the repo is for a parent dir that
# resolves to a *namespace* package, which doesn't expose CTViT).
for sub in ("transformer_maskgit", "CT_CLIP"):
    p = _CTCLIP_REPO / sub
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SHARED_FEATURE_CACHE = _CUSTOMVLM_DIR / "feature_cache"
CTCLIP_CKPT          = _CUSTOMVLM_DIR / "checkpoints/CT-RATE/models/CT-CLIP-Related/CT-CLIP_v2.pt"

_M3D_PATH = _THIS_DIR.parent.parent / "m3dlamed" / "m3dlamed.py"
_spec = importlib.util.spec_from_file_location("_m3d_io", str(_M3D_PATH))
_m3d_io = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m3d_io)
DATASET_JSON   = _m3d_io.DATASET_JSON
load_ct_volume = _m3d_io.load_ct_volume

# Ground-truth ReXGroundingCT segmentations (used for the XAI overlay so that
# the user can SEE whether the saliency falls on the annotated lesion).
CHESTCT_DIR        = _THIS_DIR.parent.parent.parent / "chestctdataset"
CHESTCT_DATASET_JSON = CHESTCT_DIR / "dataset.json"
CHESTCT_SEG_DIR    = CHESTCT_DIR / "segmentations"

# All outputs of this script land under RUN_DIR (configurable via --out-dir).
# Layout:
#   <RUN_DIR>/
#     metrics_<val_source>.json
#     scores_<val_source>.npz
#     xai/
#       pool/      final.png  + final.npy (per probe)
#       gradcam/   final.png  + final.npy
#       ig/        final.png  + final.npy
#       occlusion/ final.png  + final.npy
RUN_DIR = _THIS_DIR / "run3"

# CT-RATE multi-abnormality labels (18 real pathology classes, same as 3dvit.py).
CATEGORIES: List[str] = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]
NUM_CLASSES = len(CATEGORIES)

CTRATE_REPO = "ibrahimhamamci/CT-RATE"
CTRATE_LABEL_FILES = (
    "dataset/multi_abnormality_labels/train_predicted_labels.csv",
    "dataset/multi_abnormality_labels/valid_predicted_labels.csv",
)

# CTViT spatial token grid (T, H, W) and channel dim -- must match CT-CLIP v2.
GRID = (24, 24, 24)
NUM_TOKENS = GRID[0] * GRID[1] * GRID[2]
EMBED_DIM  = 512

# CT-CLIP v2 config (matches scripts/run_zero_shot.py and customvlm.py).
CT_INPUT_DEPTH    = 240
CT_INPUT_HW       = 480
CT_PATCH_HW       = 20
CT_PATCH_TEMPORAL = 10
DIM_LATENT        = 512
DIM_IMAGE_FLAT    = (CT_INPUT_HW // CT_PATCH_HW) ** 2 * EMBED_DIM   # 24*24*512 = 294912

BERT_REPO = "microsoft/BiomedVLP-CXR-BERT-specialized"


# ===========================================================================
# Dataset + split logic (verbatim from 3dvit.py)
# ===========================================================================
_LABEL_CACHE: Optional[Dict[str, np.ndarray]] = None


def _load_ctrate_labels() -> Dict[str, np.ndarray]:
    global _LABEL_CACHE
    if _LABEL_CACHE is not None:
        return _LABEL_CACHE
    frames = []
    for fn in CTRATE_LABEL_FILES:
        p = hf_hub_download(repo_id=CTRATE_REPO, filename=fn, repo_type="dataset")
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["VolumeName"])
    missing_cols = [c for c in CATEGORIES if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"CT-RATE CSV is missing expected columns: {missing_cols}")
    df = df.set_index("VolumeName")[CATEGORIES].astype(np.float32)
    _LABEL_CACHE = {name: row.values.copy() for name, row in df.iterrows()}
    print(f"[labels] loaded CT-RATE pathology labels for {len(_LABEL_CACHE)} volumes "
          f"({NUM_CLASSES} classes)")
    return _LABEL_CACHE


def _multi_hot(name: str, labels: Dict[str, np.ndarray]) -> np.ndarray:
    v = labels.get(name)
    if v is None:
        return np.zeros(NUM_CLASSES, dtype=np.float32)
    return v.astype(np.float32, copy=True)


def _load_split(split: str) -> List[Dict]:
    with open(DATASET_JSON) as f:
        data = json.load(f)
    return data[split]


def _patient_id(name: str) -> str:
    p = name.split("_")
    return f"{p[0]}_{p[1]}"


def _dedup_keep_first(items: List[Dict]) -> List[Dict]:
    seen, out = set(), []
    for it in items:
        nm = it["name"]
        if nm in seen:
            continue
        seen.add(nm)
        out.append(it)
    return out


def get_ctrate_clean_val_names() -> List[str]:
    cache_path = _THIS_DIR / "ctrate_clean_val_names.json"
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)
    train_pats = {_patient_id(it["name"]) for it in _load_split("train")}
    val_csv_path = hf_hub_download(
        repo_id=CTRATE_REPO,
        filename="dataset/multi_abnormality_labels/valid_predicted_labels.csv",
        repo_type="dataset",
    )
    val_names = pd.read_csv(val_csv_path)["VolumeName"].tolist()
    clean = [n for n in val_names if _patient_id(n) not in train_pats]
    with open(cache_path, "w") as f:
        json.dump(clean, f)
    return clean


_REX80_CACHE: Optional[Dict[str, List[str]]] = None


def get_rex80_split(seed: int = 42, train_frac: float = 0.8) -> Dict[str, List[str]]:
    """Same patient-grouped 80/20 split as 3dvit.py (reads `rex80_split.json` if present)."""
    global _REX80_CACHE
    if _REX80_CACHE is not None:
        return _REX80_CACHE
    cache_path = _THIS_DIR / "rex80_split.json"
    if cache_path.exists():
        with open(cache_path) as f:
            _REX80_CACHE = json.load(f)
        return _REX80_CACHE
    pool_items = _dedup_keep_first(_load_split("train") + _load_split("val"))
    pool_names = [it["name"] for it in pool_items]
    pats = sorted({_patient_id(n) for n in pool_names})
    rng = random.Random(seed)
    rng.shuffle(pats)
    n_tr = int(train_frac * len(pats))
    tr_pats = set(pats[:n_tr])
    tr = [n for n in pool_names if _patient_id(n) in tr_pats]
    va = [n for n in pool_names if _patient_id(n) not in tr_pats]
    _REX80_CACHE = {"train": tr, "val": va}
    with open(cache_path, "w") as f:
        json.dump(_REX80_CACHE, f)
    return _REX80_CACHE


class CachedFeatureDataset(Dataset):
    """Same as 3dvit.py: reads cached (24,24,24,512) fp16 features per volume."""

    def __init__(self, split: str, cache_dir: Path = SHARED_FEATURE_CACHE,
                 max_samples: Optional[int] = None,
                 labels: Optional[Dict[str, np.ndarray]] = None,
                 val_source: str = "rex80"):
        if labels is None:
            labels = _load_ctrate_labels()
        self.labels = labels
        if val_source == "rex80":
            names = get_rex80_split()[split]
            items = [{"name": n} for n in names]
            print(f"[data] val_source=rex80 split={split}: {len(items)} volumes")
        elif split == "val" and val_source == "ctrate":
            names = get_ctrate_clean_val_names()
            items = [{"name": n} for n in names]
            print(f"[data] val_source=ctrate -> {len(items)} candidate volumes "
                  f"(patient-leakage filtered)")
        else:
            items = _dedup_keep_first(_load_split(split))
        kept, dropped_cache, dropped_label = [], 0, 0
        for it in items:
            stem = Path(it["name"]).stem
            if not (cache_dir / f"{stem}.npz").exists():
                dropped_cache += 1
                continue
            if it["name"] not in labels:
                dropped_label += 1
                continue
            kept.append(it)
        if dropped_cache:
            print(f"[data] {split}: {dropped_cache} volumes have no cached features "
                  f"-- run `python precompute_features.py` to extract them.")
        if dropped_label:
            print(f"[data] {split}: {dropped_label} volumes have no CT-RATE labels (dropped).")
        if max_samples is not None:
            kept = kept[:max_samples]
        self.items = kept
        self.cache_dir = cache_dir
        self.split = split

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        name = it["name"]
        stem = Path(name).stem
        with np.load(self.cache_dir / f"{stem}.npz") as nz:
            arr = nz["feats"].copy()                             # (24,24,24,512) fp16
        x = torch.from_numpy(arr).float()
        y = torch.from_numpy(_multi_hot(name, self.labels))
        return x, y, name


# ===========================================================================
# Zero-shot classifier: cached features -> 18 logits
# ===========================================================================
def _build_full_ctclip(device: torch.device) -> "CTCLIP":  # noqa: F821
    """Construct the full CT-CLIP model and load v2 weights."""
    from transformer_maskgit import CTViT
    from ct_clip import CTCLIP
    from transformers import BertTokenizer, BertModel

    tokenizer = BertTokenizer.from_pretrained(BERT_REPO, do_lower_case=True)
    text_encoder = BertModel.from_pretrained(BERT_REPO)
    text_encoder.resize_token_embeddings(len(tokenizer))

    image_encoder = CTViT(
        dim=EMBED_DIM,
        codebook_size=8192,
        image_size=CT_INPUT_HW,
        patch_size=CT_PATCH_HW,
        temporal_patch_size=CT_PATCH_TEMPORAL,
        spatial_depth=4,
        temporal_depth=4,
        dim_head=32,
        heads=8,
    )

    clip = CTCLIP(
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        dim_image=DIM_IMAGE_FLAT,
        dim_text=768,
        dim_latent=DIM_LATENT,
        extra_latent_projection=False,
        use_mlm=False,
        downsample_image_embeds=False,
        use_all_token_embeds=False,
    )

    if not CTCLIP_CKPT.exists():
        raise FileNotFoundError(
            f"CT-CLIP weights not found at {CTCLIP_CKPT}. "
            "Run: hf download ibrahimhamamci/CT-RATE --repo-type dataset "
            "--include 'models/CT-CLIP-Related/CT-CLIP_v2.pt' "
            "--local-dir 3dxai/customvlm/checkpoints/CT-RATE"
        )
    sd = torch.load(str(CTCLIP_CKPT), map_location="cpu", weights_only=False)
    missing, unexpected = clip.load_state_dict(sd, strict=False)
    print(f"  [CTCLIP] loaded checkpoint  missing={len(missing)}  unexpected={len(unexpected)}")
    clip.to(device).eval()
    for p in clip.parameters():
        p.requires_grad_(False)
    return clip


class CTClipZeroShotClassifier(nn.Module):
    """`feats (B, 24, 24, 24, 512) -> logits (B, 18)`.

    Implements CT-CLIP's zero-shot scoring path on top of CACHED CTViT
    features, so we can skip the heavy 3D vision tower at inference time
    and also differentiate through the projection for XAI.

    Logit definition
    ----------------
    For each pathology c we tokenize two prompts:
        "<class> is present."  and  "<class> is not present."
    Their projected & l2-normalised latents form z_text[c] of shape (2, D).
    Given an image latent z_img (B, D):
        sim   = (z_img @ z_text[c].T) * temperature.exp()    # (B, 2)
        logit = sim[..., 0] - sim[..., 1]                    # P(present) > 0.5 <=> logit > 0
    This is a monotone transform of softmax(sim)[..., 0] so it preserves the
    ranking metrics (AUROC / AP).
    """

    def __init__(self, ctclip, categories: Sequence[str], device: torch.device,
                 prompt_present: str = "{} is present.",
                 prompt_absent:  str = "{} is not present."):
        super().__init__()
        self.ctclip = ctclip
        self.categories = list(categories)
        self.device = device
        self.embed_dim = EMBED_DIM

        # Precompute and cache (per-class) text latents.
        tok = ctclip.tokenizer
        text_lats = []
        with torch.no_grad():
            for cat in self.categories:
                prompts = [prompt_present.format(cat), prompt_absent.format(cat)]
                t = tok(prompts, return_tensors="pt", padding="max_length",
                        truncation=True, max_length=512).to(device)
                hidden = ctclip.text_transformer(t.input_ids,
                                                 attention_mask=t.attention_mask)[0]
                cls = hidden[:, 0, :]                                  # (2, 768)
                tl = ctclip.to_text_latent(cls)                        # (2, dim_latent)
                tl = F.normalize(tl, dim=-1)
                text_lats.append(tl)
        self.register_buffer("text_latents", torch.stack(text_lats, dim=0))  # (C, 2, D)
        print(f"  [zero-shot] precomputed text latents: {tuple(self.text_latents.shape)}")

        # spatial-attention hook (analog of head.last_attn for XAI)
        self.record_attn: bool = False
        self._last_attn: Optional[torch.Tensor] = None

    def _image_latents(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, 24, 24, 24, 512) -> (B, dim_latent) l2-normed."""
        # CT-CLIP collapses the temporal axis by mean and flattens (H, W, C).
        x = feats.mean(dim=1)                            # (B, 24, 24, 512)
        x = x.reshape(x.shape[0], -1)                    # (B, 294912)
        z = self.ctclip.to_visual_latent(x)              # (B, dim_latent)
        return F.normalize(z, dim=-1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        z = self._image_latents(feats)                                       # (B, D)
        temp = self.ctclip.temperature.exp()
        # sims: (B, C, 2)  -- present / absent.
        sims = torch.einsum("bd,cpd->bcp", z, self.text_latents) * temp
        logits = sims[..., 0] - sims[..., 1]                                 # (B, C)

        if self.record_attn:
            # Class-agnostic pool saliency: per-(H,W) contribution magnitude of
            # the temporal-mean features to z_img, broadcast back over T.
            # detach: this is just for logging, no grads needed.
            with torch.no_grad():
                B = feats.shape[0]
                x_mean = feats.mean(dim=1)                                   # (B, 24, 24, 512)
                # to_visual_latent is a Linear(294912, D); rows of its weight,
                # reshaped to (D, 24, 24, 512), give per-spatial contribution.
                W = self.ctclip.to_visual_latent.weight                       # (D, 294912)
                W_re = W.view(W.shape[0], GRID[1], GRID[2], EMBED_DIM)        # (D, H, W, C)
                # contrib[b, h, w, d] = sum_c W_re[d, h, w, c] * x_mean[b, h, w, c]
                contrib = torch.einsum("dhwc,bhwc->bhwd", W_re, x_mean)       # (B, H, W, D)
                spatial = contrib.norm(dim=-1)                                # (B, H, W)
                # broadcast back over T
                attn = spatial.unsqueeze(1).expand(B, GRID[0], GRID[1], GRID[2])
                self._last_attn = attn.contiguous()
        return logits

    @property
    def last_attn(self) -> Optional[torch.Tensor]:
        return self._last_attn


# ===========================================================================
# Metrics (verbatim from 3dvit.py)
# ===========================================================================
def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _ap_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp_cum = np.cumsum(yt)
    precision = tp_cum / np.arange(1, len(yt) + 1)
    return float((precision * yt).sum() / yt.sum())


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    aurocs, aps = [], []
    for c in range(y_true.shape[1]):
        a = _auroc_binary(y_true[:, c], y_score[:, c])
        p = _ap_binary(y_true[:, c], y_score[:, c])
        out[f"auroc/{CATEGORIES[c]}"] = a
        out[f"ap/{CATEGORIES[c]}"] = p
        if not math.isnan(a): aurocs.append(a)
        if not math.isnan(p): aps.append(p)
    out["auroc/macro"] = float(np.mean(aurocs)) if aurocs else float("nan")
    out["ap/macro"]    = float(np.mean(aps))    if aps    else float("nan")
    out["ap/micro"]    = _ap_binary(y_true.reshape(-1), y_score.reshape(-1))
    return out


# ===========================================================================
# XAI -- all four methods, inlined (mirror xai_callbacks.py) with overhauled
# visualization (orthogonal views, salient slice selection, per-pixel alpha).
# ===========================================================================
# Larger render volume than xai_callbacks.py (was 96x192x192, center-cropped),
# so the *whole* chest is visible (we resize, not crop).
VIZ_DHW = (160, 256, 256)

# Canonical CT-CLIP input shape (D, H, W). Features are produced from a volume
# of this exact shape, so saliency ↔ image alignment ONLY works in this space.
CTCLIP_DHW = (CT_INPUT_DEPTH, CT_INPUT_HW, CT_INPUT_HW)   # (240, 480, 480)


def _ctclip_crop_pad(arr_hwd: np.ndarray, fill: float) -> np.ndarray:
    """Mirror CT-CLIP's center-crop / constant-pad to (H=480, W=480, D=240).

    Operates on a (H, W, D) array (same axis order as `load_ct_volume` and as
    the raw ReXGroundingCT segmentation files). Returns (H, W, D) at the
    target shape. This is the **exact same** spatial transform CT-CLIP applies
    before feature extraction, so volumes/segs that go through this match the
    saliency grid 1:1.
    """
    target = (CT_INPUT_HW, CT_INPUT_HW, CT_INPUT_DEPTH)        # (480, 480, 240)
    h, w, d = arr_hwd.shape
    th, tw, td = target
    h_s = max((h - th) // 2, 0); h_e = min(h_s + th, h)
    w_s = max((w - tw) // 2, 0); w_e = min(w_s + tw, w)
    d_s = max((d - td) // 2, 0); d_e = min(d_s + td, d)
    arr = arr_hwd[h_s:h_e, w_s:w_e, d_s:d_e]
    pad_h_b = (th - arr.shape[0]) // 2; pad_h_a = th - arr.shape[0] - pad_h_b
    pad_w_b = (tw - arr.shape[1]) // 2; pad_w_a = tw - arr.shape[1] - pad_w_b
    pad_d_b = (td - arr.shape[2]) // 2; pad_d_a = td - arr.shape[2] - pad_d_b
    return np.pad(arr, ((pad_h_b, pad_h_a), (pad_w_b, pad_w_a), (pad_d_b, pad_d_a)),
                  mode="constant", constant_values=fill)


def _preview_volume(name: str, target_dhw: Tuple[int, int, int] = VIZ_DHW) -> np.ndarray:
    """Load CT, mirror CT-CLIP's center-crop+pad to (480,480,240), then resize
    for display to `target_dhw`. Returns (D, H, W) fp32 in ~[-1, 1].

    Why the crop+pad? Cached features come from the CT-CLIP preprocessor which
    DOES center-crop+pad (no spatial resize). If we instead resized the raw
    volume to display size, the saliency would be mapped to the wrong XY
    positions for any volume whose raw shape is not 480×480×240. By going
    through the same crop+pad first we guarantee that saliency aligns with
    the visible anatomy.
    """
    vol = load_ct_volume(name)                  # (H, W, D) raw HU
    vol = np.clip(vol, -1000.0, 1000.0)
    vol = _ctclip_crop_pad(vol, fill=-1000.0)   # (480, 480, 240) -- canonical CT-CLIP frame
    vol = np.transpose(vol, (2, 0, 1))          # (D=240, H=480, W=480)
    t = torch.from_numpy(vol.astype(np.float32))[None, None]
    t = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    return (t[0, 0].numpy() / 1000.0).astype(np.float32)


# --- ReXGroundingCT GT helpers (per-finding segmentation overlay) ---------
_CHESTCT_INDEX: Optional[Dict[str, Dict]] = None


def _build_chestct_index() -> Dict[str, Dict]:
    """Map volume_name -> entry dict from `chestctdataset/dataset.json`."""
    global _CHESTCT_INDEX
    if _CHESTCT_INDEX is not None:
        return _CHESTCT_INDEX
    idx: Dict[str, Dict] = {}
    if CHESTCT_DATASET_JSON.exists():
        with open(CHESTCT_DATASET_JSON) as f:
            data = json.load(f)
        for split in ("train", "val", "test"):
            for entry in data.get(split, []):
                if isinstance(entry, dict) and "name" in entry:
                    idx[entry["name"]] = entry
    _CHESTCT_INDEX = idx
    return idx


def _load_gt_segmentation(name: str, target_dhw: Tuple[int, int, int] = VIZ_DHW
                          ) -> Optional[Tuple[np.ndarray, List[str]]]:
    """Return (gt_mask in display frame (D,H,W) bool, list of finding strings)
    if a ReXGroundingCT segmentation exists for `name`, else None.

    The seg file has shape (F, H, W, D). We take the union over all findings
    (any finding -> 1), apply the same CT-CLIP center-crop+pad, then resize to
    the display grid with nearest-neighbour.
    """
    import nibabel as nib   # local import: keep optional
    seg_path = CHESTCT_SEG_DIR / name
    if not seg_path.exists():
        return None
    try:
        seg = nib.load(str(seg_path)).get_fdata()          # (F, H, W, D)
    except Exception:
        return None
    if seg.ndim != 4:
        return None
    union_hwd = (seg.sum(axis=0) > 0).astype(np.float32)   # (H, W, D)
    union_hwd = _ctclip_crop_pad(union_hwd, fill=0.0)      # canonical frame
    union_dhw = np.transpose(union_hwd, (2, 0, 1))         # (D, H, W)
    t = torch.from_numpy(union_dhw)[None, None]
    t = F.interpolate(t, size=target_dhw, mode="nearest")
    mask = (t[0, 0].numpy() > 0.5)

    entry = _build_chestct_index().get(name, {})
    findings = entry.get("findings", {})
    texts = [findings[k] for k in sorted(findings.keys(), key=lambda s: int(s))]
    return mask, texts


def pool_saliency(classifier: CTClipZeroShotClassifier, feats: torch.Tensor,
                  grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """Class-agnostic analog of 3dvit.py's `head_attention`. See classifier docs."""
    classifier.eval()
    was_recording = classifier.record_attn
    classifier.record_attn = True
    with torch.no_grad():
        _ = classifier(feats)
    classifier.record_attn = was_recording
    attn = classifier.last_attn                # (B, T, H, W)
    return attn.detach()


def gradcam_features(classifier: nn.Module, feats: torch.Tensor, target_class: int,
                     grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """Grad-CAM-style on the spatial grid: Σ_c relu(∂y/∂f_c) * f_c , summed over channels."""
    classifier.eval()
    feats = feats.detach().clone().requires_grad_(True)
    logits = classifier(feats)
    target = logits[:, target_class].sum()
    grads = torch.autograd.grad(target, feats, retain_graph=False, create_graph=False)[0]
    weights = grads.mean(dim=(1, 2, 3), keepdim=True)            # (B, 1, 1, 1, C)
    cam = F.relu((weights * feats).sum(dim=-1))                  # (B, T, H, W)
    return cam.detach()


def integrated_gradients_features(classifier: nn.Module, feats: torch.Tensor, target_class: int,
                                  steps: int = 16,
                                  grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """Integrated gradients in feature space; zero-feature baseline."""
    classifier.eval()
    feats = feats.detach()
    baseline = torch.zeros_like(feats)
    diff = feats - baseline
    accum = torch.zeros_like(feats)
    for s in range(steps):
        a = (s + 0.5) / steps                                    # midpoint
        x = (baseline + a * diff).requires_grad_(True)
        logits = classifier(x)
        target = logits[:, target_class].sum()
        g = torch.autograd.grad(target, x)[0]
        accum = accum + g
    ig = (diff * accum / steps)                                  # (B, T, H, W, C)
    return ig.abs().sum(dim=-1).detach()                         # (B, T, H, W)


def occlusion_features(classifier: nn.Module, feats: torch.Tensor, target_class: int,
                       cube: Tuple[int, int, int] = (4, 4, 4),
                       stride: Tuple[int, int, int] = (4, 4, 4),
                       grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """Slide a zero cube over the (T,H,W) grid; record drop in class logit."""
    classifier.eval()
    feats = feats.detach()
    B = feats.shape[0]
    with torch.no_grad():
        base_logits = classifier(feats)
        base = base_logits[:, target_class]
    sal = torch.zeros((B, *grid), device=feats.device)
    counts = torch.zeros_like(sal)
    T, H, W = grid
    cd, ch, cw = cube
    sd, sh, sw = stride
    with torch.no_grad():
        for tt in range(0, T, sd):
            for hh in range(0, H, sh):
                for ww in range(0, W, sw):
                    perturbed = feats.clone()
                    t1 = min(tt + cd, T); h1 = min(hh + ch, H); w1 = min(ww + cw, W)
                    perturbed[:, tt:t1, hh:h1, ww:w1, :] = 0.0
                    logits = classifier(perturbed)
                    drop = (base - logits[:, target_class]).clamp(min=0.0)
                    sal[:, tt:t1, hh:h1, ww:w1] += drop.view(B, 1, 1, 1)
                    counts[:, tt:t1, hh:h1, ww:w1] += 1.0
    return (sal / counts.clamp(min=1.0)).detach()


# ---------------------------------------------------------------------------
# NEW saliency methods specific to CT-CLIP (all model-native, no internal hooks).
# ---------------------------------------------------------------------------
def filip_similarity(classifier: "CTClipZeroShotClassifier", feats: torch.Tensor,
                     target_class: int,
                     grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """Fine-grained (FILIP-style) text–image similarity per spatial token.

    Decomposition
    -------------
    CT-CLIP's image latent is  z = W @ vec(mean_t(feats)) ,
    where W : (D_lat, 24*24*512) and the temporal mean is a uniform sum.
    Reshape W into (D_lat, H, W, C). Then the *image-text similarity at
    class c* equals (l2 normalisation aside, treated as a per-image scalar):

        sim_c  =  sum_{h,w,c_ch}  (sum_t feats[t,h,w,c_ch] / T)
                                  *  ( sum_d  W[d,h,w,c_ch] * t_c[d] )

    Define M_c[h,w,c_ch] := sum_d W[d,h,w,c_ch] * t_c[d].
    Then the per-token contribution to sim_c is

        contrib_c[t, h, w] = feats[t, h, w, :] . M_c[h, w, :] / T

    We compute M for the contrastive logit (M_present - M_absent), so the
    output is the per-token contribution to  logit_c = sim_present - sim_absent.
    Negative contributions = evidence AGAINST the class; we take ReLU to
    show evidence FOR the class (consistent with Grad-CAM convention).

    Returns (B, T, H, W).
    """
    classifier.eval()
    feats = feats.detach()
    T, H, W = grid
    C = feats.shape[-1]

    # Reshape to_visual_latent weight to per-spatial-token contribution.
    W_lin = classifier.ctclip.to_visual_latent.weight       # (D_lat, H*W*C)
    D_lat = W_lin.shape[0]
    W_re = W_lin.view(D_lat, H, W, C)                        # (D, H, W, C)

    t_c = classifier.text_latents[target_class]              # (2, D)  present / absent
    diff = t_c[0] - t_c[1]                                   # (D,)  contrastive direction
    M = torch.einsum("d,dhwc->hwc", diff, W_re)              # (H, W, C)

    temp = classifier.ctclip.temperature.exp()
    # contrib[b, t, h, w] = feats[b, t, h, w, :] . M[h, w, :]  (sum over channels)
    contrib = torch.einsum("bthwc,hwc->bthw", feats, M)
    contrib = contrib * (temp / T)                           # match z=mean(t)*temp
    return F.relu(contrib).detach()


def smoothgrad_features(classifier: nn.Module, feats: torch.Tensor, target_class: int,
                        n_samples: int = 16, noise_sigma: float = 0.15,
                        grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """SmoothGrad: average |dy/dfeats| over `n_samples` Gaussian-noised copies.

    noise_sigma is in units of the per-feature standard deviation of the input
    (computed per call), so the same sigma works across volumes.
    """
    classifier.eval()
    feats = feats.detach()
    std = feats.detach().std().clamp_min(1e-6).item()
    sigma = noise_sigma * std
    accum = torch.zeros_like(feats)
    for _ in range(n_samples):
        x = (feats + torch.randn_like(feats) * sigma).requires_grad_(True)
        logits = classifier(x)
        target = logits[:, target_class].sum()
        g = torch.autograd.grad(target, x)[0]
        accum = accum + g.abs()
    accum = accum / n_samples                                # (B, T, H, W, C)
    return accum.sum(dim=-1).detach()                        # (B, T, H, W)


def expected_gradients_features(classifier: nn.Module, feats: torch.Tensor, target_class: int,
                                baseline: torch.Tensor, steps: int = 16,
                                grid: Tuple[int, int, int] = GRID) -> torch.Tensor:
    """Integrated gradients with a *dataset-mean* baseline (a.k.a. Expected
    Gradients with a single reference). Zero-baseline IG is misleading after a
    non-linear encoder because zero is not "no information"; the per-channel
    mean feature is a much more neutral reference.

    baseline: (C,) or (T, H, W, C) tensor (per-channel mean of cached training feats).
    """
    classifier.eval()
    feats = feats.detach()
    if baseline.dim() == 1:
        base = baseline.to(feats.device, dtype=feats.dtype) \
                       .view(1, 1, 1, 1, -1).expand_as(feats).contiguous()
    elif baseline.dim() == 4:
        base = baseline.to(feats.device, dtype=feats.dtype) \
                       .unsqueeze(0).expand_as(feats).contiguous()
    else:
        raise ValueError(f"baseline shape {tuple(baseline.shape)} not supported")
    diff = feats - base
    accum = torch.zeros_like(feats)
    for s in range(steps):
        a = (s + 0.5) / steps
        x = (base + a * diff).requires_grad_(True)
        logits = classifier(x)
        target = logits[:, target_class].sum()
        g = torch.autograd.grad(target, x)[0]
        accum = accum + g
    eg = diff * accum / steps                                # (B, T, H, W, C)
    return eg.abs().sum(dim=-1).detach()                     # (B, T, H, W)


def compute_feature_mean_baseline(ds: "CachedFeatureDataset",
                                   max_samples: int = 256) -> torch.Tensor:
    """Per-channel mean over a sample of cached feature volumes, shape (C,).

    Used as the neutral baseline for Expected Gradients. Capped at 256 vols
    because the per-channel mean stabilises quickly and we don't want to add
    minutes of I/O just for the baseline.
    """
    n = min(len(ds), max_samples)
    if n == 0:
        return torch.zeros(EMBED_DIM)
    accum = torch.zeros(EMBED_DIM, dtype=torch.float64)
    for i in range(n):
        x, _, _ = ds[i]                          # (T, H, W, C) fp32
        accum += x.reshape(-1, EMBED_DIM).double().mean(dim=0)
    return (accum / n).float()


# --- visualization helpers ---
def _normalise01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < eps:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _upsample_to_volume(saliency: np.ndarray, target_dhw: Tuple[int, int, int]) -> np.ndarray:
    t = torch.from_numpy(saliency.astype(np.float32))[None, None]
    up = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    return up[0, 0].numpy()


def _gaussian_smooth_3d(v: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Cheap separable 3D gaussian (no scipy dependency)."""
    if sigma <= 0:
        return v
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    k = k / k.sum()
    # apply along each axis via 1d conv (use torch for speed/correctness)
    t = torch.from_numpy(v.astype(np.float32))[None, None]   # (1,1,D,H,W)
    kt = torch.from_numpy(k).view(1, 1, -1)
    for axis in (2, 3, 4):                                   # D, H, W
        # reshape so the chosen axis is last, conv along it
        perm = [0, 1, axis] + [a for a in (2, 3, 4) if a != axis]
        t2 = t.permute(perm).contiguous()
        shape = t2.shape
        t2 = t2.view(1, 1, shape[2], -1).transpose(2, 3).contiguous().view(-1, 1, shape[2])
        t2 = F.conv1d(t2, kt, padding=radius)
        t2 = t2.view(shape[0], shape[1], shape[3], shape[4], shape[2]).permute(0, 1, 4, 2, 3)
        # invert permutation
        inv = [0, 1] + [perm.index(a) for a in (2, 3, 4)]
        t = t2.permute(inv).contiguous()
    return t[0, 0].numpy()


def _ct_window(slice2d: np.ndarray) -> np.ndarray:
    return (slice2d.clip(-1.0, 1.0) + 1.0) * 0.5


def _argmax_axis(sal_vol: np.ndarray, axis: int) -> int:
    """Index along `axis` where the per-slice saliency mass is maximal."""
    other = tuple(a for a in range(sal_vol.ndim) if a != axis)
    proj = sal_vol.sum(axis=other)
    return int(np.argmax(proj))


def _heatmap_rgba(sal2d: np.ndarray, cmap_name: str = "turbo",
                  alpha_gamma: float = 0.7,
                  floor_alpha: float = 0.05) -> np.ndarray:
    """sal2d in [0,1] -> RGBA image with soft per-pixel transparency.

    * No hard quantile threshold (every pixel is shown).
    * alpha = max(floor_alpha, sal**alpha_gamma)   so the highest-saliency
      voxels are nearly opaque, mid values are translucent, and zeros are
      almost invisible (floor_alpha=0.05 just enough to see the colour).
    * This avoids the "patchy / blobby" look caused by an aggressive cutoff.
    """
    sal = np.clip(sal2d, 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(sal)                                       # (H, W, 4)
    alpha = np.power(sal, alpha_gamma)
    alpha = np.where(sal > 1e-3, np.maximum(alpha, floor_alpha), 0.0)
    rgba[..., 3] = alpha
    return rgba


def _pick_axial_slices(gt: Optional[np.ndarray], sal_vol: np.ndarray,
                       n: int = 3) -> List[int]:
    """Pick `n` axial (z) slice indices.

    Priority:
      1. If GT exists: take the slice with the most GT voxels, plus 2 slices
         spread across the GT extent (low / mid / high z). Guarantees that
         the green GT contour is visible on the displayed slices.
      2. Else: pick `n` slices centred on the saliency peak, spaced 8 voxels
         apart so we see some 3D context.
    """
    D = sal_vol.shape[0]
    if gt is not None and gt.any():
        z_counts = gt.sum(axis=(1, 2))               # (D,)
        z_nz = np.where(z_counts > 0)[0]
        z_lo, z_hi = int(z_nz.min()), int(z_nz.max())
        z_mid = int(np.argmax(z_counts))
        if z_hi - z_lo >= 4 and n >= 3:
            cands = [z_lo, z_mid, z_hi]
        else:
            r = max(2, (z_hi - z_lo) // 2)
            cands = [max(0, z_mid - r), z_mid, min(D - 1, z_mid + r)]
        # Dedup, keep order, pad if needed.
        out: List[int] = []
        for c in cands:
            if c not in out:
                out.append(int(c))
        while len(out) < n:
            out.append(out[-1])
        return out[:n]

    z_peak = _argmax_axis(sal_vol, 0)
    return [max(0, z_peak - 8), z_peak, min(D - 1, z_peak + 8)][:n]


def _pick_one_index(gt: Optional[np.ndarray], sal_vol: np.ndarray, axis: int) -> int:
    """One slice index along `axis` (1=coronal H, 2=sagittal W) -- the
    GT-mass-max slice if GT exists, else saliency peak.
    """
    if gt is not None and gt.any():
        other = tuple(a for a in range(gt.ndim) if a != axis)
        return int(np.argmax(gt.sum(axis=other)))
    return _argmax_axis(sal_vol, axis)


def _slice_view(vol: np.ndarray, axis: str, idx: int) -> np.ndarray:
    """Take a 2D slice and orient it for radiological display.

    vol is (D, H, W). For axial we just take vol[idx] (H, W).
    For coronal/sagittal we flip the D axis (np.flipud after slicing) so the
    head sits at the top of the image -- standard radiology convention.
    """
    if axis == "axial":
        return vol[idx]                          # (H, W)
    if axis == "coronal":
        return np.flipud(vol[:, idx, :])         # (D, W) -> head up
    if axis == "sagittal":
        return np.flipud(vol[:, :, idx])         # (D, H) -> head up
    raise ValueError(axis)


def _localization_metrics(sal_vol: np.ndarray, gt_vol: np.ndarray,
                          top_frac: float = 0.05) -> Dict[str, float]:
    """Quantitative localisation metrics between saliency and GT, in 3D.

    Both inputs live on the same (D, H, W) display grid. `sal_vol` is the
    upsampled+smoothed+normalised saliency (values in [0, 1]); `gt_vol` is
    the binary GT lesion mask (union across findings).

    Metrics
    -------
    pointing_game : 1 if the saliency argmax voxel falls inside the GT mask,
                    else 0. Standard XAI localisation metric (Zhang et al.).
    iou           : Jaccard between {top `top_frac` saliency voxels} and GT.
    dice          : Dice between the same binarised saliency and GT.
    auc           : ROC-AUC treating each voxel as a sample, GT as the label
                    and saliency value as the score. Threshold-free.
    inside_outside_ratio :
                    mean(saliency[GT==1]) / mean(saliency[GT==0]).
                    >1 means the heatmap is brighter inside the lesion than
                    outside; <=1 is bad (uniform or anti-localised).
    """
    if gt_vol is None or not gt_vol.any():
        return {"pointing_game": float("nan"), "iou": float("nan"),
                "dice": float("nan"), "auc": float("nan"),
                "inside_outside_ratio": float("nan")}
    sal = sal_vol.astype(np.float64)
    gt  = gt_vol.astype(bool)

    # Pointing game.
    flat_argmax = int(np.argmax(sal))
    pg = float(gt.flat[flat_argmax])

    # Top-fraction binarisation -> IoU / Dice.
    k = max(1, int(round(top_frac * sal.size)))
    thr = np.partition(sal.ravel(), -k)[-k]
    pred = sal >= thr
    inter = float(np.logical_and(pred, gt).sum())
    union = float(np.logical_or(pred, gt).sum())
    iou  = inter / union if union > 0 else float("nan")
    dice = (2.0 * inter) / (float(pred.sum()) + float(gt.sum())) \
           if (pred.sum() + gt.sum()) > 0 else float("nan")

    # ROC-AUC via the rank-sum identity (no sklearn dep).
    s_pos = sal[gt]
    s_neg = sal[~gt]
    n_pos, n_neg = s_pos.size, s_neg.size
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(np.concatenate([s_pos, s_neg]), kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, n_pos + n_neg + 1)
        sum_pos = ranks[:n_pos].sum()
        auc = float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auc = float("nan")

    # Inside vs outside mean saliency.
    mu_in  = float(s_pos.mean()) if n_pos > 0 else 0.0
    mu_out = float(s_neg.mean()) if n_neg > 0 else 1e-8
    ratio = mu_in / max(mu_out, 1e-8)

    return {"pointing_game": pg, "iou": float(iou), "dice": float(dice),
            "auc": auc, "inside_outside_ratio": float(ratio)}


def _render_single_image(out_path: Path, method_name: str, probe: "_Probe",
                         sal: np.ndarray, score: float,
                         target_dhw: Tuple[int, int, int] = VIZ_DHW,
                         cmap_name: str = "turbo",
                         smooth_sigma: float = 2.0,
                         top_frac: float = 0.05) -> Dict[str, float]:
    """One PNG for a SINGLE probe.

    Layout: 2 rows x 5 cols.
        Cols 0-2: three AXIAL slices through the GT lesion. The middle column
                  is the axial slice that contains the MOST GT voxels (the
                  thickest slice of the lesion). The left and right columns
                  are the lowest-z and highest-z axial slices that still
                  contain GT, so you can see the full superior / inferior
                  extent of the annotated finding.
        Col 3   : coronal slice at the y position with the most GT voxels.
        Col 4   : sagittal slice at the x position with the most GT voxels.
        Row 0   : raw CT + green contour of the GT segmentation -- this row
                  shows you EXACTLY where the annotated lesion is.
        Row 1   : CT + saliency heatmap only (no contour) -- so the model's
                  attention is shown cleanly. Compare row 1 to row 0 to judge
                  whether the method actually localises the lesion.

    GT source: per-volume `.nii.gz` files in `chestctdataset/segmentations/`,
    which are the ReXGroundingCT entity masks (one channel per finding,
    unioned here). Finding texts come from `chestctdataset/dataset.json`.

    Returns a dict of localisation metrics for this (probe, method) pair --
    same metrics are printed in the figure title for at-a-glance comparison.
    """
    sal_up = _upsample_to_volume(sal, target_dhw)            # (D, H, W) in display frame
    sal_up = _gaussian_smooth_3d(sal_up, sigma=smooth_sigma)
    sal_up = _normalise01(sal_up)
    vol = probe.viz_volume                                    # (D, H, W) in display frame
    gt  = probe.gt_mask                                       # (D, H, W) bool or None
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

        # Row 0 -- raw CT + GREEN GT contour (shows WHERE the lesion is).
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

        # Row 1 -- CT + saliency heatmap, NO contour.
        ax_ov = axes[1][c]
        ax_ov.imshow(_ct_window(ct_slice), cmap="gray", vmin=0.0, vmax=1.0,
                     interpolation="bilinear")
        rgba = _heatmap_rgba(sal_slice, cmap_name=cmap_name)
        ax_ov.imshow(rgba, interpolation="bilinear")
        ax_ov.set_xticks([]); ax_ov.set_yticks([])
        ax_ov.set_title(f"{method_name}  overlay   slice {sidx}", fontsize=11)

    # Shared colorbar on the right.
    sm = plt.cm.ScalarMappable(cmap=cmap_name,
                               norm=matplotlib.colors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.82,
                        location="right", pad=0.012)
    cbar.set_label(f"{method_name}  (normalised 0..1)", fontsize=10)

    # --- Header (short, fixed-height) and footer caption (variable, wrapped).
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
            f"PointingGame: {metrics['pointing_game']:.0f}    "
            f"IoU: {metrics['iou']:.3f}    "
            f"Dice: {metrics['dice']:.3f}    "
            f"AUC: {metrics['auc']:.3f}    "
            f"inside/outside ratio: {metrics['inside_outside_ratio']:.2f}"
        )
        caption_lines.append(
            "Slice picker: axial = low / max / high z of the GT extent; "
            "coronal & sagittal = y and x with the most GT voxels."
        )
    else:
        caption_lines.append(
            "ReXGroundingCT segmentation: NOT AVAILABLE for this volume "
            "(slices were chosen at the saliency peak instead)."
        )

    # Wrap each line so it never runs off the figure width.
    wrapped: List[str] = []
    for line in caption_lines:
        wrapped.extend(textwrap.wrap(line, width=160, break_long_words=False,
                                     break_on_hyphens=False) or [""])
    caption = "\n".join(wrapped)

    # Reserve margins for header + caption so nothing overlaps the panels.
    fig.subplots_adjust(top=0.90, bottom=0.13, left=0.02, right=0.92,
                        wspace=0.06, hspace=0.18)
    fig.text(0.5, 0.005, caption, ha="center", va="bottom",
             fontsize=10, family="monospace",
             bbox=dict(facecolor="white", edgecolor="0.7", boxstyle="round,pad=0.4"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # NOTE: do NOT use bbox_inches="tight" -- it overrides subplots_adjust and
    # may reintroduce the overlap. Fixed figsize + explicit margins is enough.
    fig.savefig(out_path, dpi=130, facecolor="white")
    plt.close(fig)
    return metrics


@dataclass
class _Probe:
    name: str
    feats: torch.Tensor                          # (T,H,W,C) CPU
    label: np.ndarray                            # (num_classes,)
    target_class: int
    label_str: str
    viz_volume: np.ndarray                       # (D,H,W) CT preview
    gt_mask: Optional[np.ndarray] = None         # (D,H,W) bool, ReXGroundingCT union
    gt_findings: List[str] = field(default_factory=list)


def _select_probes(ds: Dataset, num_probes: int, categories: Sequence[str],
                   only_names: Optional[List[str]] = None,
                   prefer_with_gt: bool = True) -> List[_Probe]:
    """Pick `num_probes` probes from `ds`.

    * If `only_names` is given (list of volume names with .nii.gz), use those
      in order. No filtering on positives.
    * Else iterate the dataset and keep volumes with >=1 positive label.
      When `prefer_with_gt`, do two passes: first collect probes that have a
      ReXGroundingCT seg, then fill the remainder from those without.
    """
    name_to_idx = {it["name"]: i for i, it in enumerate(ds.items)} \
                  if hasattr(ds, "items") else None

    def _make_probe(i: int) -> Optional[_Probe]:
        try:
            x, y, name = ds[i]
        except Exception as e:
            print(f"[xai] load failed for ds[{i}]: {e}; skipping")
            return None
        y_np = y.numpy()
        pos = np.where(y_np > 0.5)[0]
        if only_names is None and pos.size == 0:
            return None
        target = int(pos[0]) if pos.size else 0
        label_str = ",".join(categories[k] for k in pos.tolist()) if pos.size else "(none)"
        print(f"[xai] downloading preview CT for probe: {name}", flush=True)
        try:
            viz = _preview_volume(name)
        except Exception as e:
            print(f"[xai] preview failed for {name}: {type(e).__name__}: {e}; skipping", flush=True)
            return None
        gt = _load_gt_segmentation(name)
        gt_mask, gt_findings = (gt[0], gt[1]) if gt is not None else (None, [])
        return _Probe(name=name, feats=x.contiguous(), label=y_np,
                      target_class=target, label_str=label_str,
                      viz_volume=viz, gt_mask=gt_mask, gt_findings=gt_findings)

    chosen: List[_Probe] = []

    if only_names:
        for nm in only_names:
            nm = nm.strip()
            if not nm:
                continue
            if not nm.endswith(".nii.gz"):
                nm = nm + ".nii.gz"
            if name_to_idx is None or nm not in name_to_idx:
                print(f"[xai] WARNING: requested image {nm} not in val dataset; skipping")
                continue
            pr = _make_probe(name_to_idx[nm])
            if pr is not None:
                chosen.append(pr)
            if len(chosen) >= num_probes:
                break
        return chosen

    max_scan = min(len(ds), max(128, 16 * num_probes))
    if prefer_with_gt:
        for i in range(max_scan):
            if len(chosen) >= num_probes:
                break
            try:
                name = ds.items[i]["name"] if hasattr(ds, "items") else None
            except Exception:
                name = None
            if name and not (CHESTCT_SEG_DIR / name).exists():
                continue
            pr = _make_probe(i)
            if pr is not None:
                chosen.append(pr)
    # Top up from anywhere if we still don't have enough probes.
    for i in range(max_scan):
        if len(chosen) >= num_probes:
            break
        if any(p.name == (ds.items[i]["name"] if hasattr(ds, "items") else None)
               for p in chosen):
            continue
        pr = _make_probe(i)
        if pr is not None:
            chosen.append(pr)
    return chosen


def _per_probe_scores(classifier: CTClipZeroShotClassifier,
                      feats: torch.Tensor, probes: List["_Probe"]) -> List[float]:
    """Predicted P(present) for each probe at its target class."""
    classifier.eval()
    with torch.no_grad():
        logits = classifier(feats)                             # (n_probes, C)
        probs = torch.sigmoid(logits).cpu().numpy()
    return [float(probs[i, p.target_class]) for i, p in enumerate(probes)]


def _save_method(out_dir: Path, method: str, probes: List["_Probe"],
                 saliencies: List[np.ndarray], scores: List[float],
                 method_label: str) -> List[Dict[str, float]]:
    """Save one render per probe at  out_dir/<image_stem>/<method>/final.png
    (plus the raw saliency tensor as `sal.npy`). Returns the per-probe
    localisation-metrics dicts (same order as `probes`).
    """
    all_metrics: List[Dict[str, float]] = []
    for probe, sal, score in zip(probes, saliencies, scores):
        stem = Path(probe.name).stem
        per_image_dir = out_dir / stem / method
        per_image_dir.mkdir(parents=True, exist_ok=True)
        m = _render_single_image(per_image_dir / "final.png", method_label,
                                 probe, sal, score)
        np.save(per_image_dir / "sal.npy", sal.astype(np.float32))
        all_metrics.append(m)
    print(f"[xai] {method:11s} -> {out_dir}/<image>/{method}/final.png  ({len(probes)} images)")
    return all_metrics


def run_xai(classifier: CTClipZeroShotClassifier, val_ds: Dataset, out_dir: Path,
            device: torch.device, num_probes: int = 5,
            image_names: Optional[List[str]] = None,
            smoothgrad_samples: int = 16, smoothgrad_sigma: float = 0.15,
            eg_baseline_samples: int = 256):
    probes = _select_probes(val_ds, num_probes, CATEGORIES, only_names=image_names)
    if not probes:
        print("[xai] no suitable probes found -- skipping")
        return
    print(f"[xai] selected {len(probes)} probes:")
    for p in probes:
        gt_tag = "GT seg AVAILABLE" if p.gt_mask is not None else "no GT seg"
        print(f"        {p.name}  target={CATEGORIES[p.target_class]}  ({gt_tag})")
        print(f"            labels: {p.label_str}")

    feats = torch.stack([p.feats for p in probes], dim=0).to(device)
    scores = _per_probe_scores(classifier, feats, probes)
    print(f"[xai] predicted P(present) at target class: "
          + ", ".join(f"{p.name}:{s:.2f}" for p, s in zip(probes, scores)))

    # method_name -> list of per-probe metrics dicts
    all_metrics: Dict[str, List[Dict[str, float]]] = {}

    # 1) pool / class-agnostic
    pool = pool_saliency(classifier, feats).cpu().numpy()
    all_metrics["pool"] = _save_method(out_dir, "pool", probes, list(pool), scores,
                 "Pool saliency  (class-agnostic; latent contribution)")

    # 2) FILIP fine-grained similarity (model-native, class-specific) -- NEW
    fls = [filip_similarity(classifier, feats[i:i+1], p.target_class)[0].cpu().numpy()
           for i, p in enumerate(probes)]
    all_metrics["filip"] = _save_method(out_dir, "filip", probes, fls, scores,
                 "FILIP fine-grained similarity  (model-native contrastive contribution)")

    # 3) SmoothGrad -- NEW
    sgs = [smoothgrad_features(classifier, feats[i:i+1], p.target_class,
                               n_samples=smoothgrad_samples,
                               noise_sigma=smoothgrad_sigma)[0].cpu().numpy()
           for i, p in enumerate(probes)]
    all_metrics["smoothgrad"] = _save_method(out_dir, "smoothgrad", probes, sgs, scores,
                 f"SmoothGrad  ({smoothgrad_samples} samples, σ={smoothgrad_sigma}·std)")

    # 5) integrated gradients (zero baseline; legacy)
    igs = [integrated_gradients_features(classifier, feats[i:i+1], p.target_class)[0].cpu().numpy()
           for i, p in enumerate(probes)]
    all_metrics["ig"] = _save_method(out_dir, "ig", probes, igs, scores,
                 "Integrated Gradients  (16 steps, zero baseline)")

    # 6) Expected Gradients (dataset-mean baseline) -- NEW
    print(f"[xai] computing per-channel mean baseline from up to {eg_baseline_samples} cached volumes ...")
    mean_baseline = compute_feature_mean_baseline(val_ds, max_samples=eg_baseline_samples)
    egs = [expected_gradients_features(classifier, feats[i:i+1], p.target_class,
                                       baseline=mean_baseline)[0].cpu().numpy()
           for i, p in enumerate(probes)]
    all_metrics["eg"] = _save_method(out_dir, "eg", probes, egs, scores,
                 "Expected Gradients  (16 steps, dataset-mean baseline)")

    # 7) occlusion
    occs = [occlusion_features(classifier, feats[i:i+1], p.target_class)[0].cpu().numpy()
            for i, p in enumerate(probes)]
    all_metrics["occlusion"] = _save_method(out_dir, "occlusion", probes, occs, scores,
                 "Occlusion  (4³ cube, stride 4)")

    # ------------------------------------------------------------------
    # Localisation-metrics summary (CSV + per-method mean printout).
    # ------------------------------------------------------------------
    metric_keys = ["pointing_game", "iou", "dice", "auc", "inside_outside_ratio"]
    csv_path = out_dir / "metrics_summary.csv"
    with open(csv_path, "w") as f:
        f.write("method,image,target_class,P_present," + ",".join(metric_keys) + "\n")
        for method, mlist in all_metrics.items():
            for probe, s, m in zip(probes, scores, mlist):
                row = [method, probe.name, CATEGORIES[probe.target_class], f"{s:.4f}"]
                row += [f"{m[k]:.4f}" for k in metric_keys]
                f.write(",".join(row) + "\n")

    print("\n[xai] Localisation-metrics summary  (mean over probes with GT seg):")
    print(f"  {'method':<12} | " + "  ".join(f"{k:>14s}" for k in metric_keys))
    print("  " + "-" * (12 + 3 + 16 * len(metric_keys)))
    for method, mlist in all_metrics.items():
        means: List[str] = []
        for k in metric_keys:
            vals = [m[k] for m in mlist if not math.isnan(m[k])]
            means.append(f"{(sum(vals)/len(vals)) if vals else float('nan'):>14.4f}")
        print(f"  {method:<12} | " + "  ".join(means))
    print(f"[xai] per-probe metrics written to {csv_path}")


# ===========================================================================
# Inference loop
# ===========================================================================
@torch.no_grad()
def evaluate(classifier: CTClipZeroShotClassifier, loader: DataLoader,
             device: torch.device) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str]]:
    classifier.eval()
    all_y, all_s, all_names = [], [], []
    for x, y, names in tqdm(loader, desc="val", dynamic_ncols=True):
        x = x.to(device, non_blocking=True)
        logits = classifier(x)
        # P(present) = sigmoid(logit) since logit = sim_pres - sim_abs.
        scores = torch.sigmoid(logits).cpu().numpy()
        all_y.append(y.numpy())
        all_s.append(scores)
        all_names.extend(list(names))
    y_true = np.concatenate(all_y, 0)
    y_score = np.concatenate(all_s, 0)
    return compute_metrics(y_true, y_score), y_true, y_score, all_names


def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu"); gpu_name = "cpu"
    print(f"[env] device={device} ({gpu_name})  cache={SHARED_FEATURE_CACHE}", flush=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else SHARED_FEATURE_CACHE
    labels = _load_ctrate_labels()
    val_ds = CachedFeatureDataset("val", cache_dir, max_samples=args.max_val,
                                  labels=labels, val_source=args.val_source)
    print(f"[data] val={len(val_ds)}  (val_source={args.val_source})")
    if len(val_ds) == 0:
        raise SystemExit(
            "No cached val features found. Run:\n"
            f"    python {_THIS_DIR/'precompute_features.py'} --gpu {args.gpu}\n"
            "first."
        )

    import multiprocessing as _mp
    mp_ctx = _mp.get_context("forkserver") if args.workers > 0 else None
    val_loader = DataLoader(
        val_ds, batch_size=max(1, args.batch_size), shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        multiprocessing_context=mp_ctx,
    )

    # Build classifier (full CT-CLIP, frozen).
    print("[model] building full CT-CLIP and loading v2 weights ...")
    clip = _build_full_ctclip(device)
    classifier = CTClipZeroShotClassifier(clip, CATEGORIES, device=device).to(device)
    n_params_total = sum(p.numel() for p in clip.parameters())
    print(f"[model] CT-CLIP total params={n_params_total/1e6:.1f}M (all frozen)")

    # Evaluate.
    t0 = time.time()
    val_metrics, y_true, y_score, names = evaluate(classifier, val_loader, device)
    dt = time.time() - t0
    macro_auroc = val_metrics["auroc/macro"]
    macro_ap    = val_metrics["ap/macro"]
    micro_ap    = val_metrics["ap/micro"]
    print(f"[zero-shot] AUROC(macro)={macro_auroc:.4f}  "
          f"AP(macro)={macro_ap:.4f}  AP(micro)={micro_ap:.4f}  ({dt:.1f}s, {len(y_true)} vols)",
          flush=True)
    per_class = "\n          ".join(
        f"{c:38s} AUROC={val_metrics[f'auroc/{c}']:.3f}  AP={val_metrics[f'ap/{c}']:.3f}"
        if not math.isnan(val_metrics[f'auroc/{c}'])
        else f"{c:38s} AUROC=  nan   AP={val_metrics[f'ap/{c}']:.3f}"
        for c in CATEGORIES
    )
    print(f"        per-class:\n          {per_class}")

    # Persist results.
    run_dir = Path(args.out_dir) if args.out_dir else RUN_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / f"scores_{args.val_source}.npz",
                        y_true=y_true, y_score=y_score, names=np.array(names))
    with open(run_dir / f"metrics_{args.val_source}.json", "w") as f:
        json.dump({"args": vars(args), "metrics": val_metrics,
                   "n_volumes": int(len(y_true)),
                   "categories": CATEGORIES}, f, indent=2)
    print(f"[results] saved -> {run_dir}")

    # XAI snapshots: per-method per-image subfolders under <run_dir>/xai/.
    if not args.no_xai:
        xai_out = run_dir / "xai"
        image_names = None
        if args.xai_image_names:
            image_names = [s for s in args.xai_image_names.split(",") if s.strip()]
        try:
            run_xai(classifier, val_ds, xai_out, device,
                    num_probes=args.xai_num_probes,
                    image_names=image_names,
                    smoothgrad_samples=args.smoothgrad_samples,
                    smoothgrad_sigma=args.smoothgrad_sigma,
                    eg_baseline_samples=args.eg_baseline_samples)
        except Exception as e:
            print(f"[xai] failed: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()

    print("[done]")


# ===========================================================================
# CLI
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size",   type=int,   default=8)
    p.add_argument("--workers",      type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)

    p.add_argument("--max-val",      type=int,   default=None)
    p.add_argument("--val-source",   type=str,   default="rex80",
                   choices=["rex80", "ctrate", "rexgrounding"],
                   help="Same semantics as 3dvit.py.")
    p.add_argument("--cache-dir",    type=str,   default=None)
    p.add_argument("--gpu",          type=int,   default=1)

    p.add_argument("--xai-num-probes", type=int, default=5,
                   help="Number of validation volumes to run XAI on. Default 5.")
    p.add_argument("--xai-image-names", type=str, default="",
                   help="Comma-separated volume names (with or without .nii.gz). "
                        "If given, XAI is run only on these images instead of "
                        "auto-selecting from the val set.")
    p.add_argument("--smoothgrad-samples", type=int, default=16,
                   help="Number of noisy copies averaged for SmoothGrad.")
    p.add_argument("--smoothgrad-sigma",   type=float, default=0.15,
                   help="SmoothGrad noise scale, as a fraction of feature std.")
    p.add_argument("--eg-baseline-samples", type=int, default=256,
                   help="Max cached volumes used to estimate the Expected-Gradients baseline.")
    p.add_argument("--out-dir",        type=str, default="",
                   help="Run output directory. Default: <repo>/3dxai/3dvit/run3")
    p.add_argument("--no-xai",         action="store_true")

    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        args.batch_size = 2
        args.workers = 0
        args.max_val = 4
        args.val_source = "rexgrounding"
        args.xai_num_probes = 2

    return args


if __name__ == "__main__":
    run(parse_args())
