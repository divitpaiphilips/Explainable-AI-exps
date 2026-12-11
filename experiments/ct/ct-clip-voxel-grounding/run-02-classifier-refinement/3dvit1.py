"""
3dvit.py
========

Multi-label classification on the ReXGroundingCT split of CT-RATE using a
**frozen pretrained 3D ViT (CT-CLIP / CTViT)** as the encoder and a tiny
**trainable classifier head**. The encoder is never updated; we only
optimize the head.

Pipeline
--------
1. Stage 1 (one-time, run separately):
        python precompute_features.py --gpu 1
   For every train + val volume, run CTViT and save (24, 24, 24, 512) fp16
   features to a shared on-disk cache.

2. Stage 2 (this script):
        python 3dvit.py --epochs 30 --gpu 1
   Each batch loads cached features (~12 MB each), feeds them through an
   attentive-pool + linear head, and computes BCEWithLogits + pos_weight.
   Each epoch fully iterates ALL train scans; with cached features one
   epoch is seconds, not minutes.

Why not train the encoder?
--------------------------
3000 chest-CT volumes is far too few to train a 3D ViT from scratch (we
verified this -- AUROC stayed at chance for 30 epochs). CTViT was
pretrained contrastively on the full CT-RATE corpus by the CT-CLIP authors,
so its features already encode useful chest anatomy.

Splits
------
Defined in chestctdataset/dataset.json (ReXGroundingCT subset of CT-RATE).
  * train = 2992 scans (2717 unique patients)
  * val (default --val-source ctrate) = 2062 scans pulled from CT-RATE's full
    valid_predicted_labels.csv, after removing every patient that also appears
    in train. Zero file/patient leakage.
  * val (--val-source rexgrounding) = the ReXGroundingCT 50-scan val set
    (legacy, kept for smoke tests). Small and noisy.

Labels
------
We deliberately use **CT-RATE's 18 multi-abnormality labels** (real pathology
classes like `Cardiomegaly`, `Pleural effusion`, `Lung nodule`, ...) and NOT
the 14 ReXGroundingCT region codes (1a..2h), which describe report-grounding
regions and contain little learnable image signal. Labels are pulled from
`ibrahimhamamci/CT-RATE` (multi_abnormality_labels CSVs) at startup.

XAI snapshots
-------------
Because the encoder is frozen, attention rollout / Chefer relevance over
CTViT do not change during training. What DOES evolve is the classifier
head's view of the spatial grid. We therefore log two saliency maps every
N epochs:
  * `headattn` : the attentive-pool weights (per-token, softmax over 13824)
  * `gradcam`  : gradient of class-c logit w.r.t. spatial features
At the end of training we also compute occlusion in feature space.

CLI
---
  python 3dvit.py --gpu 1 --epochs 30
  python 3dvit.py --gpu 1 --epochs 30 --no-xai
  python 3dvit.py --gpu 1 --smoke-test
  python 3dvit.py --gpu 1 --resume checkpoints/last.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **k): return x


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_CUSTOMVLM_DIR = _THIS_DIR.parent / "customvlm"
SHARED_FEATURE_CACHE = _CUSTOMVLM_DIR / "feature_cache"

_M3D_PATH = _THIS_DIR.parent / "m3dlamed" / "m3dlamed.py"
_spec = importlib.util.spec_from_file_location("_m3d_io", str(_M3D_PATH))
_m3d_io = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m3d_io)
DATASET_JSON = _m3d_io.DATASET_JSON
load_ct_volume = _m3d_io.load_ct_volume

CKPT_DIR = _THIS_DIR / "checkpoints1"
XAI_DIR  = _THIS_DIR / "xai_snapshots1"

# anatomical_cot.json sits next to dataset.json -> used for pointing-game GT.
ANATOMICAL_COT_JSON = Path(DATASET_JSON).parent / "anatomical_cot.json"

# CT-RATE multi-abnormality labels (18 real pathology classes).
# We deliberately swapped away from the ReXGroundingCT region codes (1a..2h),
# which are anatomical mention codes from the report-grounding task and contain
# no learnable image signal -- a 30-epoch frozen-encoder linear-probe run on
# them reached only val AUROC=0.51 (chance).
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
CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}

# CT-RATE label CSVs on the HF hub. We pull both train+valid because some of
# our ReXGroundingCT volumes were drawn from the CT-RATE valid split.
CTRATE_REPO = "ibrahimhamamci/CT-RATE"
CTRATE_LABEL_FILES = (
    "dataset/multi_abnormality_labels/train_predicted_labels.csv",
    "dataset/multi_abnormality_labels/valid_predicted_labels.csv",
)

# CTViT spatial token grid (T, H, W) and channel dim
GRID = (24, 24, 24)
NUM_TOKENS = GRID[0] * GRID[1] * GRID[2]
EMBED_DIM  = 512


# ===========================================================================
# Dataset
# ===========================================================================
_LABEL_CACHE: Optional[Dict[str, np.ndarray]] = None


def _load_ctrate_labels() -> Dict[str, np.ndarray]:
    """Download (cached) and merge CT-RATE label CSVs into a single
    {VolumeName -> np.ndarray(18,) float32 0/1} lookup."""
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
    """Return the 18-dim pathology vector for `name` (or zeros if unseen)."""
    v = labels.get(name)
    if v is None:
        return np.zeros(NUM_CLASSES, dtype=np.float32)
    return v.astype(np.float32, copy=True)


def _load_split(split: str) -> List[Dict]:
    with open(DATASET_JSON) as f:
        data = json.load(f)
    return data[split]


def _patient_id(name: str) -> str:
    """'valid_383_a_1.nii.gz' -> 'valid_383'.  Patients are unique per prefix."""
    p = name.split("_")
    return f"{p[0]}_{p[1]}"


def get_ctrate_clean_val_names() -> List[str]:
    """Return the leakage-free CT-RATE valid volume list to use as our val set.

    Built once and cached. Defined as: every VolumeName in CT-RATE's
    valid_predicted_labels.csv whose patient is NOT in the ReXGroundingCT
    train split. Currently 2062 volumes from 921 patients.
    """
    cache_path = _THIS_DIR / "ctrate_clean_val_names.json"
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)
    train_pats = {_patient_id(it["name"]) for it in _load_split("train")}
    labels = _load_ctrate_labels()  # ensures CSVs are downloaded
    # We need the raw valid CSV here, not the merged dict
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


def _dedup_keep_first(items: List[Dict]) -> List[Dict]:
    seen, out = set(), []
    for it in items:
        nm = it["name"]
        if nm in seen:
            continue
        seen.add(nm)
        out.append(it)
    return out


class CachedFeatureDataset(Dataset):
    """Reads (24, 24, 24, 512) fp16 features from `feature_cache/<stem>.npz`.

    Volumes with no cached features are silently dropped (and reported once
    on construction). This forces you to run precompute_features.py first.
    """

    def __init__(self, split: str, cache_dir: Path = SHARED_FEATURE_CACHE,
                 max_samples: Optional[int] = None,
                 labels: Optional[Dict[str, np.ndarray]] = None,
                 val_source: str = "rexgrounding"):
        if labels is None:
            labels = _load_ctrate_labels()
        self.labels = labels
        if split == "val" and val_source == "ctrate":
            # Build synthetic items: just a list of {"name": ...} dicts so the
            # rest of the pipeline (which assumes that shape) is unchanged.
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
        self.val_source = val_source if split == "val" else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        name = it["name"]
        stem = Path(name).stem
        arr = np.load(self.cache_dir / f"{stem}.npz")["feats"]   # (24,24,24,512) fp16
        x = torch.from_numpy(arr).float()                        # fp32 for the head
        y = torch.from_numpy(_multi_hot(name, self.labels))
        return x, y, name


def compute_pos_weight(items: List[Dict], labels: Dict[str, np.ndarray],
                       cap: float = 10.0) -> torch.Tensor:
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for it in items:
        v = labels.get(it["name"])
        if v is None:
            continue
        counts += (v > 0.5).astype(np.float64)
    n = len(items)
    pw = (n - counts) / np.maximum(counts, 1.0)
    pw = np.minimum(pw, cap)
    return torch.from_numpy(pw.astype(np.float32))


# ===========================================================================
# Mean-feature baseline (zero is NOT "absence" after a non-linear encoder).
# Computed once over the training cached features, then reused for IG +
# occlusion + deletion/insertion AUC.
# ===========================================================================
def _compute_feature_baseline(items: List[Dict], cache_dir: Path,
                              n_max: int = 256, cache_path: Optional[Path] = None
                              ) -> torch.Tensor:
    """Per-channel mean over training cached features. Returns (C,) fp32.

    n_max caps the number of volumes sampled (default 256 is enough for a
    stable mean and takes ~30s).
    """
    if cache_path is not None and cache_path.exists():
        bl = torch.load(cache_path, map_location="cpu")
        print(f"[baseline] loaded cached feature baseline from {cache_path} (C={bl.numel()})")
        return bl.float()
    sample = items if len(items) <= n_max else random.sample(items, n_max)
    accum = np.zeros(EMBED_DIM, dtype=np.float64)
    count = 0
    for it in tqdm(sample, desc="baseline", leave=False, dynamic_ncols=True):
        stem = Path(it["name"]).stem
        p = cache_dir / f"{stem}.npz"
        if not p.exists():
            continue
        arr = np.load(p)["feats"].astype(np.float32)            # (T,H,W,C)
        accum += arr.reshape(-1, EMBED_DIM).sum(axis=0)
        count += arr.shape[0] * arr.shape[1] * arr.shape[2]
    if count == 0:
        raise RuntimeError("No cached features found while computing baseline")
    mean = (accum / count).astype(np.float32)
    bl = torch.from_numpy(mean)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bl, cache_path)
        print(f"[baseline] cached feature baseline -> {cache_path}")
    print(f"[baseline] computed from {len(sample)} volumes, {count} tokens, |mean|={mean.std():.4f}")
    return bl


# ===========================================================================
# Pointing-game ground truth: anatomical_cot.json findings -> bboxes per
# (volume_name, CT-RATE class).
# ===========================================================================
import re as _re
_BOX_RE = _re.compile(r"<box>\s*\[\s*([\d,\s]+)\s*\]\s*</box>")

# substring keywords used to map free-text finding -> CT-RATE class index.
# Order matters: longer/more-specific first. Misses are logged once.
_CLASS_KEYWORDS: List[Tuple[str, int]] = [
    ("interlobular septal thickening", CAT2IDX["Interlobular septal thickening"]),
    ("peribronchial thickening",       CAT2IDX["Peribronchial thickening"]),
    ("peribronchial wall thickening",  CAT2IDX["Peribronchial thickening"]),
    ("coronary artery wall calcification", CAT2IDX["Coronary artery wall calcification"]),
    ("arterial wall calcification",    CAT2IDX["Arterial wall calcification"]),
    ("mosaic attenuation",             CAT2IDX["Mosaic attenuation pattern"]),
    ("pulmonary fibrotic",             CAT2IDX["Pulmonary fibrotic sequela"]),
    ("fibrotic sequela",               CAT2IDX["Pulmonary fibrotic sequela"]),
    ("bronchiectasi",                  CAT2IDX["Bronchiectasis"]),
    ("pericardial effusion",           CAT2IDX["Pericardial effusion"]),
    ("pleural effusion",               CAT2IDX["Pleural effusion"]),
    ("lymphadenopath",                 CAT2IDX["Lymphadenopathy"]),
    ("cardiomegaly",                   CAT2IDX["Cardiomegaly"]),
    ("emphysema",                      CAT2IDX["Emphysema"]),
    ("atelectasi",                     CAT2IDX["Atelectasis"]),
    ("consolidation",                  CAT2IDX["Consolidation"]),
    ("hiatal hernia",                  CAT2IDX["Hiatal hernia"]),
    ("nodule",                         CAT2IDX["Lung nodule"]),
    ("opacity",                        CAT2IDX["Lung opacity"]),
    ("medical material",               CAT2IDX["Medical material"]),
    ("stent",                          CAT2IDX["Medical material"]),
]


def _finding_to_class(text: str) -> Optional[int]:
    t = text.lower()
    for kw, idx in _CLASS_KEYWORDS:
        if kw in t:
            return idx
    return None


def _extract_bboxes(text: str) -> List[Tuple[int, int, int, int, int, int]]:
    out = []
    for m in _BOX_RE.finditer(text):
        nums = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
        if len(nums) == 6:
            out.append(tuple(nums))                              # (x1,y1,z1,x2,y2,z2)
    return out


def load_pointing_game_gt(json_path: Path = ANATOMICAL_COT_JSON
                          ) -> Dict[str, Dict[int, List[Tuple[int, int, int, int, int, int]]]]:
    """{volume_name: {class_idx: [bboxes]}} pulled from anatomical_cot.json.

    Bboxes are anatomical-region boxes, not lesion boxes. The pointing
    game using these is therefore a REGION-level grounding test.
    """
    if not json_path.exists():
        print(f"[gt] {json_path} not found -> pointing game disabled")
        return {}
    with open(json_path) as f:
        data = json.load(f)
    out: Dict[str, Dict[int, list]] = {}
    unmatched = 0
    for split in ("train", "val", "test"):
        for entry in data.get(split, []):
            name = entry["name"]
            findings = entry.get("findings", {})
            cot = entry.get("cot", {})
            for fid, ftext in findings.items():
                cls = _finding_to_class(ftext)
                if cls is None:
                    unmatched += 1
                    continue
                cot_v = cot.get(fid, "")
                texts = cot_v if isinstance(cot_v, list) else [cot_v]
                boxes: List[Tuple[int,int,int,int,int,int]] = []
                for t in texts:
                    if isinstance(t, str):
                        boxes.extend(_extract_bboxes(t))
                if not boxes:
                    continue
                out.setdefault(name, {}).setdefault(cls, []).extend(boxes)
    print(f"[gt] pointing-game GT: {len(out)} volumes, {unmatched} findings unmatched to a CT-RATE class")
    return out


def build_vol_shape_lookup(names: List[str]) -> Dict[str, Tuple[int, int, int]]:
    """Look up original CT volume voxel shape (X, Y, Z) for each name.

    Uses m3dlamed.load_ct_volume which returns (H, W, D); we re-order to
    (X=W, Y=H, Z=D) to match the anatomical_cot.json bbox convention.
    Failures are silently skipped (entries omitted from the dict).
    """
    out: Dict[str, Tuple[int, int, int]] = {}
    for n in names:
        try:
            vol = load_ct_volume(n)                              # (H, W, D)
            H, W, D = vol.shape
            out[n] = (W, H, D)
        except Exception:
            continue
    return out


# ===========================================================================
# Classifier head
# ===========================================================================
class AttentivePoolHead(nn.Module):
    """Tiny head: flatten spatial -> LayerNorm -> attention pool -> linear.

      feats: (B, 24, 24, 24, 512) fp32
      ->  flatten to (B, N=13824, 512), LayerNorm
      ->  attention scores  : (B, N, 1)  via Linear(512, 128) -> tanh -> Linear(128, 1)
      ->  attention weights : softmax over N
      ->  pooled vector     : (attn * feats).sum(dim=N) -> (B, 512)
      ->  logits            : Linear(512, num_classes)

    ~ 79K trainable params. The (B, 24, 24, 24) attention map is a natural
    class-agnostic saliency that evolves as the head learns.
    """
    def __init__(self, embed_dim: int = EMBED_DIM, num_classes: int = NUM_CLASSES,
                 attn_hidden: int = 128, drop: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )
        self.drop = nn.Dropout(drop)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.record_attn: bool = False
        self._last_attn: Optional[torch.Tensor] = None

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.dim() == 5:
            B, T, H, W, C = feats.shape
            x = feats.reshape(B, T * H * W, C)
        else:
            x = feats
        x = self.norm(x)
        scores = self.attn(x).squeeze(-1)                # (B, N)
        weights = scores.softmax(dim=1)                  # (B, N)
        if self.record_attn:
            self._last_attn = weights
        pooled = (weights.unsqueeze(-1) * x).sum(dim=1)  # (B, C)
        pooled = self.drop(pooled)
        return self.classifier(pooled)                   # (B, num_classes)

    @property
    def last_attn(self) -> Optional[torch.Tensor]:
        return self._last_attn


# ===========================================================================
# Metrics (no sklearn dep)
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
# Train / eval
# ===========================================================================
@dataclass
class TrainState:
    epoch: int = 0
    global_step: int = 0
    best_auroc: float = -1.0
    history: List[Dict] = field(default_factory=list)


def cosine_lr(step: int, total: int, warmup: int, base_lr: float, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(head: AttentivePoolHead, loader: DataLoader, device: torch.device) -> Tuple[Dict[str, float], float]:
    head.eval()
    bce = nn.BCEWithLogitsLoss()
    all_y, all_s, losses = [], [], []
    for x, y, _ in tqdm(loader, desc="val", leave=False, dynamic_ncols=True):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = head(x)
        losses.append(float(bce(logits, y).item()))
        all_y.append(y.cpu().numpy())
        all_s.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(all_y, 0)
    y_score = np.concatenate(all_s, 0)
    return compute_metrics(y_true, y_score), float(np.mean(losses) if losses else 0.0)


def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu"); gpu_name = "cpu"
    print(f"[env] device={device} ({gpu_name})  cache={SHARED_FEATURE_CACHE}")

    cache_dir = Path(args.cache_dir) if args.cache_dir else SHARED_FEATURE_CACHE
    labels = _load_ctrate_labels()
    train_ds = CachedFeatureDataset("train", cache_dir, max_samples=args.max_train, labels=labels)
    val_ds   = CachedFeatureDataset("val",   cache_dir, max_samples=args.max_val,   labels=labels,
                                    val_source=args.val_source)
    print(f"[data] train={len(train_ds)} val={len(val_ds)}  (val_source={args.val_source})")

    if len(train_ds) == 0:
        raise SystemExit(
            "No cached training features found. Run:\n"
            f"    python {_THIS_DIR/'precompute_features.py'} --gpu {args.gpu}\n"
            "first."
        )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        drop_last=True, persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, args.batch_size), shuffle=False,
        num_workers=max(0, args.workers // 2), pin_memory=(device.type == "cuda"),
    )

    head = AttentivePoolHead(
        embed_dim=EMBED_DIM, num_classes=NUM_CLASSES,
        attn_hidden=args.attn_hidden, drop=args.drop,
    ).to(device)
    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"[model] AttentivePoolHead params={n_params/1e3:.1f}K")

    pos_weight = compute_pos_weight(train_ds.items, labels, cap=args.pos_weight_cap).to(device)
    print(f"[loss] pos_weight (cap={args.pos_weight_cap}):")
    for c, w in zip(CATEGORIES, pos_weight.tolist()):
        print(f"        {c:38s}  {w:6.2f}")
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optim_ = torch.optim.AdamW(head.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay, betas=(0.9, 0.999))
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    state = TrainState()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        head.load_state_dict(ck["head"])
        optim_.load_state_dict(ck["optim"])
        state.epoch = ck.get("epoch", 0)
        state.global_step = ck.get("global_step", 0)
        state.best_auroc = ck.get("best_auroc", -1.0)
        print(f"[resume] from {args.resume} @ epoch={state.epoch} step={state.global_step}")

    # XAI logger
    xai_logger = None
    if not args.no_xai:
        try:
            from xai_callbacks1 import TrainingXAILogger
            base_xai_dir = Path(args.xai_out_dir) if args.xai_out_dir else XAI_DIR
            xai_out_dir = base_xai_dir / f"seed_{args.seed}" if args.seeds > 1 else base_xai_dir
            xai_logger = TrainingXAILogger(
                val_dataset=val_ds,
                category_names=CATEGORIES,
                grid=GRID,
                out_dir=xai_out_dir,
                device=device,
                num_probes=args.xai_num_probes,
                baseline=(None if args.no_baseline else args.feature_baseline),
                pointing_gt=(None if args.no_pointing_game else args.pointing_gt),
                vol_shape_lookup=(None if args.no_pointing_game else args.vol_shape_lookup),
                ig_steps=args.ig_steps,
            )
            xai_logger.snapshot(head, tag="init")
        except Exception as e:
            print(f"[xai] disabled (init failed): {type(e).__name__}: {e}")
            xai_logger = None

    for epoch in range(state.epoch, args.epochs):
        head.train()
        t0 = time.time()
        losses = []
        pbar = tqdm(train_loader, desc=f"train ep{epoch}", leave=False, dynamic_ncols=True)
        for x, y, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            lr_now = cosine_lr(state.global_step, total_steps, warmup_steps, args.lr)
            for g in optim_.param_groups:
                g["lr"] = lr_now

            logits = head(x)
            loss = bce(logits, y)

            optim_.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
            optim_.step()
            state.global_step += 1
            losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}", lr=f"{lr_now:.1e}")

        train_loss = float(np.mean(losses) if losses else 0.0)
        val_metrics, val_loss = evaluate(head, val_loader, device)
        macro_auroc = val_metrics["auroc/macro"]
        macro_ap    = val_metrics["ap/macro"]
        micro_ap    = val_metrics["ap/micro"]
        dt = time.time() - t0
        print(f"[ep {epoch:3d}] train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  AUROC(macro)={macro_auroc:.4f}  "
              f"AP(macro)={macro_ap:.4f}  AP(micro)={micro_ap:.4f}  ({dt:.1f}s)")
        per_class = "\n          ".join(
            f"{c:38s} AUROC={val_metrics[f'auroc/{c}']:.3f}  AP={val_metrics[f'ap/{c}']:.3f}"
            if not math.isnan(val_metrics[f'auroc/{c}'])
            else f"{c:38s} AUROC=  nan   AP={val_metrics[f'ap/{c}']:.3f}"
            for c in CATEGORIES
        )
        print(f"        per-class:\n          {per_class}")

        state.history.append({"epoch": epoch, "train_loss": train_loss,
                              "val_loss": val_loss, **val_metrics})
        state.epoch = epoch + 1

        ckpt = {
            "head": head.state_dict(),
            "optim": optim_.state_dict(),
            "epoch": state.epoch,
            "global_step": state.global_step,
            "best_auroc": state.best_auroc,
            "history": state.history,
            "args": vars(args),
            "categories": CATEGORIES,
        }
        torch.save(ckpt, CKPT_DIR / "last.pt")
        if not math.isnan(macro_auroc) and macro_auroc > state.best_auroc:
            state.best_auroc = macro_auroc
            ckpt["best_auroc"] = state.best_auroc
            torch.save(ckpt, CKPT_DIR / "best.pt")
            print(f"        [ckpt] new best AUROC(macro)={macro_auroc:.4f} -> best.pt")

        if xai_logger is not None and (epoch % args.xai_every == 0):
            xai_logger.snapshot(head, tag=f"epoch_{epoch:03d}")

    final_results = None
    if xai_logger is not None:
        best = CKPT_DIR / "best.pt"
        if best.exists():
            print("[xai] loading best.pt for final snapshot ...")
            ck = torch.load(best, map_location=device, weights_only=False)
            head.load_state_dict(ck["head"])
        final_results = xai_logger.final_snapshot(head)

    print(f"[done] best AUROC(macro)={state.best_auroc:.4f}")
    return {
        "best_auroc": state.best_auroc,
        "history": state.history,
        "final_results": final_results,
        "xai_out_dir": (str(xai_logger.out_dir) if xai_logger is not None else None),
    }


# ===========================================================================
# CLI
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",       type=int,   default=30)
    p.add_argument("--batch-size",   type=int,   default=16)
    p.add_argument("--workers",      type=int,   default=4)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip",    type=float, default=1.0)
    p.add_argument("--seed",         type=int,   default=42)

    p.add_argument("--attn-hidden",  type=int,   default=128)
    p.add_argument("--drop",         type=float, default=0.1)
    p.add_argument("--pos-weight-cap", type=float, default=10.0)

    p.add_argument("--max-train",    type=int,   default=None)
    p.add_argument("--max-val",      type=int,   default=None)
    p.add_argument("--val-source",   type=str,   default="ctrate",
                   choices=["ctrate", "rexgrounding"],
                   help="ctrate = full CT-RATE valid (patient-leakage filtered, ~2062 vols), "
                        "rexgrounding = legacy ReXGroundingCT 50-vol val")
    p.add_argument("--cache-dir",    type=str,   default=None)
    p.add_argument("--resume",       type=str,   default="")
    p.add_argument("--gpu",          type=int,   default=1)

    p.add_argument("--xai-every",     type=int, default=2)
    p.add_argument("--xai-num-probes",type=int, default=4)
    p.add_argument("--xai-out-dir",   type=str, default="")
    p.add_argument("--no-xai",        action="store_true")
    p.add_argument("--ig-steps",      type=int, default=32,
                   help="Integrated-gradients step count (was 16 in 3dvit.py)")
    p.add_argument("--no-baseline",   action="store_true",
                   help="Disable mean-feature baseline for IG / occlusion (use zeros).")
    p.add_argument("--no-pointing-game", action="store_true",
                   help="Skip anatomical_cot.json pointing-game GT loading.")

    p.add_argument("--seeds",         type=int, default=1,
                   help="Number of seeds to run sequentially. Reports mean+/-std "
                        "AUROC and cross-seed saliency Spearman.")
    p.add_argument("--linear-probe-ceiling", action="store_true",
                   help="Train Linear(512,18) on mean- and max-pooled features "
                        "as an architectural ceiling check.")
    p.add_argument("--ceiling-epochs", type=int, default=10)

    p.add_argument("--smoke-test",    action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        args.epochs = 2
        args.batch_size = 2
        args.workers = 0
        args.max_train = 8
        args.max_val = 4
        args.val_source = "rexgrounding"  # smoke test never needs full ctrate val
        args.xai_every = 1
        args.xai_num_probes = 2
        args.ceiling_epochs = 2

    return args


# ===========================================================================
# Linear-probe ceiling: how much of the achievable AUROC is already in the
# encoder features under the simplest possible head?
# ===========================================================================
def linear_probe_ceiling(args, cache_dir: Path, labels: Dict[str, np.ndarray],
                         device: torch.device) -> Dict[str, float]:
    """Trains Linear(512, 18) on mean-pool and on max-pool of features and
    reports val macro AUROC. Cheap; meant to be ~10x faster than the
    AttentivePoolHead training.
    """
    print("\n" + "=" * 72)
    print("[ceiling] Linear-probe ceiling on cached features")
    print("=" * 72)
    train_ds = CachedFeatureDataset("train", cache_dir, max_samples=args.max_train, labels=labels)
    val_ds   = CachedFeatureDataset("val",   cache_dir, max_samples=args.max_val,   labels=labels,
                                    val_source=args.val_source)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("[ceiling] empty split; skipped")
        return {}

    def _pool(feats: torch.Tensor, mode: str) -> torch.Tensor:
        # feats: (B, T, H, W, C) -> (B, C)
        x = feats.reshape(feats.shape[0], -1, feats.shape[-1])
        if mode == "mean":
            return x.mean(dim=1)
        if mode == "max":
            return x.amax(dim=1)
        raise ValueError(mode)

    out: Dict[str, float] = {}
    pos_weight = compute_pos_weight(train_ds.items, labels, cap=args.pos_weight_cap).to(device)
    for mode in ("mean", "max"):
        torch.manual_seed(args.seed)
        clf = nn.Linear(EMBED_DIM, NUM_CLASSES).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.01)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.workers, pin_memory=(device.type == "cuda"),
                            drop_last=True, persistent_workers=(args.workers > 0))
        for ep in range(args.ceiling_epochs):
            clf.train()
            for x, y, _ in loader:
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                logits = clf(_pool(x, mode))
                loss = bce(logits, y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        # eval
        clf.eval()
        val_loader = DataLoader(val_ds, batch_size=max(1, args.batch_size), shuffle=False,
                                num_workers=max(0, args.workers // 2), pin_memory=(device.type=="cuda"))
        all_y, all_s = [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                s = torch.sigmoid(clf(_pool(x, mode)))
                all_y.append(y.cpu().numpy()); all_s.append(s.cpu().numpy())
        y_true = np.concatenate(all_y, 0); y_score = np.concatenate(all_s, 0)
        metrics = compute_metrics(y_true, y_score)
        macro = metrics["auroc/macro"]
        print(f"[ceiling]   {mode:>4s}-pool linear probe ({args.ceiling_epochs} ep): "
              f"val AUROC(macro)={macro:.4f}  AP(macro)={metrics['ap/macro']:.4f}")
        out[f"{mode}_pool_auroc_macro"] = macro
        out[f"{mode}_pool_ap_macro"]    = metrics["ap/macro"]
    print("=" * 72 + "\n")
    return out


# ===========================================================================
# Multi-seed orchestrator: cross-seed AUROC mean+/-std and saliency Spearman
# ===========================================================================
def _aggregate_seeds(per_seed_results: List[Dict], xai_root: Path) -> Dict:
    from xai_callbacks1 import saliency_spearman
    aurocs = [r["best_auroc"] for r in per_seed_results if r.get("best_auroc", -1) >= 0]
    agg: Dict = {
        "n_seeds": len(per_seed_results),
        "best_auroc_mean": float(np.mean(aurocs)) if aurocs else float("nan"),
        "best_auroc_std":  float(np.std(aurocs))  if aurocs else float("nan"),
        "per_seed_best_auroc": aurocs,
    }
    # Cross-seed saliency stability per method.
    methods = ["headattn", "gradcam", "ig", "occlusion"]
    stability: Dict[str, Dict[str, float]] = {}
    seed_dirs = sorted([Path(r["xai_out_dir"]) for r in per_seed_results
                        if r.get("xai_out_dir")])
    if len(seed_dirs) >= 2:
        # Match probes by filename stem across seeds.
        for method in methods:
            per_probe: Dict[str, List[np.ndarray]] = {}
            for sd in seed_dirs:
                raw = sd / method / "raw"
                if not raw.exists():
                    continue
                for npy in raw.glob("*.npy"):
                    per_probe.setdefault(npy.stem, []).append(np.load(npy))
            rs = []
            for stem, maps in per_probe.items():
                if len(maps) >= 2:
                    rs.append(saliency_spearman(maps))
            rs = [r for r in rs if not (isinstance(r, float) and np.isnan(r))]
            stability[method] = {
                "mean_pairwise_spearman": float(np.mean(rs)) if rs else float("nan"),
                "n_probes": len(rs),
            }
    agg["saliency_stability"] = stability
    out_path = xai_root / "multiseed_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"[multiseed] summary -> {out_path}")
    return agg


def main():
    args = parse_args()

    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    cache_dir = Path(args.cache_dir) if args.cache_dir else SHARED_FEATURE_CACHE
    labels = _load_ctrate_labels()

    # ---- Linear-probe ceiling ----
    if args.linear_probe_ceiling:
        linear_probe_ceiling(args, cache_dir, labels, device)

    # ---- Feature baseline (shared across seeds) ----
    baseline = None
    if not args.no_baseline:
        items = CachedFeatureDataset("train", cache_dir, max_samples=args.max_train,
                                     labels=labels).items
        baseline = _compute_feature_baseline(
            items, cache_dir,
            cache_path=cache_dir / "feats_mean.pt",
        )
    args.feature_baseline = baseline

    # ---- Pointing-game GT (shared across seeds) ----
    pointing_gt = None
    vol_shape_lookup = None
    if not args.no_pointing_game and not args.no_xai:
        pointing_gt = load_pointing_game_gt()
        if pointing_gt:
            # Only resolve vol shapes for volumes that have GT bboxes AND a
            # cached feature file (i.e., possible probes).
            ds_train = CachedFeatureDataset("train", cache_dir, max_samples=args.max_train, labels=labels)
            ds_val   = CachedFeatureDataset("val",   cache_dir, max_samples=args.max_val,   labels=labels,
                                            val_source=args.val_source)
            candidate_names = {it["name"] for it in ds_val.items} | {it["name"] for it in ds_train.items}
            target_names = [n for n in pointing_gt.keys() if n in candidate_names]
            print(f"[gt] resolving CT shapes for {len(target_names)} volumes (this can take a minute)...")
            vol_shape_lookup = build_vol_shape_lookup(target_names)
            print(f"[gt] resolved shapes for {len(vol_shape_lookup)} / {len(target_names)} volumes")
    args.pointing_gt = pointing_gt
    args.vol_shape_lookup = vol_shape_lookup

    # ---- Multi-seed loop ----
    global CKPT_DIR
    base_seed = args.seed
    base_ckpt_dir = CKPT_DIR
    base_xai_dir  = Path(args.xai_out_dir) if args.xai_out_dir else XAI_DIR
    per_seed_results: List[Dict] = []
    for s in range(args.seeds):
        args.seed = base_seed + s
        # Per-seed checkpoint dir (don't clobber best.pt across seeds)
        CKPT_DIR = base_ckpt_dir / f"seed_{args.seed}" if args.seeds > 1 else base_ckpt_dir
        print(f"\n{'#'*72}\n# Seed {args.seed} ({s+1}/{args.seeds})  ckpts={CKPT_DIR}\n{'#'*72}")
        res = train(args)
        per_seed_results.append(res)

    CKPT_DIR = base_ckpt_dir  # restore

    if args.seeds > 1:
        _aggregate_seeds(per_seed_results, base_xai_dir)


if __name__ == "__main__":
    main()
