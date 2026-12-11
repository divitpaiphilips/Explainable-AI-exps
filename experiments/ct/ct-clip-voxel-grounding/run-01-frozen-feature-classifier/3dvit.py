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
We use the full ReXGroundingCT pool (3042 volumes, 2766 patients) and apply
a patient-grouped 80/20 split (seed=42). Train and val therefore come from
the SAME distribution -- critical, because ReXGroundingCT was curated by its
authors to favor scans with detailed grounded reports, which made its class
prevalence very different from generic CT-RATE valid (e.g., Hiatal hernia
appeared in only 0.3% of ReXGroundingCT but 19% of CT-RATE valid).
  * --val-source rex80 (default): train=2410 (2212 patients), val=632 (554 patients)
  * --val-source ctrate: legacy, full leakage-filtered CT-RATE valid (~2062 vols).
    Has severe label-shift vs train; macro-AUROC drifts <0.5 in practice.
  * --val-source rexgrounding: legacy ReXGroundingCT 50-scan val (smoke tests only).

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

# Disable HF's parallel transfer helper -- it has been observed to deadlock
# against the per-file cache lock when multiple downloads happen in quick
# succession from the same process, which is exactly what happens here when
# the XAI logger pulls preview CT volumes after loading the label CSVs.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
# Fail fast on stalled downloads instead of hanging indefinitely.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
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

CKPT_DIR = _THIS_DIR / "checkpoints"
XAI_DIR  = _THIS_DIR / "xai_snapshots"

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
    """Return the leakage-free CT-RATE valid volume list (legacy --val-source ctrate).

    Built once and cached. Defined as: every VolumeName in CT-RATE's
    valid_predicted_labels.csv whose patient is NOT in the ReXGroundingCT
    train split. Currently 2062 volumes from 921 patients.
    """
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
    """Patient-grouped 80/20 split over the full ReXGroundingCT pool.

    Combines `dataset.json`'s train+val (3042 unique volumes, 2766 patients),
    then assigns whole patients to train or val. Cached to `rex80_split.json`
    for reproducibility; delete that file to regenerate.

    Returns {"train": [names], "val": [names]}.
    """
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
        self.val_source = val_source if split == "val" else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        name = it["name"]
        stem = Path(name).stem
        # Use a context manager so the .npz file handle is closed deterministically;
        # leaking file descriptors across DataLoader workers eventually exhausts ulimit.
        with np.load(self.cache_dir / f"{stem}.npz") as nz:
            arr = nz["feats"].copy()                             # (24,24,24,512) fp16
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
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu"); gpu_name = "cpu"
    print(f"[env] device={device} ({gpu_name})  cache={SHARED_FEATURE_CACHE}", flush=True)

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

    # Use forkserver so DataLoader workers do NOT inherit the parent's CUDA
    # context. fork() with an already-initialised CUDA context is the classic
    # cause of unkillable D-state worker procs on this machine.
    import multiprocessing as _mp
    mp_ctx = _mp.get_context("forkserver") if args.workers > 0 else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        drop_last=True, persistent_workers=(args.workers > 0),
        multiprocessing_context=mp_ctx,
    )
    val_workers = max(0, args.workers // 2)
    val_loader = DataLoader(
        val_ds, batch_size=max(1, args.batch_size), shuffle=False,
        num_workers=val_workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(val_workers > 0),
        multiprocessing_context=mp_ctx if val_workers > 0 else None,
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
            from xai_callbacks import TrainingXAILogger
            xai_logger = TrainingXAILogger(
                val_dataset=val_ds,
                category_names=CATEGORIES,
                grid=GRID,
                out_dir=Path(args.xai_out_dir) if args.xai_out_dir else XAI_DIR,
                device=device,
                num_probes=args.xai_num_probes,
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
              f"AP(macro)={macro_ap:.4f}  AP(micro)={micro_ap:.4f}  ({dt:.1f}s)", flush=True)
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

    if xai_logger is not None:
        best = CKPT_DIR / "best.pt"
        if best.exists():
            print("[xai] loading best.pt for final snapshot ...")
            ck = torch.load(best, map_location=device, weights_only=False)
            head.load_state_dict(ck["head"])
        xai_logger.final_snapshot(head)

    print(f"[done] best AUROC(macro)={state.best_auroc:.4f}")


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
    p.add_argument("--val-source",   type=str,   default="rex80",
                   choices=["rex80", "ctrate", "rexgrounding"],
                   help="rex80 (default) = patient-grouped 80/20 split of ReXGroundingCT pool "
                        "(train=2410, val=632, same distribution). "
                        "ctrate = legacy full CT-RATE valid (~2062 vols, has label shift). "
                        "rexgrounding = legacy ReXGroundingCT 50-vol val (smoke tests).")
    p.add_argument("--cache-dir",    type=str,   default=None)
    p.add_argument("--resume",       type=str,   default="")
    p.add_argument("--gpu",          type=int,   default=1)

    p.add_argument("--xai-every",     type=int, default=2)
    p.add_argument("--xai-num-probes",type=int, default=4)
    p.add_argument("--xai-out-dir",   type=str, default="")
    p.add_argument("--no-xai",        action="store_true")

    p.add_argument("--smoke-test",    action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        args.epochs = 2
        args.batch_size = 2
        args.workers = 0
        args.max_train = 8
        args.max_val = 4
        args.val_source = "rexgrounding"  # smoke test uses the small legacy val
        args.xai_every = 1
        args.xai_num_probes = 2

    return args


if __name__ == "__main__":
    train(parse_args())
