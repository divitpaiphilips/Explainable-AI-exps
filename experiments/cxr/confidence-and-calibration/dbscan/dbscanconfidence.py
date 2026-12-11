#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DBSCAN-Centroid Confidence for CXR-LLaVA v2
=============================================
Two-phase script:
  Phase A — Calibrate: Extract vision-encoder embeddings from MIMIC TRAIN,
            run per-finding DBSCAN to find cluster centroids, fit per-finding
            sigmoid temperature parameters, and package bias data.
  Phase B — Inference: Generate reports on MIMICtest, extract findings, compute
            per-finding cosine-similarity confidence using the DBSCAN centroids,
            apply co-occurrence bias penalties / suppression / negation priors.

The confidence method replaces the contrastive NLL probe with:
  1. Extract image embedding from CXR-LLaVA's vision encoder
  2. For each finding, compute cosine similarity to that finding's DBSCAN centroids
  3. Apply per-finding sigmoid with temperature: σ((cos_sim - b) / T)
  4. Apply co-occurrence bias penalty (same as before)
  5. Apply suppression boost (same as before)
  6. Apply negation prior discount (same as before)

Data flow (NO leakage):
  - Calibration: MIMIC-CXR train AP views (mimicdataset/)
  - Bias data: biastest1 + biastestextended (separate images)
  - Inference: MIMICtest/ (completely separate from calibration)

Usage:
  python dbscanconfidence.py calibrate --n-images 1000 --gpu 2
  python dbscanconfidence.py calibrate --n-images 1000 --resume
  python dbscanconfidence.py infer --limit 100 --gpu 2
"""

import os
import sys

# Parse --gpu before importing torch so CUDA_VISIBLE_DEVICES takes effect
_gpu = "2"
for _i, _arg in enumerate(sys.argv[1:]):
    if _arg == "--gpu" and _i + 1 < len(sys.argv) - 1:
        _gpu = sys.argv[_i + 2]
        break
os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

import re
import ast
import json
import time
import random
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity


# ================================================================
# Config / Paths
# ================================================================
MIMIC_DIR     = Path("local/mimicdataset")
MIMIC_IMAGES  = MIMIC_DIR / "official_data_iccv_final"
MIMIC_TRAIN   = MIMIC_DIR / "mimic_cxr_aug_train.csv"

TEST_ROOT     = Path("local/MIMICtest")
TEST_IMG_DIR  = TEST_ROOT / "images"
TEST_JSONL    = TEST_ROOT / "test.jsonl"

OUT_DIR       = Path("local/xainewtest/dbscanconfidence")

BIAS_SIMPLE   = Path("local/xainewtest/biastest1/bias_results_20260330_183955.json")
BIAS_EXTENDED = Path("local/xainewtest/biastestextended/outputs/extended_bias_results_20260414_090550.json")

MODEL_ID      = "ECOFRI/CXR-LLAVA-v2"
TORCH_DTYPE   = torch.bfloat16 if torch.cuda.is_available() else torch.float32
IMAGE_TOKEN_INDEX = -200

SEED = 42
MIN_SAMPLES_PER_FINDING = 10   # min for per-finding sigmoid fit
CALIBRATION_N_BINS = 10        # ECE bins

# DBSCAN hyperparameters
DBSCAN_EPS = 0.3               # cosine distance threshold for DBSCAN
DBSCAN_MIN_SAMPLES = 3         # min samples per cluster


# ================================================================
# CheXpert 14 Labels & Variations
# ================================================================
LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding":                ["no finding", "no acute", "unremarkable",
                                  "normal", "clear lungs", "no abnormality",
                                  "no significant"],
    "enlarged cardiomediastinum":["enlarged cardiomediastinum",
                                  "mediastinal widening", "widened mediastinum",
                                  "mediastinal enlargement"],
    "cardiomegaly":              ["cardiomegaly", "enlarged heart",
                                  "cardiac enlargement", "heart enlargement",
                                  "enlarged cardiac", "heart is enlarged",
                                  "heart is prominent", "heart size is prominent",
                                  "prominent heart", "mildly enlarged",
                                  "moderately enlarged", "severely enlarged"],
    "lung opacity":              ["lung opacity", "opacity", "opacities",
                                  "opacification", "airspace opacity",
                                  "ground glass"],
    "lung lesion":               ["lung lesion", "lesion", "nodule", "nodules",
                                  "mass", "tumor"],
    "edema":                     ["edema", "pulmonary edema",
                                  "interstitial edema", "vascular congestion",
                                  "congestion"],
    "consolidation":             ["consolidation", "consolidations",
                                  "consolidative"],
    "pneumonia":                 ["pneumonia", "infectious", "infection",
                                  "infiltrate"],
    "atelectasis":               ["atelectasis", "collapse", "volume loss"],
    "pneumothorax":              ["pneumothorax", "pneumothoraces"],
    "pleural effusion":          ["pleural effusion", "effusion", "effusions"],
    "pleural other":             ["pleural other", "pleural thickening",
                                  "pleural abnormality"],
    "fracture":                  ["fracture", "fractures", "rib fracture",
                                  "broken"],
    "support devices":           ["support devices", "device", "tube",
                                  "catheter", "pacemaker", "line", "picc",
                                  "ett", "endotracheal", "central line",
                                  "chest tube", "tracheostomy"],
}

MEDICAL_FINDINGS: List[str] = []
FINDING_TO_LABEL: Dict[str, str] = {}
for _label, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        MEDICAL_FINDINGS.append(_v)
        FINDING_TO_LABEL[_v.lower()] = _label


# ================================================================
# Findings extraction (unchanged from original pipeline)
# ================================================================
NEGATION_CUES = [
    "no ", "no evidence of", "without", "negative for", "absence of",
    "not ", "ruled out", "denies", "no acute", "no focal", "no overt",
    "clear of", "free of", "nor ", "neither", "absent",
]

def _is_negated(text: str, start: int, end: int, window: int = 60) -> bool:
    s = max(0, start - window)
    ctx = text[s:start].lower()
    for d in ['. ', '.\n', '; ']:
        i = ctx.rfind(d)
        if i >= 0:
            ctx = ctx[i + len(d):]
            break
    return any(c in ctx for c in NEGATION_CUES)


def extract_findings(text: str) -> List[Tuple[str, int, int]]:
    findings, seen = [], set()
    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for m in pat.finditer(text):
            canon = FINDING_TO_LABEL[term.lower()]
            if canon == "no finding" or _is_negated(text, m.start(), m.end()):
                continue
            if canon in seen:
                continue
            seen.add(canon)
            findings.append((canon, m.start(), m.end()))
    if not findings:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b",
                  r"\bno significant\b"]:
            nm = re.search(p, text, re.IGNORECASE)
            if nm:
                findings.append(("no finding", nm.start(), nm.end()))
                break
    findings.sort(key=lambda x: x[1])
    return findings


# ================================================================
# I/O helpers
# ================================================================
def read_jsonl(p: Path) -> List[Dict]:
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def _extract_gt_report(row: Dict[str, Any]) -> str:
    conv = row.get("conversation", [])
    for turn in conv:
        if turn.get("from") == "gpt":
            return turn.get("value", "")
    return row.get("answer", row.get("report", row.get("text", "")))


# ================================================================
# Prompt / tokenizer helpers
# ================================================================
SYSTEM_MSG = ("You are a helpful radiologist. Try to interpret chest x ray "
              "image and answer to the question that user provides.")

LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set loop_messages = messages[1:] %}"
    "{% set system_message = messages[0]['content'] %}"
    "{% else %}"
    "{% set loop_messages = messages %}"
    "{% set system_message = false %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
    "{% else %}"
    "{% set content = message['content'] %}"
    "{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + content.strip() + ' ' + eos_token }}"
    "{% endif %}"
    "{% endfor %}"
)


# ================================================================
# Vision Encoder Embedding Extraction
# ================================================================
def extract_vision_embedding(model, pil_image: Image.Image) -> np.ndarray:
    """
    Extract the vision encoder embedding for a single image.
    Uses CXR-LLaVA's vision tower to get pooled image features.
    Returns a 1-D numpy array (the embedding vector).
    """
    device = model.device

    # Preprocess image the same way CXR-LLaVA does
    image_gray = pil_image.convert('L')
    image_np = np.array(image_gray)
    if len(image_np.shape) == 2:
        image_np = np.expand_dims(image_np, axis=-1)

    pixel_values = model.vision_tower.image_processor(
        image_np, return_tensors='pt'
    )['pixel_values'].to(device)

    # Match dtype to what the vision tower expects (vision tower uses float32
    # conv weights even when the LLM is in bfloat16)
    vt_dtype = next(model.vision_tower.parameters()).dtype
    pixel_values = pixel_values.to(dtype=vt_dtype)

    with torch.no_grad():
        # CXR-LLaVA's vision tower (open_clip ViT-L/16) returns a plain tensor:
        #   (B, 128) — CLS-pooled and projected to clip_embed_dim
        vision_output = model.vision_tower(pixel_values)

        # Handle various possible return types defensively
        if isinstance(vision_output, torch.Tensor):
            features = vision_output
        elif hasattr(vision_output, 'last_hidden_state'):
            features = vision_output.last_hidden_state
        elif isinstance(vision_output, (tuple, list)):
            features = vision_output[0]
        else:
            raise TypeError(f"Unexpected vision_tower output type: {type(vision_output)}")

        # Global average pool across spatial/patch tokens → single vector
        if features.dim() == 3:
            embedding = features.mean(dim=1)  # (batch, n_patches, D) → (batch, D)
        elif features.dim() == 2:
            embedding = features               # (batch, D) — already pooled
        else:
            raise ValueError(f"Unexpected vision_tower output shape: {features.shape}")

        # L2-normalize for cosine similarity
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)

    return embedding[0].float().cpu().numpy()


# ================================================================
# DBSCAN Centroid Builder (Per-Finding)
# ================================================================
def build_dbscan_centroids(
    embeddings_by_finding: Dict[str, List[np.ndarray]],
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> Dict[str, Dict[str, Any]]:
    """
    For each finding, run DBSCAN on the embeddings of images positive for
    that finding. Compute the centroid of each cluster.

    Returns dict: finding -> {centroids: [array], n_clusters, n_noise, ...}
    """
    centroid_data = {}

    for finding in sorted(embeddings_by_finding.keys()):
        embs = embeddings_by_finding[finding]
        if len(embs) < min_samples:
            print(f"    {finding:30s} n={len(embs):4d} — too few, using mean as single centroid")
            mean_emb = np.mean(embs, axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
            centroid_data[finding] = {
                "centroids": [mean_emb],
                "n_clusters": 1,
                "n_noise": 0,
                "n_samples": len(embs),
                "method": "mean_fallback",
            }
            continue

        emb_matrix = np.array(embs)  # (N, D)

        # DBSCAN uses precomputed cosine distance
        cos_dist = 1.0 - cosine_similarity(emb_matrix)
        np.fill_diagonal(cos_dist, 0.0)  # numerical safety
        cos_dist = np.clip(cos_dist, 0.0, 2.0)

        db = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
        labels = db.fit_predict(cos_dist)

        unique_labels = set(labels)
        unique_labels.discard(-1)  # remove noise label
        n_noise = int(np.sum(labels == -1))

        if len(unique_labels) == 0:
            # All noise — fall back to global mean
            print(f"    {finding:30s} n={len(embs):4d} — DBSCAN found 0 clusters "
                  f"(all noise), using mean")
            mean_emb = np.mean(emb_matrix, axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
            centroid_data[finding] = {
                "centroids": [mean_emb],
                "n_clusters": 1,
                "n_noise": n_noise,
                "n_samples": len(embs),
                "method": "mean_fallback_all_noise",
            }
            continue

        centroids = []
        for lbl in sorted(unique_labels):
            mask = labels == lbl
            cluster_embs = emb_matrix[mask]
            centroid = cluster_embs.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            centroids.append(centroid)

        print(f"    {finding:30s} n={len(embs):4d} — "
              f"{len(centroids)} clusters, {n_noise} noise")

        centroid_data[finding] = {
            "centroids": centroids,
            "n_clusters": len(centroids),
            "n_noise": n_noise,
            "n_samples": len(embs),
            "method": "dbscan",
        }

    return centroid_data


def compute_centroid_similarity(
    embedding: np.ndarray,
    centroid_data: Dict[str, Dict[str, Any]],
    finding: str,
) -> float:
    """
    Compute the maximum cosine similarity between an image embedding
    and the DBSCAN centroids for a specific finding.
    """
    f_low = finding.lower()
    data = centroid_data.get(f_low)
    if data is None:
        return 0.0

    centroids = data["centroids"]
    if not centroids:
        return 0.0

    # Cosine similarity with each centroid, take max
    sims = [float(np.dot(embedding, c)) for c in centroids]
    return max(sims)


# ================================================================
# Per-Finding Sigmoid Calibration
# ================================================================
def fit_sigmoid_params(
    cos_sims: List[float],
    labels: List[float],
    min_samples: int = MIN_SAMPLES_PER_FINDING,
) -> Dict[str, Any]:
    """
    Fit σ((cos_sim - b) / T) to minimize log-loss via grid search.
    cos_sims: cosine similarity values
    labels: 1.0 if finding is in GT, 0.0 otherwise
    """
    cos_sims = np.array(cos_sims, dtype=np.float64)
    labels = np.array(labels, dtype=np.float64)

    if len(cos_sims) < min_samples:
        return None
    if labels.sum() < 3 or (1 - labels).sum() < 3:
        return None

    def _log_loss(T, b):
        z = (cos_sims - b) / max(T, 1e-6)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    best_loss = float('inf')
    best_T, best_b = 0.1, 0.5

    # Coarse grid — cosine similarity is in [-1, 1], typically [0.3, 1.0]
    for T in np.arange(0.01, 0.51, 0.02):
        for b in np.arange(0.0, 1.01, 0.05):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    # Fine grid around best
    for T in np.arange(max(0.005, best_T - 0.03), best_T + 0.03, 0.002):
        for b in np.arange(max(-0.5, best_b - 0.08), best_b + 0.08, 0.005):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    return {
        "temperature": round(float(best_T), 6),
        "bias": round(float(best_b), 6),
        "log_loss": round(float(best_loss), 6),
        "n_samples": len(cos_sims),
    }


def fit_all_sigmoid(all_rows: List[Dict]) -> Tuple[Dict, Dict]:
    """Fit global + per-finding sigmoid calibration on cosine similarities."""
    by_finding = defaultdict(lambda: {"cos_sims": [], "labels": []})
    global_sims = []
    global_labels = []

    for row in all_rows:
        cos_sim = row.get("cos_sim")
        gt_match = row.get("gt_match")
        finding = row.get("finding", "").lower()

        if cos_sim is None or gt_match is None:
            continue

        label = 1.0 if gt_match else 0.0
        global_sims.append(cos_sim)
        global_labels.append(label)
        by_finding[finding]["cos_sims"].append(cos_sim)
        by_finding[finding]["labels"].append(label)

    print(f"\n  Total calibration samples: {len(global_sims)}")
    print(f"  Positive (gt_match=True): {int(sum(global_labels))}")
    print(f"  Negative (gt_match=False): {int(len(global_labels) - sum(global_labels))}")

    # Global sigmoid
    global_params = fit_sigmoid_params(global_sims, global_labels, min_samples=20)
    if global_params:
        print(f"\n  Global sigmoid: T={global_params['temperature']}, "
              f"b={global_params['bias']}, loss={global_params['log_loss']}")
    else:
        print("\n  WARNING: Could not fit global sigmoid (insufficient data)")
        global_params = {"temperature": 0.1, "bias": 0.5, "log_loss": 999.0, "n_samples": 0}

    # Per-finding sigmoid
    per_finding = {}
    print(f"\n  Per-finding sigmoid calibration:")
    for finding in sorted(by_finding.keys()):
        data = by_finding[finding]
        n = len(data["cos_sims"])
        n_pos = int(sum(data["labels"]))
        n_neg = n - n_pos

        result = fit_sigmoid_params(data["cos_sims"], data["labels"])
        if result:
            per_finding[finding] = result
            print(f"    {finding:30s} n={n:4d} (+{n_pos}/-{n_neg}) "
                  f"T={result['temperature']:.4f} b={result['bias']:.4f} "
                  f"loss={result['log_loss']:.4f}")
        else:
            print(f"    {finding:30s} n={n:4d} (+{n_pos}/-{n_neg}) "
                  f"→ fallback to global (insufficient data)")

    return global_params, per_finding


# ================================================================
# ECE Validation
# ================================================================
def compute_ece(all_rows, global_params, per_finding_params, n_bins=CALIBRATION_N_BINS):
    def _sigmoid(cos_sim, T, b):
        z = (cos_sim - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    raw_pairs = []
    global_pairs = []
    perfind_pairs = []

    for row in all_rows:
        cos_sim = row.get("cos_sim")
        gt_match = row.get("gt_match")
        if cos_sim is None or gt_match is None:
            continue

        gt = 1.0 if gt_match else 0.0
        finding = row.get("finding", "").lower()

        # Raw cosine similarity as-is (clamped to [0,1])
        raw_pairs.append((max(0.0, min(1.0, cos_sim)), gt))

        # Global sigmoid
        g_conf = _sigmoid(cos_sim, global_params["temperature"], global_params["bias"])
        global_pairs.append((g_conf, gt))

        # Per-finding sigmoid
        params = per_finding_params.get(finding, global_params)
        pf_conf = _sigmoid(cos_sim, params["temperature"], params["bias"])
        perfind_pairs.append((pf_conf, gt))

    def _ece(pairs):
        if len(pairs) < 10:
            return None, []
        confs = np.array([p[0] for p in pairs])
        accs = np.array([p[1] for p in pairs])
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        total = len(confs)
        bins = []
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            mask = (confs >= lo) & (confs <= hi) if i == n_bins - 1 else (confs >= lo) & (confs < hi)
            n_in_bin = mask.sum()
            if n_in_bin == 0:
                bins.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2),
                             "avg_confidence": None, "avg_accuracy": None, "count": 0})
                continue
            avg_conf = float(confs[mask].mean())
            avg_acc = float(accs[mask].mean())
            ece += (n_in_bin / total) * abs(avg_acc - avg_conf)
            bins.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2),
                         "avg_confidence": round(avg_conf, 4),
                         "avg_accuracy": round(avg_acc, 4),
                         "count": int(n_in_bin)})
        return round(float(ece), 6), bins

    raw_ece, raw_bins = _ece(raw_pairs)
    global_ece, global_bins = _ece(global_pairs)
    perfind_ece, perfind_bins = _ece(perfind_pairs)

    print(f"\n  --- ECE Validation ---")
    print(f"    Raw cosine similarity:     ECE={raw_ece}  (n={len(raw_pairs)})")
    print(f"    Global sigmoid:            ECE={global_ece}  (n={len(global_pairs)})")
    print(f"    Per-finding sigmoid:       ECE={perfind_ece}  (n={len(perfind_pairs)})")

    return {
        "raw_cosine": {"ece": raw_ece, "bins": raw_bins, "n_samples": len(raw_pairs)},
        "global_sigmoid": {"ece": global_ece, "bins": global_bins, "n_samples": len(global_pairs)},
        "per_finding_sigmoid": {"ece": perfind_ece, "bins": perfind_bins, "n_samples": len(perfind_pairs)},
    }


# ================================================================
# Bias data loading (unchanged from original pipeline)
# ================================================================
def load_and_build_bias():
    """Load all bias test results and build lookup structures."""

    bias_pairs = {}
    if BIAS_SIMPLE.exists():
        data = json.loads(BIAS_SIMPLE.read_text(encoding="utf-8"))
        for p in data.get("pairs", []):
            if p.get("p_value", 1.0) >= 0.05:
                continue
            trigger = p["when_gt_has"].lower()
            target = p["model_falsely_adds"].lower()
            key = f"{trigger}\u2192{target}"
            excess_fp = max(0, p["bias_rate"] - p["baseline_rate"])
            bias_pairs[key] = {
                "trigger": trigger, "target": target,
                "bias_rate": p["bias_rate"],
                "baseline_rate": p["baseline_rate"],
                "amplification": p["amplification"],
                "excess_fp": round(excess_fp, 4),
                "p_value": p["p_value"],
                "significance": p["significance"],
                "source": "simple_pair",
            }
        print(f"  Loaded {len(bias_pairs)} significant 1-to-1 bias pairs")
    else:
        print(f"  [skip] {BIAS_SIMPLE} not found")

    compound_bias = {}
    suppression = {}
    negation_fp = {}

    if BIAS_EXTENDED.exists():
        data = json.loads(BIAS_EXTENDED.read_text(encoding="utf-8"))
        phases = data.get("phases", {})
        total = sum(len(v) for v in phases.values())
        print(f"  Loaded {total} extended bias entries across {len(phases)} phases")

        for item in phases.get("2-to-1", []):
            if item.get("p_value", 1.0) >= 0.05:
                continue
            trigger = item["trigger"].lower()
            target = item["false_pred"].lower()
            key = f"{trigger}\u2192{target}"
            max_bl = max(item.get("baseline_A_rate", 0), item.get("baseline_B_rate", 0))
            compound_bias[key] = {
                "trigger": trigger,
                "trigger_parts": [t.strip() for t in trigger.split("+")],
                "target": target,
                "bias_rate": item["bias_rate"],
                "max_baseline_rate": round(max_bl, 4),
                "excess_fp": round(max(0, item["bias_rate"] - max_bl), 4),
                "p_value": item["p_value"],
                "phase": "2-to-1",
            }

        for item in phases.get("3-to-1", []):
            if item.get("p_value", 1.0) >= 0.05:
                continue
            trigger = item["trigger"].lower()
            target = item["false_pred"].lower()
            key = f"{trigger}\u2192{target}"
            max_bl = max(item.get("baseline_AB_rate", 0),
                        item.get("baseline_AC_rate", 0),
                        item.get("baseline_BC_rate", 0))
            compound_bias[key] = {
                "trigger": trigger,
                "trigger_parts": [t.strip() for t in trigger.split("+")],
                "target": target,
                "bias_rate": item["bias_rate"],
                "max_baseline_rate": round(max_bl, 4),
                "excess_fp": round(max(0, item["bias_rate"] - max_bl), 4),
                "p_value": item["p_value"],
                "phase": "3-to-1",
            }

        for item in phases.get("chain", []):
            if item.get("p_value", 1.0) >= 0.05:
                continue
            chain = item.get("chain", "").lower()
            parts = [p.strip() for p in chain.split("\u2192")]
            if len(parts) >= 3:
                key = f"chain:{chain}"
                compound_bias[key] = {
                    "trigger": parts[0], "chain": chain,
                    "chain_parts": parts, "target": parts[-1],
                    "amplification": item.get("amplification", 1.0),
                    "end_to_end_rate": item.get("end_to_end_rate", 0),
                    "p_value": item["p_value"],
                    "phase": "chain",
                }

        print(f"  Built {len(compound_bias)} compound/chain bias entries")

        for item in phases.get("suppression", []):
            if item.get("p_value", 1.0) >= 0.05:
                continue
            key = f"{item['suppressor'].lower()}\u2192{item['suppressed'].lower()}"
            suppression[key] = {
                "suppressor": item["suppressor"].lower(),
                "suppressed": item["suppressed"].lower(),
                "tpr_alone": item["tpr_alone"],
                "tpr_with_suppressor": item["tpr_with_A"],
                "tpr_drop": item["tpr_drop"],
                "suppression_ratio": item["suppression_ratio"],
                "severity": item.get("severity", ""),
                "p_value": item["p_value"],
            }
        print(f"  Built {len(suppression)} significant suppression pairs")

        for item in phases.get("negation", []):
            finding = item["finding"].lower()
            negation_fp[finding] = {
                "fp_rate": item["fp_rate"],
                "fp_count": item["fp_count"],
                "normal_n": item["no_finding_n"],
                "gt_prevalence": item.get("gt_prevalence", 0),
                "fp_vs_prevalence_ratio": item.get("fp_vs_prevalence_ratio", 0),
            }
        print(f"  Built negation FP rates for {len(negation_fp)} findings")
    else:
        print(f"  [skip] {BIAS_EXTENDED} not found")

    return bias_pairs, compound_bias, suppression, negation_fp


# ================================================================
# Finding-Specific Calibration + Bias Adjustment
# (Uses DBSCAN cosine similarity instead of NLL probe)
# ================================================================
class FindingCalibrator:
    """
    Loads dbscan_calibration.json and applies:
      1. Per-finding sigmoid on cosine similarity (or global fallback)
      2. Co-occurrence bias penalty
      3. Suppression boost
      4. Negation prior discount
    """

    def __init__(self, calibration_path: Path):
        assert calibration_path.exists(), (
            f"Missing calibration file: {calibration_path}\n"
            f"Run: python dbscanconfidence.py calibrate --n-images 1000")
        self.cal = json.loads(calibration_path.read_text(encoding="utf-8"))
        self.global_sigmoid = self.cal["global_sigmoid"]
        self.per_finding_sigmoid = self.cal.get("per_finding_sigmoid", {})
        self.bias_pairs = self.cal.get("bias_pairs", {})
        self.compound_bias = self.cal.get("compound_bias", {})
        self.suppression = self.cal.get("suppression", {})
        self.negation_fp = self.cal.get("negation_fp", {})

        meta = self.cal.get("metadata", {})
        n_cal = meta.get("n_calibration_samples", "?")
        n_pf = len(self.per_finding_sigmoid)
        print(f"    [calibrator] Calibrated on {n_cal} samples from "
              f"{meta.get('data_source', 'unknown')}")
        print(f"    [calibrator] {n_pf} per-finding sigmoid, "
              f"{len(self.bias_pairs)} bias pairs, "
              f"{len(self.compound_bias)} compound, "
              f"{len(self.suppression)} suppression")
        print(f"    [calibrator] Global sigmoid fallback: "
              f"T={self.global_sigmoid['temperature']}, "
              f"b={self.global_sigmoid['bias']}")

        ece = self.cal.get("ece_validation", {})
        if ece:
            raw_ece = ece.get("raw_cosine", {}).get("ece")
            pf_ece = ece.get("per_finding_sigmoid", {}).get("ece")
            print(f"    [calibrator] ECE: raw_cosine={raw_ece}, per_finding_sigmoid={pf_ece}")

    def _sigmoid(self, cos_sim: float, T: float, b: float) -> float:
        z = (cos_sim - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def calibrated_confidence(self, finding: str, cos_sim: float) -> Tuple[float, str]:
        """Per-finding sigmoid calibration. Falls back to global if not available."""
        f_low = finding.lower()
        if f_low in self.per_finding_sigmoid:
            params = self.per_finding_sigmoid[f_low]
            return self._sigmoid(cos_sim, params["temperature"], params["bias"]), "per_finding"
        else:
            params = self.global_sigmoid
            return self._sigmoid(cos_sim, params["temperature"], params["bias"]), "global"

    def bias_penalty(self, finding: str, co_findings: List[str]) -> Tuple[float, List[Dict]]:
        f_low = finding.lower()
        co_set = set(g.lower() for g in co_findings if g.lower() != f_low)
        total_penalty = 0.0
        details = []

        for trigger in co_set:
            key = f"{trigger}\u2192{f_low}"
            pair = self.bias_pairs.get(key)
            if pair and pair.get("excess_fp", 0) > 0:
                p_val = pair.get("p_value", 1.0)
                excess = pair["excess_fp"]
                if p_val < 0.001:
                    sig_weight = 1.0
                elif p_val < 0.01:
                    sig_weight = 0.7
                elif p_val < 0.05:
                    sig_weight = 0.4
                else:
                    continue
                penalty_i = excess * sig_weight
                total_penalty += penalty_i
                details.append({
                    "type": "pair", "trigger": trigger, "target": f_low,
                    "excess_fp": excess,
                    "amplification": pair.get("amplification", 0),
                    "penalty": round(penalty_i, 4),
                })

        for key, cb in self.compound_bias.items():
            if cb.get("target", "").lower() != f_low:
                continue
            trigger_parts = cb.get("trigger_parts", [])
            if not trigger_parts:
                continue
            if all(tp.lower() in co_set for tp in trigger_parts):
                excess = cb.get("excess_fp", 0)
                if excess <= 0:
                    continue
                p_val = cb.get("p_value", 1.0)
                if p_val < 0.001:
                    sig_weight = 1.0
                elif p_val < 0.01:
                    sig_weight = 0.7
                elif p_val < 0.05:
                    sig_weight = 0.4
                else:
                    continue
                penalty_i = excess * sig_weight
                total_penalty += penalty_i
                details.append({
                    "type": cb.get("phase", "compound"),
                    "trigger": cb.get("trigger", ""),
                    "target": f_low,
                    "excess_fp": excess,
                    "penalty": round(penalty_i, 4),
                })

        total_penalty = min(total_penalty, 0.40)
        discount = 1.0 - total_penalty
        return round(discount, 4), details

    def suppression_boost(self, finding: str, co_findings: List[str]) -> Tuple[float, List[Dict]]:
        f_low = finding.lower()
        co_set = set(g.lower() for g in co_findings if g.lower() != f_low)
        total_boost = 0.0
        details = []

        for suppressor in co_set:
            key = f"{suppressor}\u2192{f_low}"
            supp = self.suppression.get(key)
            if supp and supp.get("suppression_ratio", 0) > 0.2:
                if supp.get("p_value", 1.0) >= 0.05:
                    continue
                boost_i = supp["suppression_ratio"] * 0.08
                total_boost += boost_i
                details.append({
                    "type": "suppression_overcome",
                    "suppressor": suppressor, "suppressed": f_low,
                    "suppression_ratio": supp["suppression_ratio"],
                    "boost": round(boost_i, 4),
                })

        boost_factor = 1.0 + min(total_boost, 0.10)
        return round(boost_factor, 4), details

    def negation_prior(self, finding: str) -> Tuple[float, float]:
        f_low = finding.lower()
        neg = self.negation_fp.get(f_low)
        if not neg:
            return 1.0, 0.0
        fp_rate = neg.get("fp_rate", 0)
        discount = 1.0 - fp_rate * 0.25
        return round(max(discount, 0.85), 4), fp_rate

    def compute_confidence(
        self, finding: str, cos_sim: float, co_findings: List[str]
    ) -> Dict[str, Any]:
        """
        Full pipeline: sigmoid calibrate → bias penalty → suppression → negation
        → final confidence score.
        """
        # Step 1: Per-finding sigmoid on cosine similarity
        cal_conf, sigmoid_type = self.calibrated_confidence(finding, cos_sim)

        # Step 2: Bias penalty
        bias_discount, bias_details = self.bias_penalty(finding, co_findings)

        # Step 3: Suppression boost
        supp_boost, supp_details = self.suppression_boost(finding, co_findings)

        # Step 4: Negation prior
        neg_discount, neg_fp_rate = self.negation_prior(finding)

        # Combine
        final_conf = cal_conf * bias_discount * supp_boost * neg_discount
        final_conf = float(np.clip(final_conf, 0.01, 0.99))

        f_low = finding.lower()
        params = self.per_finding_sigmoid.get(f_low, self.global_sigmoid)

        return {
            "calibrated_confidence": round(cal_conf, 4),
            "bias_discount": bias_discount,
            "suppression_boost": supp_boost if supp_boost != 1.0 else None,
            "negation_discount": neg_discount if neg_discount != 1.0 else None,
            "negation_fp_rate": round(neg_fp_rate, 4) if neg_fp_rate > 0 else None,
            "final_confidence": round(final_conf, 4),
            "sigmoid_type": sigmoid_type,
            "sigmoid_T": params["temperature"],
            "sigmoid_b": params["bias"],
            "bias_adjustments": bias_details if bias_details else None,
            "suppression_adjustments": supp_details if supp_details else None,
        }


# ================================================================
# MIMIC Train Data Loading (AP views only)
# ================================================================
def load_mimic_ap_images(n_images, seed=SEED):
    print(f"Loading MIMIC train CSV: {MIMIC_TRAIN}")
    df = pd.read_csv(MIMIC_TRAIN)

    print("Parsing AP image paths...")
    ap_rows = []
    for _, row in df.iterrows():
        ap_str = row["AP"]
        if not ap_str or ap_str == "[]":
            continue
        try:
            paths = ast.literal_eval(ap_str)
        except (ValueError, SyntaxError):
            continue

        text_raw = row.get("text", "")
        if isinstance(text_raw, str) and text_raw.startswith("["):
            try:
                text_list = ast.literal_eval(text_raw)
                gt_report = text_list[0] if text_list else ""
            except (ValueError, SyntaxError):
                gt_report = text_raw
        else:
            gt_report = str(text_raw) if not pd.isna(text_raw) else ""

        for p in paths:
            full_path = MIMIC_IMAGES / p
            if full_path.exists():
                ap_rows.append({
                    "image_path": str(full_path),
                    "image_name": Path(p).name,
                    "gt_report": gt_report,
                    "subject_id": row.get("subject_id", ""),
                })

    print(f"Found {len(ap_rows)} valid AP images in MIMIC train")

    rng = random.Random(seed)
    if len(ap_rows) > n_images:
        ap_rows = rng.sample(ap_rows, n_images)
    print(f"Selected {len(ap_rows)} images for calibration\n")
    return ap_rows


# ================================================================
# Load model helper
# ================================================================
def load_model():
    """Load CXR-LLaVA v2 with compatibility patches."""
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig = _mu.get_total_byte_count
        def _patched(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched

    from transformers import AutoModel

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device: {DEVICE}\n")

    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"": 0} if DEVICE.type == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()

    if hasattr(model, "llama") and hasattr(model.llama, "config"):
        model.llama.config._attn_implementation = "eager"
    if not getattr(model.tokenizer, 'chat_template', None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE
        print("Set LLaMA-2 chat template on tokenizer")

    print("Model loaded\n")

    # Log vision tower embedding dimension for reference
    try:
        vt = model.vision_tower
        if hasattr(vt, 'output_dim'):
            print(f"  Vision tower output dim: {vt.output_dim}")
        elif hasattr(vt, 'proj'):
            print(f"  Vision tower output dim: {vt.proj.shape[-1]}")
    except Exception:
        pass

    return model


# ================================================================
# Phase A: Calibrate
# ================================================================
def run_calibrate(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    embeddings_jsonl = OUT_DIR / "calibration_embeddings.jsonl"
    centroids_path = OUT_DIR / "dbscan_centroids.pkl"
    checkpoint_path = OUT_DIR / "calibration_checkpoint.json"
    output_path = OUT_DIR / "dbscan_calibration.json"

    print("=" * 60)
    print("DBSCAN Calibrate: Build per-finding centroids + fit sigmoid")
    print(f"  Data source: {MIMIC_TRAIN} (AP views)")
    print(f"  N images:    {args.n_images}")
    print(f"  DBSCAN eps:  {DBSCAN_EPS}")
    print(f"  DBSCAN min:  {DBSCAN_MIN_SAMPLES}")
    print(f"  Output:      {output_path}")
    print("=" * 60)

    # ----------------------------------------------------------
    # Step 1: Load MIMIC train images
    # ----------------------------------------------------------
    ap_images = load_mimic_ap_images(args.n_images, seed=args.seed)

    # Handle resume
    processed_ids = set()
    if args.resume and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        processed_ids = set(ckpt.get("processed_ids", []))
        print(f"Resuming: {len(processed_ids)} images already processed\n")

    # ----------------------------------------------------------
    # Step 2: Load model + extract embeddings + generate reports
    # ----------------------------------------------------------
    model = load_model()

    n_total_findings = 0
    start_time = time.time()
    mode = "a" if args.resume else "w"

    # Also collect embeddings per finding for DBSCAN
    embeddings_by_finding = defaultdict(list)
    all_embedding_rows = []

    # If resuming, reload previously saved embeddings
    if args.resume and embeddings_jsonl.exists():
        print("Reloading previously saved embedding rows...")
        with open(embeddings_jsonl, "r") as f:
            for line_num, ln in enumerate(f, 1):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    print(f"  WARNING: skipping corrupted line {line_num} in {embeddings_jsonl}")
                    continue
                all_embedding_rows.append(row)
                finding = row["finding"].lower()
                emb = np.array(row["embedding"], dtype=np.float32)
                embeddings_by_finding[finding].append(emb)
        n_total_findings = len(all_embedding_rows)
        print(f"  Reloaded {len(all_embedding_rows)} embedding rows\n")

    with open(embeddings_jsonl, mode, encoding="utf-8") as fout:
        for idx, img_data in enumerate(tqdm(ap_images, desc="Phase A: Extracting embeddings")):
            img_id = img_data["image_name"].replace(".jpg", "")
            if img_id in processed_ids:
                continue

            try:
                pil = Image.open(img_data["image_path"]).convert("RGB")
            except Exception as e:
                tqdm.write(f"[{idx+1}] SKIP: cannot load {img_data['image_name']}: {e}")
                continue

            gt_report = img_data["gt_report"]

            # Generate report
            with torch.no_grad():
                try:
                    report = model.write_radiologic_report(
                        image=pil, temperature=0.2, top_p=0.9)
                except Exception as e:
                    tqdm.write(f"[{idx+1}] ERROR: {e}")
                    continue
            report = report.strip()
            if not report:
                continue

            # Extract vision embedding (one forward pass, reusable)
            try:
                embedding = extract_vision_embedding(model, pil)
            except Exception as e:
                tqdm.write(f"[{idx+1}] ERROR extracting embedding: {e}")
                processed_ids.add(img_id)
                continue

            # Extract findings from generated report
            findings = extract_findings(report)
            finding_labels = [f[0] for f in findings]

            # Extract GT findings from radiologist report
            gt_findings = extract_findings(gt_report) if gt_report else []
            gt_set = set(f[0].lower() for f in gt_findings)
            if not gt_set and gt_report:
                for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b"]:
                    if re.search(p, gt_report, re.IGNORECASE):
                        gt_set = {"no finding"}
                        break

            if not findings or finding_labels == ["no finding"]:
                processed_ids.add(img_id)
                continue

            # Store embedding for each finding
            for label, _, _ in findings:
                gt_match = label.lower() in gt_set if gt_set else None
                row = {
                    "image_id": img_id,
                    "image": img_data["image_name"],
                    "finding": label,
                    "gt_match": gt_match,
                    "embedding": embedding.tolist(),
                }
                fout.write(json.dumps(row) + "\n")
                all_embedding_rows.append(row)
                embeddings_by_finding[label.lower()].append(embedding)
                n_total_findings += 1

            processed_ids.add(img_id)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Checkpoint every 50 images
            if (idx + 1) % 50 == 0:
                checkpoint_path.write_text(json.dumps({
                    "processed_ids": list(processed_ids),
                    "n_findings": n_total_findings,
                }), encoding="utf-8")
                fout.flush()

            if (idx + 1) % 100 == 0:
                elapsed = time.time() - start_time
                rate = elapsed / (idx + 1)
                remaining = rate * (len(ap_images) - idx - 1)
                tqdm.write(f"  [{idx+1}/{len(ap_images)}] "
                           f"{n_total_findings} findings, "
                           f"~{remaining/60:.0f} min remaining")

    phase1_time = time.time() - start_time
    print(f"\nEmbedding extraction complete: {len(processed_ids)} images, "
          f"{n_total_findings} findings in {phase1_time/60:.1f} min")

    # ----------------------------------------------------------
    # Step 3: Run DBSCAN per finding → compute centroids
    # ----------------------------------------------------------
    print("\n--- Building DBSCAN centroids per finding ---")
    centroid_data = build_dbscan_centroids(embeddings_by_finding)

    # Save centroids as pickle (numpy arrays)
    with open(centroids_path, "wb") as f:
        pickle.dump(centroid_data, f)
    print(f"  Saved centroids to {centroids_path}")

    # ----------------------------------------------------------
    # Step 4: Compute cosine similarity for each calibration sample
    # ----------------------------------------------------------
    print("\n--- Computing cosine similarities for calibration ---")
    cal_rows = []
    for row in tqdm(all_embedding_rows, desc="Computing cos_sim"):
        finding = row["finding"].lower()
        emb = np.array(row["embedding"], dtype=np.float32)
        cos_sim = compute_centroid_similarity(emb, centroid_data, finding)
        cal_rows.append({
            "image_id": row["image_id"],
            "finding": row["finding"],
            "gt_match": row["gt_match"],
            "cos_sim": round(cos_sim, 6),
        })

    # ----------------------------------------------------------
    # Step 5: Fit per-finding sigmoid calibration
    # ----------------------------------------------------------
    print("\n--- Fitting per-finding sigmoid calibration ---")
    global_sigmoid, per_finding_sigmoid = fit_all_sigmoid(cal_rows)

    # ----------------------------------------------------------
    # Step 6: ECE validation
    # ----------------------------------------------------------
    print("\n--- ECE Validation ---")
    ece_results = compute_ece(cal_rows, global_sigmoid, per_finding_sigmoid)

    # ----------------------------------------------------------
    # Step 7: Load bias test data
    # ----------------------------------------------------------
    print("\n--- Loading Bias Test Data ---")
    bias_pairs, compound_bias, suppression, negation_fp = load_and_build_bias()

    # ----------------------------------------------------------
    # Step 8: Save dbscan_calibration.json
    # ----------------------------------------------------------
    # Convert centroid data to JSON-serializable format (lists not np arrays)
    centroid_meta = {}
    for finding, cdata in centroid_data.items():
        centroid_meta[finding] = {
            "n_clusters": cdata["n_clusters"],
            "n_noise": cdata["n_noise"],
            "n_samples": cdata["n_samples"],
            "method": cdata["method"],
        }

    output = {
        "metadata": {
            "n_calibration_images": len(processed_ids),
            "n_calibration_samples": len(cal_rows),
            "n_with_gt": sum(1 for r in cal_rows if r.get("gt_match") is not None),
            "data_source": "MIMIC-CXR train (AP views)",
            "model": MODEL_ID,
            "confidence_method": "dbscan_centroid_cosine_similarity",
            "seed": args.seed,
            "dbscan_eps": DBSCAN_EPS,
            "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
            "min_samples_per_finding": MIN_SAMPLES_PER_FINDING,
            "n_bias_pairs": len(bias_pairs),
            "n_compound_bias": len(compound_bias),
            "n_suppression": len(suppression),
            "n_negation": len(negation_fp),
        },
        "global_sigmoid": global_sigmoid,
        "per_finding_sigmoid": per_finding_sigmoid,
        "centroid_summary": centroid_meta,
        "ece_validation": ece_results,
        "bias_pairs": bias_pairs,
        "compound_bias": compound_bias,
        "suppression": suppression,
        "negation_fp": negation_fp,
    }

    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Final checkpoint
    checkpoint_path.write_text(json.dumps({
        "processed_ids": list(processed_ids),
        "n_findings": n_total_findings,
        "completed": True,
    }), encoding="utf-8")

    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"DBSCAN Calibration complete!")
    print(f"  Images processed:       {len(processed_ids)}")
    print(f"  Total findings:         {n_total_findings}")
    print(f"  DBSCAN centroids built: {len(centroid_data)} findings")
    for f, cd in sorted(centroid_data.items()):
        print(f"    {f:30s} {cd['n_clusters']} clusters ({cd['method']})")
    print(f"  Per-finding sigmoid:    {len(per_finding_sigmoid)} findings calibrated")
    print(f"  Global sigmoid:         T={global_sigmoid['temperature']}, b={global_sigmoid['bias']}")
    ece_pf = ece_results.get('per_finding_sigmoid', {}).get('ece')
    ece_raw = ece_results.get('raw_cosine', {}).get('ece')
    print(f"  ECE (raw cosine):       {ece_raw}")
    print(f"  ECE (per-find sigmoid): {ece_pf}")
    print(f"  Bias pairs:             {len(bias_pairs)}")
    print(f"  Compound bias:          {len(compound_bias)}")
    print(f"  Suppression:            {len(suppression)}")
    print(f"  Total time:             {total_time/60:.1f} min")
    print(f"  Output:                 {output_path}")
    print(f"  Centroids:              {centroids_path}")
    print(f"\nNext: python dbscanconfidence.py infer --limit 100")
    print(f"{'=' * 60}")


# ================================================================
# Phase B: Inference
# ================================================================
def run_infer(args):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    calibration_path = Path(args.calibration)
    centroids_path = args.centroids or (OUT_DIR / "dbscan_centroids.pkl")

    assert TEST_IMG_DIR.exists(), f"Missing {TEST_IMG_DIR}"
    assert TEST_JSONL.exists(), f"Missing {TEST_JSONL}"
    assert centroids_path.exists(), (
        f"Missing {centroids_path}\n"
        f"Run: python dbscanconfidence.py calibrate --n-images 1000")

    # ----------------------------------------------------------
    # Load model
    # ----------------------------------------------------------
    model = load_model()

    # ----------------------------------------------------------
    # Load calibration
    # ----------------------------------------------------------
    print("--- Loading DBSCAN Calibration ---")
    calibrator = FindingCalibrator(calibration_path)

    # Load centroids
    print("  Loading DBSCAN centroids...")
    with open(centroids_path, "rb") as f:
        centroid_data = pickle.load(f)
    n_total_centroids = sum(cd["n_clusters"] for cd in centroid_data.values())
    print(f"  Loaded centroids for {len(centroid_data)} findings "
          f"({n_total_centroids} total clusters)")

    # ----------------------------------------------------------
    # Load test dataset
    # ----------------------------------------------------------
    data = read_jsonl(TEST_JSONL)
    data = data[:args.limit]
    print(f"\nProcessing {len(data)} test images\n")

    # ----------------------------------------------------------
    # Process images: report → findings → embedding → cosine sim → confidence
    # ----------------------------------------------------------
    all_finding_rows = []
    image_results = []
    start_time = time.time()

    for idx, row in enumerate(tqdm(data, desc="Inference + DBSCAN Confidence")):
        img_name = row.get("image") or (
            row.get("images", [None])[0] if row.get("images") else None)
        if not img_name:
            continue

        img_path = (TEST_IMG_DIR / img_name).resolve()
        if not img_path.exists():
            tqdm.write(f"[{idx+1}] SKIP: {img_path} not found")
            continue

        img_id = img_path.stem
        pil = Image.open(img_path).convert("RGB")

        # Generate report
        with torch.no_grad():
            try:
                report = model.write_radiologic_report(
                    image=pil, temperature=0.2, top_p=0.9,
                )
            except Exception as e:
                tqdm.write(f"[{idx+1}] ERROR generating report: {e}")
                continue
        report = report.strip()
        if not report:
            continue

        # Extract findings
        findings = extract_findings(report)
        finding_labels = [f[0] for f in findings]

        if not findings or finding_labels == ["no finding"]:
            image_results.append({
                "image_id": img_id, "image": img_name, "report": report,
                "findings": finding_labels or ["no finding"],
                "finding_confidences": [],
            })
            continue

        # Extract vision embedding (reuses same preprocessing as report generation)
        try:
            embedding = extract_vision_embedding(model, pil)
        except Exception as e:
            tqdm.write(f"[{idx+1}] ERROR extracting embedding: {e}")
            continue

        tqdm.write(f"[{idx+1}] {img_name} — {len(finding_labels)} findings: "
                    f"{', '.join(finding_labels)}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Compute per-finding cosine similarity + confidence
        img_finding_confs = []
        for label, cs, ce in findings:
            cos_sim = compute_centroid_similarity(embedding, centroid_data, label)

            # Apply full confidence pipeline (sigmoid + bias + suppression + negation)
            conf = calibrator.compute_confidence(label, cos_sim, finding_labels)

            finding_row = {
                "finding": label,
                "cos_sim": round(cos_sim, 6),
                "confidence": conf["final_confidence"],
                "calibrated_confidence": conf["calibrated_confidence"],
                "bias_discount": conf["bias_discount"],
                "suppression_boost": conf["suppression_boost"],
                "negation_discount": conf["negation_discount"],
                "sigmoid_type": conf["sigmoid_type"],
                "sigmoid_T": conf["sigmoid_T"],
                "sigmoid_b": conf["sigmoid_b"],
                "image_id": img_id,
            }
            if conf.get("bias_adjustments"):
                finding_row["bias_adjustments"] = conf["bias_adjustments"]
            if conf.get("suppression_adjustments"):
                finding_row["suppression_adjustments"] = conf["suppression_adjustments"]

            all_finding_rows.append(finding_row)
            # Use a copy so cleanup of image_id doesn't mutate all_finding_rows
            img_finding_confs.append(dict(finding_row))

        image_results.append({
            "image_id": img_id, "image": img_name, "report": report,
            "findings": finding_labels,
            "finding_confidences": img_finding_confs,
        })

    # ----------------------------------------------------------
    # Build output JSON
    # ----------------------------------------------------------
    n_bias = sum(1 for r in all_finding_rows if r.get("bias_discount", 1.0) < 1.0)
    n_supp = sum(1 for r in all_finding_rows if r.get("suppression_boost") is not None)
    n_neg = sum(1 for r in all_finding_rows if r.get("negation_discount") is not None)

    # Clean up internal fields from per-image results
    for img_res in image_results:
        for fc in img_res.get("finding_confidences", []):
            fc.pop("image_id", None)

    output = {
        "model": MODEL_ID,
        "confidence_method": "dbscan_centroid_cosine_similarity",
        "n_images": len(image_results),
        "n_findings": len(all_finding_rows),
        "calibration": {
            "type": "dbscan_centroid_sigmoid_bias_aware",
            "source": "MIMIC-CXR train (no leakage with MIMICtest)",
            "global_sigmoid": calibrator.global_sigmoid,
            "n_per_finding_sigmoid": len(calibrator.per_finding_sigmoid),
            "per_finding_sigmoid_available": list(calibrator.per_finding_sigmoid.keys()),
            "n_centroids_per_finding": {
                f: cd["n_clusters"] for f, cd in centroid_data.items()
            },
            "n_bias_pairs": len(calibrator.bias_pairs),
            "n_compound_bias": len(calibrator.compound_bias),
            "n_suppression": len(calibrator.suppression),
        },
        "results": image_results,
    }

    out_path = OUT_DIR / "dbscan_confidence_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done! {len(image_results)} images, {len(all_finding_rows)} findings")
    print(f"  Bias-adjusted:     {n_bias}/{len(all_finding_rows)}")
    print(f"  Suppression-boost: {n_supp}/{len(all_finding_rows)}")
    print(f"  Negation-adjusted: {n_neg}/{len(all_finding_rows)}")
    print(f"Total time: {total_time/60:.1f} min")
    print(f"Output: {out_path}")
    print(f"{'='*60}")


# ================================================================
# CLI
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="DBSCAN-Centroid Confidence for CXR-LLaVA v2")
    subparsers = parser.add_subparsers(dest="command")

    # Calibrate subcommand
    cal_parser = subparsers.add_parser("calibrate",
        help="Build DBSCAN centroids + fit sigmoid on MIMIC train")
    cal_parser.add_argument("--n_images", "--n-images", type=int, default=1000,
                            help="Number of AP images to process")
    cal_parser.add_argument("--gpu", type=str, default="2")
    cal_parser.add_argument("--resume", action="store_true",
                            help="Resume from checkpoint")
    cal_parser.add_argument("--seed", type=int, default=SEED)

    # Infer subcommand
    inf_parser = subparsers.add_parser("infer",
        help="Run inference + DBSCAN confidence on MIMICtest")
    inf_parser.add_argument("--limit", type=int, default=100,
                            help="Number of test images to process")
    inf_parser.add_argument("--gpu", type=str, default="2")
    inf_parser.add_argument("--calibration", type=str,
                            default=str(OUT_DIR / "dbscan_calibration.json"),
                            help="Path to dbscan_calibration.json")
    inf_parser.add_argument("--centroids", type=Path,
                            help="Path to dbscan_centroids.pkl (defaults to the local output directory)")

    args = parser.parse_args()

    if args.command == "calibrate":
        run_calibrate(args)
    elif args.command == "infer":
        run_infer(args)
    else:
        parser.print_help()
        print("\nUsage:")
        print("  python dbscanconfidence.py calibrate --n-images 1000 --gpu 2")
        print("  python dbscanconfidence.py infer --limit 100 --gpu 2")


if __name__ == "__main__":
    main()
