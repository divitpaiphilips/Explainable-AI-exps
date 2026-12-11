#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 1: Calibrate — Fit Per-Finding Platt T,b on MIMIC Train (AP views)
==========================================================================
This script does everything needed to produce finding_calibration.json:

  1. Loads N random AP-view images from MIMIC-CXR TRAIN set
  2. For each image: generates report, extracts findings, runs diagnostic probe
  3. Compares model findings vs GT report to get (nll_diff, gt_match) pairs
  4. Fits PER-FINDING Platt scaling (separate T,b for each pathology)
  5. Fits a GLOBAL Platt as fallback for rare findings
  6. Validates calibration with ECE (Expected Calibration Error)
  7. Loads bias test results and packages them into the calibration file
  8. Saves finding_calibration.json

Data flow (NO leakage):
  - Calibration data: local/mimicdataset (TRAIN set, AP views)
  - Bias data: biastest1 + biastestextended (run on separate images)
  - Inference later runs on: local/MIMICtest (completely separate)

Usage:
  python calibrate.py --n-images 1000 --gpu 2
  python calibrate.py --n-images 1000 --resume     # resume from checkpoint
  python calibrate.py --n-images 2000 --gpu 2      # more data = better calibration
"""

import os
import sys

# Parse --gpu before importing torch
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
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


# ================================================================
# Config / Paths
# ================================================================
MIMIC_DIR     = Path("local/mimicdataset")
MIMIC_IMAGES  = MIMIC_DIR / "official_data_iccv_final"
MIMIC_TRAIN   = MIMIC_DIR / "mimic_cxr_aug_train.csv"
OUT_DIR       = Path("local/xainewtest/inference+confidence")

BIAS_SIMPLE   = Path("local/xainewtest/biastest1/bias_results_20260330_183955.json")
BIAS_EXTENDED = Path("local/xainewtest/biastestextended/outputs/extended_bias_results_20260414_090550.json")

MODEL_ID      = "ECOFRI/CXR-LLAVA-v2"
TORCH_DTYPE   = torch.bfloat16 if torch.cuda.is_available() else torch.float32
IMAGE_TOKEN_INDEX = -200

SEED = 42
MIN_SAMPLES_PER_FINDING = 15   # min for per-finding Platt fit
CALIBRATION_N_BINS = 10        # ECE bins


# ================================================================
# CheXpert 14 Labels & Variations
# ================================================================
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]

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
# Findings extraction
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
# Prompt helpers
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
# Diagnostic Probe (Contrastive NLL)
# ================================================================
def compute_diagnostic_probe(model, pil_image, labels):
    """Contrastive NLL probe: P("shows X") vs P("shows no X")."""
    device = model.device
    tokenizer = model.tokenizer

    image_gray = pil_image.convert('L')
    image_np = np.array(image_gray)
    if len(image_np.shape) == 2:
        image_np = np.expand_dims(image_np, axis=-1)
    images = model.vision_tower.image_processor(
        image_np, return_tensors='pt'
    )['pixel_values'].to(device)

    def _completion_nll(prompt_text, completion_text):
        full_text = prompt_text + completion_text
        prompt_ids = model.tokenizer_image_token(
            prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        full_ids = model.tokenizer_image_token(
            full_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        L_comp = len(full_ids) - len(prompt_ids)
        if L_comp <= 0:
            return 999.0
        input_ids = full_ids.unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, images=images)
            logits = outputs.logits[0].float()
        S = logits.shape[0]
        comp_logits = logits[S - L_comp - 1: S - 1]
        comp_ids = full_ids[-L_comp:].to(device)
        log_probs = F.log_softmax(comp_logits, dim=-1)
        token_lps = log_probs.gather(1, comp_ids.unsqueeze(1)).squeeze(1)
        return -token_lps.mean().item()

    results = {}
    for label in labels:
        try:
            base_prompt = (
                f"{tokenizer.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n"
                f"<image>\nWrite a radiologic report on the given chest "
                f"radiograph, including information about {label}.\n [/INST]"
            )
            pos_nll = _completion_nll(base_prompt, f" The chest X-ray shows {label}.")
            neg_nll = _completion_nll(base_prompt, f" The chest X-ray shows no {label}.")
            nll_diff = neg_nll - pos_nll
            diag_conf = 1.0 / (1.0 + np.exp(-nll_diff))
            results[label] = {
                "positive_nll": round(pos_nll, 6),
                "negative_nll": round(neg_nll, 6),
                "nll_diff": round(nll_diff, 6),
                "diagnostic_confidence": round(float(diag_conf), 6),
            }
        except Exception as e:
            results[label] = {
                "positive_nll": 0.0, "negative_nll": 0.0,
                "nll_diff": 0.0, "diagnostic_confidence": 0.5,
            }
    return results


# ================================================================
# MIMIC Train Data Loading (AP views only)
# ================================================================
def load_mimic_ap_images(n_images, seed=SEED):
    """
    Load n random AP images from MIMIC-CXR TRAIN set.
    Returns list of {image_path, image_name, gt_report, subject_id} dicts.
    """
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

        # Parse the GT report text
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

    # Random sample
    rng = random.Random(seed)
    if len(ap_rows) > n_images:
        ap_rows = rng.sample(ap_rows, n_images)
    print(f"Selected {len(ap_rows)} images for calibration\n")

    return ap_rows


# ================================================================
# Platt Scaling Fit (Grid Search)
# ================================================================
def fit_platt(nll_diffs, labels, min_samples=MIN_SAMPLES_PER_FINDING):
    """
    Fit Platt scaling: sigmoid((x - b) / T) to minimize log-loss.
    Grid search + refinement.
    """
    nll_diffs = np.array(nll_diffs, dtype=np.float64)
    labels = np.array(labels, dtype=np.float64)

    if len(nll_diffs) < min_samples:
        return None

    # Need both positive and negative examples
    if labels.sum() < 3 or (1 - labels).sum() < 3:
        return None

    def _log_loss(T, b):
        z = (nll_diffs - b) / max(T, 1e-6)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    best_loss = float('inf')
    best_T, best_b = 1.0, 0.0

    # Coarse grid
    for T in np.arange(0.1, 5.1, 0.2):
        for b in np.arange(-3.0, 3.1, 0.2):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    # Fine grid around best
    for T in np.arange(max(0.01, best_T - 0.3), best_T + 0.3, 0.02):
        for b in np.arange(best_b - 0.3, best_b + 0.3, 0.02):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    return {
        "temperature": round(float(best_T), 4),
        "bias": round(float(best_b), 4),
        "log_loss": round(float(best_loss), 6),
        "n_samples": len(nll_diffs),
    }


def fit_all_platt(all_rows):
    """Fit global + per-finding Platt scaling."""
    by_finding = defaultdict(lambda: {"nll_diffs": [], "labels": []})
    global_nll = []
    global_labels = []

    for row in all_rows:
        nll_diff = row.get("nll_diff")
        gt_match = row.get("gt_match")
        finding = row.get("finding", "").lower()

        if nll_diff is None or gt_match is None:
            continue

        label = 1.0 if gt_match else 0.0
        global_nll.append(nll_diff)
        global_labels.append(label)
        by_finding[finding]["nll_diffs"].append(nll_diff)
        by_finding[finding]["labels"].append(label)

    print(f"\n  Total calibration samples: {len(global_nll)}")
    print(f"  Positive (gt_match=True): {int(sum(global_labels))}")
    print(f"  Negative (gt_match=False): {int(len(global_labels) - sum(global_labels))}")

    # Global Platt
    global_platt = fit_platt(global_nll, global_labels, min_samples=20)
    if global_platt:
        print(f"\n  Global Platt: T={global_platt['temperature']}, "
              f"b={global_platt['bias']}, loss={global_platt['log_loss']}")
    else:
        print("\n  WARNING: Could not fit global Platt (insufficient data)")
        global_platt = {"temperature": 1.0, "bias": 0.0, "log_loss": 999.0, "n_samples": 0}

    # Per-finding Platt
    per_finding = {}
    print(f"\n  Per-finding Platt scaling:")
    for finding in sorted(by_finding.keys()):
        data = by_finding[finding]
        n = len(data["nll_diffs"])
        n_pos = int(sum(data["labels"]))
        n_neg = n - n_pos

        result = fit_platt(data["nll_diffs"], data["labels"])
        if result:
            per_finding[finding] = result
            print(f"    {finding:30s} n={n:4d} (+{n_pos}/-{n_neg}) "
                  f"T={result['temperature']:.3f} b={result['bias']:.3f} "
                  f"loss={result['log_loss']:.4f}")
        else:
            print(f"    {finding:30s} n={n:4d} (+{n_pos}/-{n_neg}) "
                  f"→ fallback to global (insufficient data)")

    return global_platt, per_finding


# ================================================================
# ECE Validation
# ================================================================
def compute_ece(all_rows, global_platt, per_finding_platt, n_bins=CALIBRATION_N_BINS):
    """
    Compute Expected Calibration Error for:
    - Raw diagnostic confidence (uncalibrated)
    - Global Platt-scaled confidence
    - Per-finding Platt-scaled confidence
    """
    def _platt_sigmoid(nll_diff, T, b):
        z = (nll_diff - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    # Collect data
    raw_pairs = []       # (raw_diag_conf, gt)
    global_pairs = []    # (global_platt_conf, gt)
    perfind_pairs = []   # (per_finding_platt_conf, gt)

    for row in all_rows:
        nll_diff = row.get("nll_diff")
        gt_match = row.get("gt_match")
        if nll_diff is None or gt_match is None:
            continue

        gt = 1.0 if gt_match else 0.0
        finding = row.get("finding", "").lower()

        # Raw
        raw_conf = row.get("diagnostic_confidence")
        if raw_conf is not None:
            raw_pairs.append((raw_conf, gt))

        # Global Platt
        g_conf = _platt_sigmoid(nll_diff, global_platt["temperature"], global_platt["bias"])
        global_pairs.append((g_conf, gt))

        # Per-finding Platt
        params = per_finding_platt.get(finding, global_platt)
        pf_conf = _platt_sigmoid(nll_diff, params["temperature"], params["bias"])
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
            if i == n_bins - 1:
                mask = (confs >= lo) & (confs <= hi)
            else:
                mask = (confs >= lo) & (confs < hi)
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
    print(f"    Raw diagnostic (uncalibrated): ECE={raw_ece}  (n={len(raw_pairs)})")
    print(f"    Global Platt:                  ECE={global_ece}  (n={len(global_pairs)})")
    print(f"    Per-finding Platt:             ECE={perfind_ece}  (n={len(perfind_pairs)})")

    return {
        "raw_diagnostic": {"ece": raw_ece, "bins": raw_bins, "n_samples": len(raw_pairs)},
        "global_platt": {"ece": global_ece, "bins": global_bins, "n_samples": len(global_pairs)},
        "per_finding_platt": {"ece": perfind_ece, "bins": perfind_bins, "n_samples": len(perfind_pairs)},
    }


# ================================================================
# Bias data loading + lookup building
# ================================================================
def load_and_build_bias():
    """Load all bias test results and build lookup structures."""

    # --- Simple pairs (1-to-1) ---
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

    # --- Extended bias ---
    compound_bias = {}
    suppression = {}
    negation_fp = {}

    if BIAS_EXTENDED.exists():
        data = json.loads(BIAS_EXTENDED.read_text(encoding="utf-8"))
        phases = data.get("phases", {})
        total = sum(len(v) for v in phases.values())
        print(f"  Loaded {total} extended bias entries across {len(phases)} phases")

        # 2-to-1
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

        # 3-to-1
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

        # Chain/cascade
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

        # Suppression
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

        # Negation FP rates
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
# Per-finding priors
# ================================================================
def compute_priors(all_rows):
    by_finding = defaultdict(lambda: {
        "n": 0, "gt_matches": 0, "gt_available": 0,
        "nll_diffs": [], "diag_confs": [],
    })
    for row in all_rows:
        finding = row.get("finding", "").lower()
        by_finding[finding]["n"] += 1
        if row.get("gt_match") is not None:
            by_finding[finding]["gt_available"] += 1
            if row["gt_match"]:
                by_finding[finding]["gt_matches"] += 1
        if row.get("nll_diff") is not None:
            by_finding[finding]["nll_diffs"].append(row["nll_diff"])
        if row.get("diagnostic_confidence") is not None:
            by_finding[finding]["diag_confs"].append(row["diagnostic_confidence"])

    priors = {}
    for finding, data in sorted(by_finding.items()):
        gt_rate = (data["gt_matches"] / data["gt_available"]
                   if data["gt_available"] > 0 else None)
        priors[finding] = {
            "n": data["n"],
            "gt_match_rate": round(gt_rate, 4) if gt_rate is not None else None,
            "gt_available": data["gt_available"],
            "mean_nll_diff": round(float(np.mean(data["nll_diffs"])), 4) if data["nll_diffs"] else None,
            "std_nll_diff": round(float(np.std(data["nll_diffs"])), 4) if data["nll_diffs"] else None,
            "mean_diag_conf": round(float(np.mean(data["diag_confs"])), 4) if data["diag_confs"] else None,
        }
    return priors


# ================================================================
# Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Calibrate: Fit per-finding Platt T,b on MIMIC train AP images")
    parser.add_argument("--n_images", "--n-images", type=int, default=1000,
                        help="Number of AP images to process (default: 1000)")
    parser.add_argument("--gpu", type=str, default="2")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    findings_jsonl = OUT_DIR / "calibration_findings.jsonl"
    checkpoint_path = OUT_DIR / "calibration_checkpoint.json"
    output_path = OUT_DIR / "finding_calibration.json"

    print("=" * 60)
    print("Calibrate: Fit Per-Finding Platt T,b")
    print(f"  Data source: {MIMIC_TRAIN} (AP views)")
    print(f"  N images:    {args.n_images}")
    print(f"  Output:      {output_path}")
    print("=" * 60)

    # ----------------------------------------------------------
    # Phase 1: Run model on MIMIC train images to gather
    #          (finding, nll_diff, gt_match) calibration samples
    # ----------------------------------------------------------
    ap_images = load_mimic_ap_images(args.n_images, seed=args.seed)

    # Handle resume
    processed_ids = set()
    if args.resume and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        processed_ids = set(ckpt.get("processed_ids", []))
        print(f"Resuming: {len(processed_ids)} images already processed\n")

    # Patch for newer transformers compatibility
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig = _mu.get_total_byte_count
        def _patched(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched

    # Load model
    from transformers import AutoModel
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

    # Process images
    n_total_findings = 0
    start_time = time.time()
    mode = "a" if args.resume else "w"

    with open(findings_jsonl, mode, encoding="utf-8") as fout:
        for idx, img_data in enumerate(tqdm(ap_images, desc="Phase 1: Gathering calibration data")):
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

            # Diagnostic probe for each finding
            diag_data = compute_diagnostic_probe(model, pil, finding_labels)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Write (finding, nll_diff, gt_match) rows
            for label, _, _ in findings:
                diag = diag_data.get(label, {})
                gt_match = label.lower() in gt_set if gt_set else None
                row = {
                    "image_id": img_id,
                    "image": img_data["image_name"],
                    "finding": label,
                    "gt_match": gt_match,
                    "nll_diff": diag.get("nll_diff"),
                    "diagnostic_confidence": diag.get("diagnostic_confidence"),
                    "positive_nll": diag.get("positive_nll"),
                    "negative_nll": diag.get("negative_nll"),
                }
                fout.write(json.dumps(row) + "\n")
                n_total_findings += 1

            processed_ids.add(img_id)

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
    print(f"\nPhase 1 complete: {len(processed_ids)} images, "
          f"{n_total_findings} findings in {phase1_time/60:.1f} min")

    # ----------------------------------------------------------
    # Phase 2: Load all calibration samples from JSONL
    # ----------------------------------------------------------
    print("\n--- Phase 2: Loading calibration samples ---")
    all_rows = []
    with open(findings_jsonl, "r") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                all_rows.append(json.loads(ln))
    print(f"  Loaded {len(all_rows)} finding rows from {findings_jsonl}")

    # ----------------------------------------------------------
    # Phase 3: Fit Platt scaling
    # ----------------------------------------------------------
    print("\n--- Phase 3: Fitting Platt Scaling ---")
    global_platt, per_finding_platt = fit_all_platt(all_rows)

    # ----------------------------------------------------------
    # Phase 4: ECE validation
    # ----------------------------------------------------------
    print("\n--- Phase 4: ECE Validation ---")
    ece_results = compute_ece(all_rows, global_platt, per_finding_platt)

    # ----------------------------------------------------------
    # Phase 5: Load bias test data
    # ----------------------------------------------------------
    print("\n--- Phase 5: Loading Bias Test Data ---")
    bias_pairs, compound_bias, suppression, negation_fp = load_and_build_bias()

    # ----------------------------------------------------------
    # Phase 6: Compute priors
    # ----------------------------------------------------------
    print("\n--- Phase 6: Computing Per-Finding Priors ---")
    priors = compute_priors(all_rows)

    # ----------------------------------------------------------
    # Phase 7: Save finding_calibration.json
    # ----------------------------------------------------------
    output = {
        "metadata": {
            "n_calibration_images": len(processed_ids),
            "n_calibration_samples": len(all_rows),
            "n_with_gt": sum(1 for r in all_rows if r.get("gt_match") is not None),
            "data_source": "MIMIC-CXR train (AP views)",
            "model": MODEL_ID,
            "seed": args.seed,
            "min_samples_per_finding": MIN_SAMPLES_PER_FINDING,
            "n_bias_pairs": len(bias_pairs),
            "n_compound_bias": len(compound_bias),
            "n_suppression": len(suppression),
            "n_negation": len(negation_fp),
        },
        "global_platt": global_platt,
        "per_finding_platt": per_finding_platt,
        "ece_validation": ece_results,
        "bias_pairs": bias_pairs,
        "compound_bias": compound_bias,
        "suppression": suppression,
        "negation_fp": negation_fp,
        "per_finding_priors": priors,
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
    print(f"Calibration complete!")
    print(f"  Images processed:     {len(processed_ids)}")
    print(f"  Total findings:       {n_total_findings}")
    print(f"  Per-finding Platt:    {len(per_finding_platt)} findings calibrated")
    print(f"  Global Platt:         T={global_platt['temperature']}, b={global_platt['bias']}")
    print(f"  ECE (raw):            {ece_results['raw_diagnostic']['ece']}")
    print(f"  ECE (global Platt):   {ece_results['global_platt']['ece']}")
    print(f"  ECE (per-find Platt): {ece_results['per_finding_platt']['ece']}")
    print(f"  Bias pairs:           {len(bias_pairs)}")
    print(f"  Compound bias:        {len(compound_bias)}")
    print(f"  Suppression:          {len(suppression)}")
    print(f"  Total time:           {total_time/60:.1f} min")
    print(f"  Output:               {output_path}")
    print(f"\nNext: python inference+confidence.py --limit 100")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
