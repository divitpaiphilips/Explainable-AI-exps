#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MedGemma: NLL Probe Confidence — Calibrate + Infer (Single Script)
====================================================================
Combined script that does both calibration and inference for MedGemma
1.5 4B-IT, replicating the exact pipeline from plattscaledconfidence/
(calibrate.py + inference+confidence.py) but using:
  - MedGemma model instead of CXR-LLaVA-v2
  - MedGemma-specific bias test results from medgemmabiastest/

Pipeline per finding:
  1. Diagnostic probe: contrastive NLL — P("shows X") vs P("shows no X")
  2. Per-finding Platt calibration: finding-specific T,b (or global fallback)
  3. Co-occurrence bias penalty: discounts if co-findings trigger known FP bias
  4. Suppression boost: slight boost if model overcame a known suppressor
  5. Negation prior: discount for findings the model tends to hallucinate

Data flow (NO leakage):
  - Calibration: MIMIC-CXR train AP views (mimicdataset/)
  - Bias data: medgemmabiastest outputs (separate images)
  - Inference: MIMICtest/ (completely separate from calibration)

Usage:
  python medgemmaplatconf.py calibrate --n-images 1000 --gpu 2
  python medgemmaplatconf.py calibrate --n-images 1000 --resume
  python medgemmaplatconf.py infer --limit 100 --gpu 2
"""

import os
import sys

# Parse --gpu before importing torch so CUDA_VISIBLE_DEVICES takes effect
_gpu = "1"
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

TEST_ROOT     = Path("local/MIMICtest")
TEST_IMG_DIR  = TEST_ROOT / "images"
TEST_JSONL    = TEST_ROOT / "test.jsonl"

OUT_DIR       = Path("local/xainewtest/medgemmabiastest")

BIAS_SIMPLE   = Path("local/xainewtest/medgemmabiastest/outputs/test1/bias_results_20260424_234738.json")
BIAS_EXTENDED = Path("local/xainewtest/medgemmabiastest/outputs/test2/extended_bias_results_20260424_234738.json")

MODEL_ID      = "google/medgemma-1.5-4b-it"
TORCH_DTYPE   = torch.bfloat16 if torch.cuda.is_available() else torch.float32

SEED = 42
MIN_SAMPLES_PER_FINDING = 15   # min for per-finding Platt fit
CALIBRATION_N_BINS = 10        # ECE bins

# MedGemma report-generation prompt (same as medgemmabiastest.py)
MEDGEMMA_PROMPT = (
    "Write a concise, structured chest X-ray radiology report with sections: "
    "Findings and Impression. Use standard radiology language."
)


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
# MedGemma Model Loading (same as medgemmabiastest.py)
# ================================================================
def load_model():
    """Load MedGemma 1.5 4B-IT model and processor."""
    from transformers import AutoProcessor, AutoModelForImageTextToText

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32

    print(f"Loading MedGemma: {MODEL_ID}")
    print(f"Device: {DEVICE}")

    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map="cuda:0" if DEVICE.type == "cuda" else "cpu",
        local_files_only=True,
        attn_implementation="eager",
    )
    model.eval()

    print(f"Model dtype: {dtype}")
    print("Model loaded\n")
    return model, processor


# ================================================================
# MedGemma Report Generation (same as medgemmabiastest.py)
# ================================================================
def generate_report(model, processor, pil_image,
                    temperature=0.2, top_p=0.9, max_new_tokens=384):
    device = next(model.parameters()).device

    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": pil_image},
            {"type": "text", "text": MEDGEMMA_PROMPT},
        ]},
    ]

    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(device, dtype=TORCH_DTYPE)

    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs, do_sample=True, temperature=temperature,
            top_p=top_p, max_new_tokens=max_new_tokens,
        )

    output = processor.decode(
        output_ids[0][input_len:], skip_special_tokens=True
    ).strip()

    return output


# ================================================================
# Diagnostic Probe (Contrastive NLL) — MedGemma version
# ================================================================
def compute_diagnostic_probe(model, processor, pil_image, labels):
    """
    Contrastive NLL probe for MedGemma:
    P("shows X") vs P("shows no X") for each finding.

    Uses MedGemma's processor to build prompt + completion, then
    teacher-forces through the model to get log-probs.
    """
    device = next(model.parameters()).device
    tokenizer = processor.tokenizer

    # Build prompt inputs with image (same template as generation)
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": pil_image},
            {"type": "text", "text": MEDGEMMA_PROMPT},
        ]},
    ]

    base_inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(device, dtype=TORCH_DTYPE)

    prompt_ids = base_inputs["input_ids"][0].long()  # [L_prompt] — ensure int64 for torch.cat
    pixel_values = base_inputs.get("pixel_values")
    L_prompt = len(prompt_ids)

    def _completion_nll(completion_text: str) -> float:
        """Compute mean NLL of completion tokens given prompt + image."""
        comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)
        comp_tensor = torch.tensor(comp_ids, dtype=torch.long, device=device)
        L_comp = len(comp_tensor)
        if L_comp == 0:
            return 999.0

        full_ids = torch.cat([prompt_ids, comp_tensor]).unsqueeze(0)
        attention_mask = torch.ones_like(full_ids)

        forward_kwargs = {
            "input_ids": full_ids,
            "attention_mask": attention_mask,
        }
        if pixel_values is not None:
            forward_kwargs["pixel_values"] = pixel_values

        with torch.no_grad():
            outputs = model(**forward_kwargs)
            logits = outputs.logits[0].float()

        # Get log-probs for the completion tokens
        comp_logits = logits[-(L_comp + 1):-1]
        log_probs = F.log_softmax(comp_logits, dim=-1)
        token_lps = log_probs.gather(1, comp_tensor.unsqueeze(1)).squeeze(1)
        return -token_lps.mean().item()

    results = {}
    for label in labels:
        try:
            pos_nll = _completion_nll(f" The chest X-ray shows {label}.")
            neg_nll = _completion_nll(f" The chest X-ray shows no {label}.")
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
    print(f"Loading MIMIC train CSV: {MIMIC_TRAIN}")
    df = pd.read_csv(MIMIC_TRAIN)

    print("Parsing AP image paths...")
    ap_rows = []
    for _, row in df.iterrows():
        ap_str = row["AP"]
        if pd.isna(ap_str) or not ap_str or ap_str == "[]":
            continue
        try:
            paths = ast.literal_eval(ap_str)
        except (ValueError, SyntaxError, TypeError):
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
# Platt Scaling Fit (Grid Search)
# ================================================================
def fit_platt(nll_diffs, labels, min_samples=MIN_SAMPLES_PER_FINDING):
    nll_diffs = np.array(nll_diffs, dtype=np.float64)
    labels = np.array(labels, dtype=np.float64)

    if len(nll_diffs) < min_samples:
        return None
    if labels.sum() < 3 or (1 - labels).sum() < 3:
        return None

    def _log_loss(T, b):
        z = (nll_diffs - b) / max(T, 1e-6)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    best_loss = float('inf')
    best_T, best_b = 1.0, 0.0

    for T in np.arange(0.1, 5.1, 0.2):
        for b in np.arange(-3.0, 3.1, 0.2):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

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

    global_platt = fit_platt(global_nll, global_labels, min_samples=20)
    if global_platt:
        print(f"\n  Global Platt: T={global_platt['temperature']}, "
              f"b={global_platt['bias']}, loss={global_platt['log_loss']}")
    else:
        print("\n  WARNING: Could not fit global Platt (insufficient data)")
        global_platt = {"temperature": 1.0, "bias": 0.0, "log_loss": 999.0,
                        "n_samples": 0}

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
                  f"-> fallback to global (insufficient data)")

    return global_platt, per_finding


# ================================================================
# ECE Validation
# ================================================================
def compute_ece(all_rows, global_platt, per_finding_platt,
                n_bins=CALIBRATION_N_BINS):
    def _platt_sigmoid(nll_diff, T, b):
        z = (nll_diff - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    raw_pairs = []
    global_pairs = []
    perfind_pairs = []

    for row in all_rows:
        nll_diff = row.get("nll_diff")
        gt_match = row.get("gt_match")
        if nll_diff is None or gt_match is None:
            continue

        gt = 1.0 if gt_match else 0.0
        finding = row.get("finding", "").lower()

        raw_conf = row.get("diagnostic_confidence")
        if raw_conf is not None:
            raw_pairs.append((raw_conf, gt))

        g_conf = _platt_sigmoid(nll_diff, global_platt["temperature"],
                                global_platt["bias"])
        global_pairs.append((g_conf, gt))

        params = per_finding_platt.get(finding, global_platt)
        pf_conf = _platt_sigmoid(nll_diff, params["temperature"],
                                 params["bias"])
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
                             "avg_confidence": None, "avg_accuracy": None,
                             "count": 0})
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
    print(f"    Raw diagnostic (uncalibrated): ECE={raw_ece}  "
          f"(n={len(raw_pairs)})")
    print(f"    Global Platt:                  ECE={global_ece}  "
          f"(n={len(global_pairs)})")
    print(f"    Per-finding Platt:             ECE={perfind_ece}  "
          f"(n={len(perfind_pairs)})")

    return {
        "raw_diagnostic": {
            "ece": raw_ece, "bins": raw_bins,
            "n_samples": len(raw_pairs),
        },
        "global_platt": {
            "ece": global_ece, "bins": global_bins,
            "n_samples": len(global_pairs),
        },
        "per_finding_platt": {
            "ece": perfind_ece, "bins": perfind_bins,
            "n_samples": len(perfind_pairs),
        },
    }


# ================================================================
# Bias data loading
# ================================================================
def load_and_build_bias():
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
        print(f"  Loaded {total} extended bias entries across "
              f"{len(phases)} phases")

        for item in phases.get("2-to-1", []):
            if item.get("p_value", 1.0) >= 0.05:
                continue
            trigger = item["trigger"].lower()
            target = item["false_pred"].lower()
            key = f"{trigger}\u2192{target}"
            max_bl = max(item.get("baseline_A_rate", 0),
                         item.get("baseline_B_rate", 0))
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
            key = (f"{item['suppressor'].lower()}\u2192"
                   f"{item['suppressed'].lower()}")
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
                "fp_vs_prevalence_ratio": item.get(
                    "fp_vs_prevalence_ratio", 0),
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
            by_finding[finding]["diag_confs"].append(
                row["diagnostic_confidence"])

    priors = {}
    for finding, data in sorted(by_finding.items()):
        gt_rate = (data["gt_matches"] / data["gt_available"]
                   if data["gt_available"] > 0 else None)
        priors[finding] = {
            "n": data["n"],
            "gt_match_rate": (round(gt_rate, 4)
                              if gt_rate is not None else None),
            "gt_available": data["gt_available"],
            "mean_nll_diff": (round(float(np.mean(data["nll_diffs"])), 4)
                              if data["nll_diffs"] else None),
            "std_nll_diff": (round(float(np.std(data["nll_diffs"])), 4)
                             if data["nll_diffs"] else None),
            "mean_diag_conf": (round(float(np.mean(data["diag_confs"])), 4)
                               if data["diag_confs"] else None),
        }
    return priors


# ================================================================
# FindingCalibrator (applies calibration + bias adjustments)
# ================================================================
class FindingCalibrator:
    def __init__(self, calibration_path: Path):
        assert calibration_path.exists(), (
            f"Missing calibration file: {calibration_path}\n"
            f"Run: python medgemmaplatconf.py calibrate --n-images 1000")
        self.cal = json.loads(calibration_path.read_text(encoding="utf-8"))
        self.global_platt = self.cal["global_platt"]
        self.per_finding_platt = self.cal.get("per_finding_platt", {})
        self.bias_pairs = self.cal.get("bias_pairs", {})
        self.compound_bias = self.cal.get("compound_bias", {})
        self.suppression = self.cal.get("suppression", {})
        self.negation_fp = self.cal.get("negation_fp", {})

        meta = self.cal.get("metadata", {})
        n_cal = meta.get("n_calibration_samples", "?")
        n_pf = len(self.per_finding_platt)
        print(f"    [calibrator] Calibrated on {n_cal} samples from "
              f"{meta.get('data_source', 'unknown')}")
        print(f"    [calibrator] {n_pf} per-finding Platt, "
              f"{len(self.bias_pairs)} bias pairs, "
              f"{len(self.compound_bias)} compound, "
              f"{len(self.suppression)} suppression")
        print(f"    [calibrator] Global fallback: "
              f"T={self.global_platt['temperature']}, "
              f"b={self.global_platt['bias']}")

        ece = self.cal.get("ece_validation", {})
        if ece:
            raw_ece = ece.get("raw_diagnostic", {}).get("ece")
            pf_ece = ece.get("per_finding_platt", {}).get("ece")
            print(f"    [calibrator] ECE: raw={raw_ece}, "
                  f"per-finding={pf_ece}")

    def _platt_sigmoid(self, nll_diff: float, T: float, b: float) -> float:
        z = (nll_diff - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def calibrated_confidence(self, finding: str,
                              nll_diff: float) -> float:
        f_low = finding.lower()
        params = self.per_finding_platt.get(f_low, self.global_platt)
        return self._platt_sigmoid(nll_diff,
                                   params["temperature"], params["bias"])

    def bias_penalty(self, finding: str,
                     co_findings: List[str]) -> Tuple[float, List[Dict]]:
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

    def suppression_boost(self, finding: str,
                          co_findings: List[str]) -> Tuple[float, List[Dict]]:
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
        self, finding: str, nll_diff: float, co_findings: List[str]
    ) -> Dict[str, Any]:
        cal_conf = self.calibrated_confidence(finding, nll_diff)
        bias_discount, bias_details = self.bias_penalty(
            finding, co_findings)
        supp_boost, supp_details = self.suppression_boost(
            finding, co_findings)
        neg_discount, neg_fp_rate = self.negation_prior(finding)

        final_conf = cal_conf * bias_discount * supp_boost * neg_discount
        final_conf = float(np.clip(final_conf, 0.01, 0.99))

        f_low = finding.lower()
        used_platt = ("per_finding" if f_low in self.per_finding_platt
                      else "global")
        platt_params = self.per_finding_platt.get(f_low, self.global_platt)

        return {
            "calibrated_confidence": round(cal_conf, 4),
            "bias_discount": bias_discount,
            "suppression_boost": supp_boost if supp_boost != 1.0 else None,
            "negation_discount": (neg_discount
                                  if neg_discount != 1.0 else None),
            "negation_fp_rate": (round(neg_fp_rate, 4)
                                 if neg_fp_rate > 0 else None),
            "final_confidence": round(final_conf, 4),
            "platt_type": used_platt,
            "platt_T": platt_params["temperature"],
            "platt_b": platt_params["bias"],
            "bias_adjustments": bias_details if bias_details else None,
            "suppression_adjustments": (supp_details
                                        if supp_details else None),
        }


# ================================================================
# Phase A: Calibrate
# ================================================================
def run_calibrate(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    findings_jsonl = OUT_DIR / "calibration_findings.jsonl"
    checkpoint_path = OUT_DIR / "calibration_checkpoint.json"
    output_path = OUT_DIR / "finding_calibration.json"

    print("=" * 60)
    print("MedGemma: Calibrate — Fit Per-Finding Platt T,b")
    print(f"  Data source: {MIMIC_TRAIN} (AP views)")
    print(f"  N images:    {args.n_images}")
    print(f"  Output:      {output_path}")
    print("=" * 60)

    ap_images = load_mimic_ap_images(args.n_images, seed=args.seed)

    processed_ids = set()
    if args.resume and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        processed_ids = set(ckpt.get("processed_ids", []))
        print(f"Resuming: {len(processed_ids)} images already processed\n")

    model, processor = load_model()

    n_total_findings = 0
    start_time = time.time()
    mode = "a" if args.resume else "w"

    with open(findings_jsonl, mode, encoding="utf-8") as fout:
        for idx, img_data in enumerate(tqdm(ap_images,
                                            desc="Calibration")):
            img_id = img_data["image_name"].replace(".jpg", "")
            if img_id in processed_ids:
                continue

            try:
                pil = Image.open(img_data["image_path"]).convert("RGB")
            except Exception as e:
                tqdm.write(f"[{idx+1}] SKIP: cannot load "
                           f"{img_data['image_name']}: {e}")
                continue

            gt_report = img_data["gt_report"]

            try:
                report = generate_report(model, processor, pil,
                                         temperature=0.2, top_p=0.9)
            except Exception as e:
                tqdm.write(f"[{idx+1}] ERROR: {e}")
                continue
            report = report.strip()
            if not report:
                continue

            findings = extract_findings(report)
            finding_labels = [f[0] for f in findings]

            gt_findings = extract_findings(gt_report) if gt_report else []
            gt_set = set(f[0].lower() for f in gt_findings)
            if not gt_set and gt_report:
                for p in [r"\bnormal\b", r"\bclear\b",
                          r"\bunremarkable\b"]:
                    if re.search(p, gt_report, re.IGNORECASE):
                        gt_set = {"no finding"}
                        break

            if not findings or finding_labels == ["no finding"]:
                processed_ids.add(img_id)
                continue

            diag_data = compute_diagnostic_probe(
                model, processor, pil, finding_labels)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for label, _, _ in findings:
                diag = diag_data.get(label, {})
                gt_match = label.lower() in gt_set if gt_set else None
                row = {
                    "image_id": img_id,
                    "image": img_data["image_name"],
                    "finding": label,
                    "gt_match": gt_match,
                    "nll_diff": diag.get("nll_diff"),
                    "diagnostic_confidence": diag.get(
                        "diagnostic_confidence"),
                    "positive_nll": diag.get("positive_nll"),
                    "negative_nll": diag.get("negative_nll"),
                }
                fout.write(json.dumps(row) + "\n")
                n_total_findings += 1

            processed_ids.add(img_id)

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
                tqdm.write(
                    f"  [{idx+1}/{len(ap_images)}] "
                    f"{n_total_findings} findings, "
                    f"~{remaining/60:.0f} min remaining")

    phase1_time = time.time() - start_time
    print(f"\nCalibration data collected: {len(processed_ids)} images, "
          f"{n_total_findings} findings in {phase1_time/60:.1f} min")

    print("\n--- Loading calibration samples ---")
    all_rows = []
    with open(findings_jsonl, "r") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                all_rows.append(json.loads(ln))
    print(f"  Loaded {len(all_rows)} finding rows")

    print("\n--- Fitting Platt Scaling ---")
    global_platt, per_finding_platt = fit_all_platt(all_rows)

    print("\n--- ECE Validation ---")
    ece_results = compute_ece(all_rows, global_platt, per_finding_platt)

    print("\n--- Loading Bias Test Data ---")
    bias_pairs, compound_bias, suppression, negation_fp = (
        load_and_build_bias())

    print("\n--- Computing Per-Finding Priors ---")
    priors = compute_priors(all_rows)

    output = {
        "metadata": {
            "n_calibration_images": len(processed_ids),
            "n_calibration_samples": len(all_rows),
            "n_with_gt": sum(1 for r in all_rows
                             if r.get("gt_match") is not None),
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
    print(f"  Per-finding Platt:    {len(per_finding_platt)} findings "
          f"calibrated")
    print(f"  Global Platt:         T={global_platt['temperature']}, "
          f"b={global_platt['bias']}")
    print(f"  ECE (raw):            "
          f"{ece_results['raw_diagnostic']['ece']}")
    print(f"  ECE (global Platt):   "
          f"{ece_results['global_platt']['ece']}")
    print(f"  ECE (per-find Platt): "
          f"{ece_results['per_finding_platt']['ece']}")
    print(f"  Bias pairs:           {len(bias_pairs)}")
    print(f"  Compound bias:        {len(compound_bias)}")
    print(f"  Suppression:          {len(suppression)}")
    print(f"  Total time:           {total_time/60:.1f} min")
    print(f"  Output:               {output_path}")
    print(f"\nNext: python medgemmaplatconf.py infer --limit 100")
    print(f"{'=' * 60}")


# ================================================================
# Phase B: Inference
# ================================================================
def run_infer(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    calibration_path = Path(args.calibration)

    assert TEST_IMG_DIR.exists(), f"Missing {TEST_IMG_DIR}"
    assert TEST_JSONL.exists(), f"Missing {TEST_JSONL}"

    model, processor = load_model()

    print("--- Loading Calibration ---")
    calibrator = FindingCalibrator(calibration_path)

    data = read_jsonl(TEST_JSONL)
    data = data[:args.limit]
    print(f"\nProcessing {len(data)} test images\n")

    all_finding_rows = []
    image_results = []
    start_time = time.time()

    for idx, row in enumerate(tqdm(data,
                                   desc="Inference + Diagnostic Probe")):
        img_name = row.get("image") or (
            row.get("images", [None])[0]
            if row.get("images") else None)
        if not img_name:
            continue

        img_path = (TEST_IMG_DIR / img_name).resolve()
        if not img_path.exists():
            tqdm.write(f"[{idx+1}] SKIP: {img_path} not found")
            continue

        img_id = img_path.stem
        pil = Image.open(img_path).convert("RGB")

        try:
            report = generate_report(model, processor, pil,
                                     temperature=0.2, top_p=0.9)
        except Exception as e:
            tqdm.write(f"[{idx+1}] ERROR generating report: {e}")
            continue
        report = report.strip()
        if not report:
            continue

        findings = extract_findings(report)
        finding_labels = [f[0] for f in findings]

        if not findings or finding_labels == ["no finding"]:
            image_results.append({
                "image_id": img_id, "image": img_name,
                "report": report,
                "findings": finding_labels or ["no finding"],
                "finding_confidences": [],
            })
            continue

        tqdm.write(
            f"[{idx+1}] {img_name} — "
            f"{len(finding_labels)} findings: "
            f"{', '.join(finding_labels)}")
        diag_data = compute_diagnostic_probe(
            model, processor, pil, finding_labels)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        img_finding_confs = []
        for label, cs, ce in findings:
            diag = diag_data.get(label, {})
            finding_row = {
                "finding": label,
                "nll_diff": diag.get("nll_diff"),
                "diagnostic_confidence": diag.get(
                    "diagnostic_confidence"),
                "positive_nll": diag.get("positive_nll"),
                "negative_nll": diag.get("negative_nll"),
                "image_id": img_id,
            }
            all_finding_rows.append(finding_row)
            img_finding_confs.append(dict(finding_row))

        image_results.append({
            "image_id": img_id, "image": img_name,
            "report": report,
            "findings": finding_labels,
            "finding_confidences": img_finding_confs,
        })

    phase1_time = time.time() - start_time
    print(f"\nPhase 1 complete: {len(image_results)} images, "
          f"{len(all_finding_rows)} findings in {phase1_time/60:.1f} min")

    print("\nApplying finding-specific bias-aware confidence...")

    image_findings_map = {}
    for img_res in image_results:
        image_findings_map[img_res.get("image_id", "")] = (
            img_res.get("findings", []))

    for row in all_finding_rows:
        nll_diff = row.get("nll_diff")
        if nll_diff is None:
            row["confidence"] = None
            continue
        co_findings = image_findings_map.get(
            row.get("image_id", ""), [])
        row["confidence"] = calibrator.compute_confidence(
            row["finding"], nll_diff, co_findings)

    conf_lookup = {}
    for row in all_finding_rows:
        conf_lookup[(row.get("image_id"), row.get("finding"))] = (
            row.get("confidence"))

    for img_res in image_results:
        clean_confs = []
        for fc in img_res.get("finding_confidences", []):
            finding = fc["finding"]
            key = (fc.get("image_id", img_res.get("image_id")), finding)
            conf = conf_lookup.get(key) or {}

            entry = {
                "finding": finding,
                "confidence": conf.get("final_confidence"),
                "calibrated_confidence": conf.get(
                    "calibrated_confidence"),
                "bias_discount": conf.get("bias_discount"),
                "suppression_boost": conf.get("suppression_boost"),
                "negation_discount": conf.get("negation_discount"),
                "platt_type": conf.get("platt_type"),
                "diagnostic_confidence": fc.get(
                    "diagnostic_confidence"),
                "nll_diff": fc.get("nll_diff"),
                "positive_nll": fc.get("positive_nll"),
                "negative_nll": fc.get("negative_nll"),
            }
            if conf.get("bias_adjustments"):
                entry["bias_adjustments"] = conf["bias_adjustments"]
            if conf.get("suppression_adjustments"):
                entry["suppression_adjustments"] = conf[
                    "suppression_adjustments"]
            clean_confs.append(entry)

        img_res["finding_confidences"] = clean_confs

    output = {
        "model": MODEL_ID,
        "n_images": len(image_results),
        "n_findings": len(all_finding_rows),
        "calibration": {
            "type": "finding_specific_bias_aware",
            "source": "MIMIC-CXR train (no leakage with MIMICtest)",
            "global_platt": calibrator.global_platt,
            "n_per_finding_platt": len(calibrator.per_finding_platt),
            "per_finding_platt_available": list(
                calibrator.per_finding_platt.keys()),
            "n_bias_pairs": len(calibrator.bias_pairs),
            "n_compound_bias": len(calibrator.compound_bias),
            "n_suppression": len(calibrator.suppression),
        },
        "results": image_results,
    }

    out_path = OUT_DIR / "inference_confidence_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    n_bias = sum(1 for r in all_finding_rows
                 if r.get("confidence")
                 and r["confidence"].get("bias_discount", 1.0) < 1.0)
    n_supp = sum(1 for r in all_finding_rows
                 if r.get("confidence")
                 and r["confidence"].get("suppression_boost") is not None)
    n_neg = sum(1 for r in all_finding_rows
                if r.get("confidence")
                and r["confidence"].get("negation_discount") is not None)

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done! {len(image_results)} images, "
          f"{len(all_finding_rows)} findings")
    print(f"  Bias-adjusted:     {n_bias}/{len(all_finding_rows)}")
    print(f"  Suppression-boost: {n_supp}/{len(all_finding_rows)}")
    print(f"  Negation-adjusted: {n_neg}/{len(all_finding_rows)}")
    print(f"Total time: {total_time/60:.1f} min")
    print(f"Output: {out_path}")
    print(f"{'='*60}")


# ================================================================
# Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="MedGemma: NLL Probe Confidence Scoring")
    subparsers = parser.add_subparsers(dest="command")

    cal_parser = subparsers.add_parser(
        "calibrate",
        help="Fit Platt parameters on MIMIC train")
    cal_parser.add_argument("--n-images", type=int, default=1000,
                            help="Number of MIMIC train images")
    cal_parser.add_argument("--seed", type=int, default=SEED)
    cal_parser.add_argument("--gpu", type=str, default="1")
    cal_parser.add_argument("--resume", action="store_true",
                            help="Resume from checkpoint")

    inf_parser = subparsers.add_parser(
        "infer",
        help="Run inference on MIMICtest with confidence")
    inf_parser.add_argument("--limit", type=int, default=100,
                            help="Number of test images")
    inf_parser.add_argument("--gpu", type=str, default="1")
    inf_parser.add_argument("--calibration", type=str,
                            default=str(OUT_DIR /
                                        "finding_calibration.json"),
                            help="Path to finding_calibration.json")

    args = parser.parse_args()

    if args.command == "calibrate":
        run_calibrate(args)
    elif args.command == "infer":
        run_infer(args)
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python medgemmaplatconf.py calibrate --n-images 1000 "
              "--gpu 2")
        print("  python medgemmaplatconf.py infer --limit 100 --gpu 2")


if __name__ == "__main__":
    main()
