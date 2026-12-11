#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Confidence Fix: Self-Consistency Sampling + Platt Calibration
==============================================================
Two-phase script that fixes the low-confidence problem from the NLL probe by
replacing it with self-consistency sampling as the primary confidence signal.

WHY THE NLL PROBE FAILS:
  The contrastive NLL probe uses a rigid template ("The chest X-ray shows X"
  vs "shows no X") that is disconnected from how the model actually generates
  reports. Result: 70.8% of nll_diffs are NEGATIVE (model prefers "no X" even
  for findings it just wrote). Platt scaling then compresses everything to
  a narrow [0.13, 0.62] band — giving ~0.28 confidence for cardiomegaly.

WHAT THIS SCRIPT DOES INSTEAD:
  1. Self-Consistency Sampling (PRIMARY confidence signal):
     - Generate 1 canonical report (T=0.2) + K diverse samples (T=0.7)
     - For each finding in the canonical report, count how many of the K+1
       reports mention it: consistency_rate = count / (K+1)
     - A finding mentioned in 6/6 reports → consistency=1.0 → HIGH confidence
     - A finding mentioned in 1/6 reports → consistency=0.17 → LOW confidence
     - This directly measures model certainty without template mismatch.

  2. Token Probability (secondary, reported but not in primary score):
     - Teacher-force the canonical report to get per-token log-probs
     - For each finding, report the token probability at its span
     - Included for transparency / downstream analysis

  3. Per-finding Platt Calibration on consistency rates:
     - sigmoid((consistency - b) / T) with per-finding T,b learned on MIMIC TRAIN
     - Consistency is already [0,1] so Platt has much less to correct vs NLL diff

  4. Bias Adjustments (same proven pipeline):
     - Co-occurrence bias penalty, suppression boost, negation prior discount

Phase A — Calibrate: Generate K+1 reports per MIMIC TRAIN image, compute
          consistency vs GT, fit per-finding Platt parameters, package bias.
Phase B — Inference: Generate K+1 reports per MIMICtest image, compute
          consistency-based confidence with bias adjustments.

Data flow (NO leakage):
  - Calibration: MIMIC-CXR train AP views (mimicdataset/)
  - Bias data: biastest1 + biastestextended (separate images)
  - Inference: MIMICtest/ (completely separate from calibration)

Usage:
  python confidencefix.py calibrate --n-images 1000 --gpu 2
  python confidencefix.py calibrate --n-images 1000 --resume
  python confidencefix.py infer --limit 100 --gpu 2
  python confidencefix.py infer --limit 100 --n-samples 8 --gpu 2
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

OUT_DIR       = Path("local/xainewtest/confidencefix")

BIAS_SIMPLE   = Path("local/xainewtest/biastest1/bias_results_20260330_183955.json")
BIAS_EXTENDED = Path("local/xainewtest/biastestextended/outputs/extended_bias_results_20260414_090550.json")

MODEL_ID      = "ECOFRI/CXR-LLAVA-v2"
TORCH_DTYPE   = torch.bfloat16 if torch.cuda.is_available() else torch.float32
IMAGE_TOKEN_INDEX = -200

SEED = 42
DEFAULT_K = 5                  # number of diversity samples (+ 1 canonical)
CANONICAL_TEMP = 0.2           # temperature for canonical report
SAMPLE_TEMP = 0.7              # temperature for diversity samples
MIN_SAMPLES_PER_FINDING = 10   # min for per-finding Platt fit
CALIBRATION_N_BINS = 10        # ECE bins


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


def extract_finding_labels(text: str) -> set:
    """Extract just the canonical label set from text."""
    return set(f[0].lower() for f in extract_findings(text))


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
# Core: Direct Generation (bypasses streamer to avoid timeout)
# ================================================================
def _generate_report_direct(model, pil_image: Image.Image,
                            temperature: float = 0.2,
                            top_p: float = 0.9,
                            max_retries: int = 3) -> str:
    """
    Generate a report by calling model.generate() directly, bypassing
    the TextIteratorStreamer (which has a hardcoded 15s timeout that
    crashes under load).

    Falls back to the streamer-based method if direct generation fails.
    """
    device = model.device

    # Preprocess image (same as model's internal method)
    image_gray = pil_image.convert('L')
    image_np = np.array(image_gray)
    if len(image_np.shape) == 2:
        image_np = np.expand_dims(image_np, axis=-1)

    images = model.vision_tower.image_processor(
        image_np, return_tensors='pt'
    )['pixel_values'].to(device)

    # Build chat prompt (same as write_radiologic_report)
    chat = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user",
         "content": "<image>\nWrite a radiologic report on the given "
                    "chest radiograph, including information about "
                    "atelectasis, cardiomegaly, consolidation, "
                    "pulmonary edema, pleural effusion, and "
                    "pneumothorax.\n"}
    ]
    prompt = model.apply_chat_template(chat)
    input_ids = model.tokenizer_image_token(
        prompt, model.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).to(device)

    do_sample = temperature > 0.001
    max_context_length = getattr(model.config,
                                 'max_position_embeddings', 2048)
    max_new_tokens = min(512,
                         max_context_length - input_ids.shape[-1] - 1)

    for attempt in range(max_retries):
        try:
            with torch.no_grad():
                output_ids = model.generate(
                    inputs=input_ids,
                    images=images,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    generation_config=model.generation_config,
                )
            # Decode only the new tokens (skip prompt)
            new_ids = output_ids[0, input_ids.shape[-1]:]
            text = model.tokenizer.decode(
                new_ids, skip_special_tokens=True
            ).strip()
            if text:
                return text
        except Exception as e:
            if attempt < max_retries - 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            else:
                raise

    return ""


def generate_sampled_reports(
    model, pil_image: Image.Image,
    K: int = DEFAULT_K,
    canonical_temp: float = CANONICAL_TEMP,
    sample_temp: float = SAMPLE_TEMP,
) -> Tuple[str, List[str]]:
    """
    Generate K+1 reports:
      - 1 canonical (low temperature, near-deterministic)
      - K diverse samples (higher temperature)

    Uses direct model.generate() to avoid TextIteratorStreamer timeout.
    Returns: (canonical_report, [sample_1, ..., sample_K])
    """
    canonical = _generate_report_direct(
        model, pil_image, temperature=canonical_temp)

    samples = []
    for i in range(K):
        try:
            report = _generate_report_direct(
                model, pil_image, temperature=sample_temp)
            samples.append(report)
        except Exception as e:
            # If a sample fails, record empty (won't count as having
            # any finding → lowers consistency for borderline findings)
            samples.append("")

        # Clear cache between samples to avoid OOM
        if torch.cuda.is_available() and (i + 1) % 3 == 0:
            torch.cuda.empty_cache()

    return canonical, samples


def compute_consistency(
    canonical_findings: List[Tuple[str, int, int]],
    sample_reports: List[str],
) -> Dict[str, float]:
    """
    For each finding in the canonical report, compute the fraction of
    ALL reports (canonical + K samples) that mention it.

    Returns: {finding_label: consistency_rate}

    Example with K=5 (6 total reports):
      Finding in 6/6 → consistency=1.000 (very confident)
      Finding in 4/6 → consistency=0.667 (moderately confident)
      Finding in 1/6 → consistency=0.167 (only in canonical, uncertain)
    """
    K = len(sample_reports)
    total_reports = K + 1  # canonical counts as 1

    # Extract finding labels from each sample report
    sample_finding_sets = []
    for report in sample_reports:
        labels = extract_finding_labels(report)
        sample_finding_sets.append(labels)

    consistency = {}
    for (label, _, _) in canonical_findings:
        if label == "no finding":
            continue
        label_lower = label.lower()
        # Start count at 1 (canonical report is guaranteed to have this finding)
        count = 1
        for sample_labels in sample_finding_sets:
            if label_lower in sample_labels:
                count += 1
        consistency[label] = count / total_reports

    return consistency


# ================================================================
# Core: Token Probability (Teacher-Forcing)
# ================================================================
def compute_token_probabilities(
    model, pil_image: Image.Image, report: str,
    findings: List[Tuple[str, int, int]],
) -> Tuple[Dict[str, Dict[str, float]], float]:
    """
    Teacher-force the generated report through the model to get per-token
    log-probabilities. For each finding, extract the mean token probability
    at the finding's span.

    Returns: (per_finding_data, report_mean_token_prob)
    """
    device = model.device
    tokenizer = model.tokenizer

    # Build prompt matching the EXACT generation context
    # (use model's own apply_chat_template for consistency)
    chat = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user",
         "content": "<image>\nWrite a radiologic report on the given "
                    "chest radiograph, including information about "
                    "atelectasis, cardiomegaly, consolidation, "
                    "pulmonary edema, pleural effusion, and "
                    "pneumothorax.\n"}
    ]
    prompt_text = model.apply_chat_template(chat)

    prompt_ids = model.tokenizer_image_token(
        prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    )
    report_token_ids = tokenizer.encode(report, add_special_tokens=False)
    report_ids = torch.tensor(report_token_ids, dtype=torch.long)
    L_report = len(report_ids)

    if L_report == 0:
        return {}, 0.0

    full_ids = torch.cat([prompt_ids, report_ids]).unsqueeze(0).to(device)

    # Preprocess image
    image_gray = pil_image.convert('L')
    image_np = np.array(image_gray)
    if len(image_np.shape) == 2:
        image_np = np.expand_dims(image_np, axis=-1)
    images = model.vision_tower.image_processor(
        image_np, return_tensors='pt'
    )['pixel_values'].to(device)

    # Forward pass
    with torch.no_grad():
        outputs = model(input_ids=full_ids, images=images)
        logits = outputs.logits

    # Extract per-token log-probs for report tokens
    report_logits = logits[0, -(L_report + 1):-1, :].float()
    report_log_probs = F.log_softmax(report_logits, dim=-1)
    report_ids_gpu = report_ids.to(device)
    per_token_lp = report_log_probs.gather(
        1, report_ids_gpu.unsqueeze(1)
    ).squeeze(1).cpu()
    per_token_prob = per_token_lp.exp()

    report_mean_prob = float(per_token_prob.mean().item())

    # Build character-to-token mapping for finding span extraction
    decoded_full = tokenizer.decode(report_token_ids)
    token_char_ends = []
    for ti in range(L_report):
        prefix_text = tokenizer.decode(report_token_ids[:ti + 1])
        token_char_ends.append(len(prefix_text))
    decoded_lower = decoded_full.lower()

    results = {}
    for (label, char_start, char_end) in findings:
        if label == "no finding":
            continue

        finding_text = report[char_start:char_end].lower()
        tok_start, tok_end = None, None

        # Find finding text in decoded tokens
        dec_pos = decoded_lower.find(finding_text)
        if dec_pos >= 0:
            dec_end = dec_pos + len(finding_text)
            for ti in range(L_report):
                if tok_start is None and token_char_ends[ti] > dec_pos:
                    tok_start = ti
                if token_char_ends[ti] >= dec_end:
                    tok_end = ti + 1
                    break

        # Fallback: search for canonical label text
        if tok_start is None or tok_end is None:
            dec_pos = decoded_lower.find(label.lower())
            if dec_pos >= 0:
                dec_end = dec_pos + len(label)
                for ti in range(L_report):
                    if tok_start is None and token_char_ends[ti] > dec_pos:
                        tok_start = ti
                    if token_char_ends[ti] >= dec_end:
                        tok_end = ti + 1
                        break

        if tok_start is not None and tok_end is not None and tok_end > tok_start:
            span_prob = per_token_prob[tok_start:tok_end]
            mean_prob = float(span_prob.mean().item())
            min_prob = float(span_prob.min().item())
        else:
            mean_prob = report_mean_prob
            min_prob = float(per_token_prob.min().item())

        # Relative token probability (vs report average)
        relative_prob = mean_prob / max(report_mean_prob, 1e-8)

        results[label] = {
            "token_prob": round(mean_prob, 6),
            "min_token_prob": round(min_prob, 6),
            "relative_token_prob": round(relative_prob, 4),
        }

    return results, report_mean_prob


# ================================================================
# Platt Scaling Fit (on consistency rates)
# ================================================================
def fit_platt(values, labels, min_samples=MIN_SAMPLES_PER_FINDING):
    """
    Fit Platt scaling: sigmoid((x - b) / T) to minimize log-loss.
    values: consistency rates in [0, 1]
    labels: 1.0 if finding is in GT, 0.0 otherwise
    """
    values = np.array(values, dtype=np.float64)
    labels = np.array(labels, dtype=np.float64)

    if len(values) < min_samples:
        return None
    if labels.sum() < 3 or (1 - labels).sum() < 3:
        return None

    def _log_loss(T, b):
        z = (values - b) / max(T, 1e-6)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    best_loss = float('inf')
    best_T, best_b = 0.2, 0.5

    # Coarse grid — consistency is in [0, 1]
    for T in np.arange(0.01, 0.51, 0.02):
        for b in np.arange(0.0, 1.01, 0.05):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    # Fine grid around best
    for T in np.arange(max(0.005, best_T - 0.03), best_T + 0.03, 0.002):
        for b in np.arange(max(-0.2, best_b - 0.08), best_b + 0.08, 0.005):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    return {
        "temperature": round(float(best_T), 6),
        "bias": round(float(best_b), 6),
        "log_loss": round(float(best_loss), 6),
        "n_samples": len(values),
    }


def fit_all_platt(all_rows):
    """Fit global + per-finding Platt scaling on consistency rates."""
    by_finding = defaultdict(lambda: {"consistencies": [], "labels": []})
    global_cons = []
    global_labels = []

    for row in all_rows:
        consistency = row.get("consistency_rate")
        gt_match = row.get("gt_match")
        finding = row.get("finding", "").lower()

        if consistency is None or gt_match is None:
            continue

        label = 1.0 if gt_match else 0.0
        global_cons.append(consistency)
        global_labels.append(label)
        by_finding[finding]["consistencies"].append(consistency)
        by_finding[finding]["labels"].append(label)

    print(f"\n  Total calibration samples: {len(global_cons)}")
    print(f"  Positive (gt_match=True): {int(sum(global_labels))}")
    print(f"  Negative (gt_match=False): {int(len(global_labels) - sum(global_labels))}")

    # Global Platt
    global_platt = fit_platt(global_cons, global_labels, min_samples=20)
    if global_platt:
        print(f"\n  Global Platt: T={global_platt['temperature']}, "
              f"b={global_platt['bias']}, loss={global_platt['log_loss']}")
    else:
        print("\n  WARNING: Could not fit global Platt (insufficient data)")
        global_platt = {"temperature": 0.2, "bias": 0.5, "log_loss": 999.0,
                        "n_samples": 0}

    # Per-finding Platt
    per_finding = {}
    print(f"\n  Per-finding Platt scaling:")
    for finding in sorted(by_finding.keys()):
        data = by_finding[finding]
        n = len(data["consistencies"])
        n_pos = int(sum(data["labels"]))
        n_neg = n - n_pos

        result = fit_platt(data["consistencies"], data["labels"])
        if result:
            per_finding[finding] = result
            print(f"    {finding:30s} n={n:4d} (+{n_pos}/-{n_neg}) "
                  f"T={result['temperature']:.4f} b={result['bias']:.4f} "
                  f"loss={result['log_loss']:.4f}")
        else:
            print(f"    {finding:30s} n={n:4d} (+{n_pos}/-{n_neg}) "
                  f"→ fallback to global (insufficient data)")

    return global_platt, per_finding


# ================================================================
# ECE Validation
# ================================================================
def compute_ece(all_rows, global_platt, per_finding_platt,
                n_bins=CALIBRATION_N_BINS):
    def _sigmoid(x, T, b):
        z = (x - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    raw_pairs = []
    global_pairs = []
    perfind_pairs = []

    for row in all_rows:
        consistency = row.get("consistency_rate")
        gt_match = row.get("gt_match")
        if consistency is None or gt_match is None:
            continue

        gt = 1.0 if gt_match else 0.0
        finding = row.get("finding", "").lower()

        # Raw consistency as confidence
        raw_pairs.append((consistency, gt))

        # Global Platt
        g_conf = _sigmoid(consistency, global_platt["temperature"],
                          global_platt["bias"])
        global_pairs.append((g_conf, gt))

        # Per-finding Platt
        params = per_finding_platt.get(finding, global_platt)
        pf_conf = _sigmoid(consistency, params["temperature"], params["bias"])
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
    print(f"    Raw consistency:       ECE={raw_ece}  (n={len(raw_pairs)})")
    print(f"    Global Platt:          ECE={global_ece}  (n={len(global_pairs)})")
    print(f"    Per-finding Platt:     ECE={perfind_ece}  (n={len(perfind_pairs)})")

    return {
        "raw_consistency": {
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
# FindingCalibrator (applies calibration + bias adjustments)
# ================================================================
class FindingCalibrator:
    """
    Loads consistency_calibration.json and applies:
      1. Per-finding Platt on consistency rate (or global fallback)
      2. Co-occurrence bias penalty
      3. Suppression boost
      4. Negation prior discount
    """

    def __init__(self, calibration_path: Path):
        assert calibration_path.exists(), (
            f"Missing calibration file: {calibration_path}\n"
            f"Run: python confidencefix.py calibrate --n-images 1000")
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
        print(f"    [calibrator] Method: {meta.get('method', 'unknown')}")
        print(f"    [calibrator] K={meta.get('K', '?')} samples, "
              f"sample_temp={meta.get('sample_temperature', '?')}")
        print(f"    [calibrator] {n_pf} per-finding Platt, "
              f"{len(self.bias_pairs)} bias pairs, "
              f"{len(self.compound_bias)} compound, "
              f"{len(self.suppression)} suppression")
        print(f"    [calibrator] Global Platt: "
              f"T={self.global_platt['temperature']}, "
              f"b={self.global_platt['bias']}")

        ece = self.cal.get("ece_validation", {})
        if ece:
            raw_ece = ece.get("raw_consistency", {}).get("ece")
            pf_ece = ece.get("per_finding_platt", {}).get("ece")
            print(f"    [calibrator] ECE: raw_consistency={raw_ece}, "
                  f"per_finding_platt={pf_ece}")

    def _platt_sigmoid(self, x: float, T: float, b: float) -> float:
        z = (x - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def calibrated_confidence(self, finding: str,
                              consistency: float) -> float:
        """Per-finding Platt calibration on consistency rate."""
        f_low = finding.lower()
        params = self.per_finding_platt.get(f_low, self.global_platt)
        return self._platt_sigmoid(consistency,
                                   params["temperature"], params["bias"])

    def bias_penalty(self, finding: str,
                     co_findings: List[str]) -> Tuple[float, List[Dict]]:
        """
        Co-occurrence bias penalty.
        If this finding is predicted alongside triggers known to induce it
        as a false positive, apply a confidence discount.
        """
        f_low = finding.lower()
        co_set = set(g.lower() for g in co_findings if g.lower() != f_low)
        total_penalty = 0.0
        details = []

        # 1-to-1 bias pairs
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

        # Compound bias: 2-to-1, 3-to-1, chain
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

        total_penalty = min(total_penalty, 0.40)  # cap
        discount = 1.0 - total_penalty
        return round(discount, 4), details

    def suppression_boost(self, finding: str,
                          co_findings: List[str]) -> Tuple[float, List[Dict]]:
        """
        If a co-finding is known to suppress this finding, yet the model
        still predicted it, this suggests stronger evidence → small boost.
        """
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

        boost_factor = 1.0 + min(total_boost, 0.10)  # cap at 10%
        return round(boost_factor, 4), details

    def negation_prior(self, finding: str) -> Tuple[float, float]:
        """
        Findings with high FP rates on normal images get slight discount.
        """
        f_low = finding.lower()
        neg = self.negation_fp.get(f_low)
        if not neg:
            return 1.0, 0.0
        fp_rate = neg.get("fp_rate", 0)
        discount = 1.0 - fp_rate * 0.25
        return round(max(discount, 0.85), 4), fp_rate

    def compute_confidence(
        self, finding: str, consistency: float, co_findings: List[str]
    ) -> Dict[str, Any]:
        """
        Full pipeline: Platt-calibrate consistency → bias penalty →
        suppression boost → negation prior → final confidence.
        """
        # Step 1: Per-finding Platt on consistency rate
        cal_conf = self.calibrated_confidence(finding, consistency)

        # Step 2: Bias penalty
        bias_discount, bias_details = self.bias_penalty(
            finding, co_findings)

        # Step 3: Suppression boost
        supp_boost, supp_details = self.suppression_boost(
            finding, co_findings)

        # Step 4: Negation prior
        neg_discount, neg_fp_rate = self.negation_prior(finding)

        # Combine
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
# Model loading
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
    return model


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
        text_list = None
        if isinstance(text_raw, str) and text_raw.startswith("["):
            try:
                text_list = ast.literal_eval(text_raw)
            except (ValueError, SyntaxError):
                text_list = None

        for i, p in enumerate(paths):
            full_path = MIMIC_IMAGES / p
            if full_path.exists():
                # Pair each AP image with its corresponding GT report
                if text_list and i < len(text_list):
                    gt_report = text_list[i]
                elif text_list:
                    gt_report = text_list[0]
                elif isinstance(text_raw, str) and not pd.isna(text_raw):
                    gt_report = text_raw
                else:
                    gt_report = ""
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
# Phase A: Calibrate
# ================================================================
def run_calibrate(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cal_findings_path = OUT_DIR / "calibration_findings.jsonl"
    checkpoint_path = OUT_DIR / "calibration_checkpoint.json"
    output_path = OUT_DIR / "consistency_calibration.json"

    K = args.n_samples

    print("=" * 60)
    print("Self-Consistency Calibration")
    print(f"  Data source: {MIMIC_TRAIN} (AP views)")
    print(f"  N images:    {args.n_images}")
    print(f"  K samples:   {K} (+ 1 canonical = {K+1} reports/image)")
    print(f"  Sample temp: {SAMPLE_TEMP}")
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
    # Step 2: Load model
    # ----------------------------------------------------------
    model = load_model()

    n_total_findings = 0
    start_time = time.time()
    mode = "a" if args.resume else "w"
    all_cal_rows = []

    # Reload existing calibration data if resuming
    if args.resume and cal_findings_path.exists():
        print("Reloading previously saved calibration rows...")
        with open(cal_findings_path, "r") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        all_cal_rows.append(json.loads(ln))
                    except json.JSONDecodeError:
                        continue
        n_total_findings = len(all_cal_rows)
        print(f"  Reloaded {len(all_cal_rows)} calibration rows\n")

    # ----------------------------------------------------------
    # Step 3: Process images — generate K+1 reports per image
    # ----------------------------------------------------------
    with open(cal_findings_path, mode, encoding="utf-8") as fout:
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

            # Generate K+1 reports
            canonical, samples = generate_sampled_reports(
                model, pil, K=K)

            if not canonical:
                processed_ids.add(img_id)
                continue

            # Extract findings from canonical report
            findings = extract_findings(canonical)
            finding_labels = [f[0] for f in findings]

            if not findings or finding_labels == ["no finding"]:
                processed_ids.add(img_id)
                continue

            # Compute consistency across all K+1 reports
            consistency = compute_consistency(findings, samples)

            # Extract GT findings from radiologist report
            gt_findings = extract_findings(gt_report) if gt_report else []
            gt_set = set(f[0].lower() for f in gt_findings)
            if not gt_set and gt_report:
                for p in [r"\bnormal\b", r"\bclear\b",
                          r"\bunremarkable\b"]:
                    if re.search(p, gt_report, re.IGNORECASE):
                        gt_set = {"no finding"}
                        break

            # Token probability (teacher-forcing)
            try:
                tok_data, report_mean_prob = compute_token_probabilities(
                    model, pil, canonical, findings)
            except Exception as e:
                tqdm.write(f"[{idx+1}] Token prob failed: {e}")
                tok_data, report_mean_prob = {}, 0.0

            # Store per-finding calibration data
            n_img_findings = 0
            for (label, _, _) in findings:
                if label == "no finding":
                    continue
                gt_match = (label.lower() in gt_set if gt_set
                            else None)
                cons_rate = consistency.get(label, 0.0)
                tok = tok_data.get(label, {})

                row = {
                    "image_id": img_id,
                    "finding": label,
                    "consistency_rate": round(cons_rate, 4),
                    "token_prob": tok.get("token_prob"),
                    "relative_token_prob": tok.get(
                        "relative_token_prob"),
                    "gt_match": gt_match,
                }
                fout.write(json.dumps(row) + "\n")
                all_cal_rows.append(row)
                n_total_findings += 1
                n_img_findings += 1

            processed_ids.add(img_id)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Log progress
            if n_img_findings > 0:
                cons_vals = [consistency.get(f[0], 0)
                             for f in findings if f[0] != "no finding"]
                avg_cons = (np.mean(cons_vals) if cons_vals
                            else 0)
                tqdm.write(
                    f"  [{idx+1}] {img_data['image_name']} — "
                    f"{n_img_findings} findings, "
                    f"avg consistency={avg_cons:.3f}")

            # Checkpoint every 50 images
            if (idx + 1) % 50 == 0:
                checkpoint_path.write_text(json.dumps({
                    "processed_ids": list(processed_ids),
                    "n_findings": n_total_findings,
                }), encoding="utf-8")
                fout.flush()

            if (idx + 1) % 100 == 0:
                elapsed = time.time() - start_time
                rate = elapsed / max(1, len(processed_ids))
                remaining_imgs = sum(
                    1 for img in ap_images
                    if img["image_name"].replace(".jpg", "")
                    not in processed_ids)
                remaining = rate * remaining_imgs
                tqdm.write(
                    f"  [{idx+1}/{len(ap_images)}] "
                    f"{n_total_findings} findings, "
                    f"~{remaining/60:.0f} min remaining")

    phase1_time = time.time() - start_time
    print(f"\nCalibration data collected: {len(processed_ids)} images, "
          f"{n_total_findings} findings in {phase1_time/60:.1f} min")

    # ----------------------------------------------------------
    # Step 4: Fit Platt scaling on consistency rates
    # ----------------------------------------------------------
    print("\n--- Fitting Platt Scaling on Consistency Rates ---")
    global_platt, per_finding_platt = fit_all_platt(all_cal_rows)

    # ----------------------------------------------------------
    # Step 5: ECE validation
    # ----------------------------------------------------------
    print("\n--- ECE Validation ---")
    ece_results = compute_ece(all_cal_rows, global_platt,
                              per_finding_platt)

    # ----------------------------------------------------------
    # Step 6: Consistency distribution stats
    # ----------------------------------------------------------
    cons_rates = [r["consistency_rate"] for r in all_cal_rows
                  if r.get("consistency_rate") is not None]
    gt_rows = [r for r in all_cal_rows
               if r.get("gt_match") is not None]
    pos_cons = [r["consistency_rate"] for r in gt_rows
                if r["gt_match"]]
    neg_cons = [r["consistency_rate"] for r in gt_rows
                if not r["gt_match"]]

    print(f"\n  --- Consistency Distribution ---")
    if cons_rates:
        print(f"    All findings:     mean={np.mean(cons_rates):.4f}  "
              f"std={np.std(cons_rates):.4f}  "
              f"range=[{np.min(cons_rates):.4f}, "
              f"{np.max(cons_rates):.4f}]")
    if pos_cons:
        print(f"    GT-positive:      mean={np.mean(pos_cons):.4f}  "
              f"std={np.std(pos_cons):.4f}")
    if neg_cons:
        print(f"    GT-negative (FP): mean={np.mean(neg_cons):.4f}  "
              f"std={np.std(neg_cons):.4f}")

    # Show what Platt does to key consistency values
    print(f"\n  --- Platt mapping (global) ---")
    T, b = global_platt["temperature"], global_platt["bias"]
    for c in [0.167, 0.333, 0.5, 0.667, 0.833, 1.0]:
        z = (c - b) / max(T, 1e-6)
        conf = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        print(f"    consistency={c:.3f} → confidence={conf:.4f}")

    # ----------------------------------------------------------
    # Step 7: Load bias data
    # ----------------------------------------------------------
    print("\n--- Loading Bias Test Data ---")
    bias_pairs, compound_bias, suppression, negation_fp = (
        load_and_build_bias())

    # ----------------------------------------------------------
    # Step 8: Save calibration
    # ----------------------------------------------------------
    output = {
        "metadata": {
            "method": "self_consistency_sampling",
            "n_calibration_images": len(processed_ids),
            "n_calibration_samples": len(all_cal_rows),
            "n_with_gt": sum(1 for r in all_cal_rows
                             if r.get("gt_match") is not None),
            "data_source": "MIMIC-CXR train (AP views)",
            "model": MODEL_ID,
            "K": K,
            "canonical_temperature": CANONICAL_TEMP,
            "sample_temperature": SAMPLE_TEMP,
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
    print(f"  Images processed:    {len(processed_ids)}")
    print(f"  Total findings:      {n_total_findings}")
    print(f"  Per-finding Platt:   {len(per_finding_platt)} findings "
          f"calibrated")
    print(f"  Global Platt:        T={global_platt['temperature']}, "
          f"b={global_platt['bias']}")
    ece_pf = ece_results.get('per_finding_platt', {}).get('ece')
    ece_raw = ece_results.get('raw_consistency', {}).get('ece')
    print(f"  ECE (raw):           {ece_raw}")
    print(f"  ECE (per-finding):   {ece_pf}")
    print(f"  Total time:          {total_time/60:.1f} min")
    print(f"  Output:              {output_path}")
    print(f"\nNext: python confidencefix.py infer --limit 100")
    print(f"{'=' * 60}")


# ================================================================
# Phase B: Inference
# ================================================================
def run_infer(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    calibration_path = Path(args.calibration)
    K = args.n_samples

    assert TEST_IMG_DIR.exists(), f"Missing {TEST_IMG_DIR}"
    assert TEST_JSONL.exists(), f"Missing {TEST_JSONL}"

    # ----------------------------------------------------------
    # Load model
    # ----------------------------------------------------------
    model = load_model()

    # ----------------------------------------------------------
    # Load calibration
    # ----------------------------------------------------------
    print("--- Loading Calibration ---")
    calibrator = FindingCalibrator(calibration_path)

    # ----------------------------------------------------------
    # Load test dataset
    # ----------------------------------------------------------
    data = read_jsonl(TEST_JSONL)
    data = data[:args.limit]
    print(f"\nProcessing {len(data)} test images "
          f"(K={K} samples each)\n")

    # ----------------------------------------------------------
    # Process each image
    # ----------------------------------------------------------
    all_finding_rows = []
    image_results = []
    start_time = time.time()

    for idx, row in enumerate(tqdm(data,
                                   desc="Inference + Confidence")):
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

        # Generate K+1 reports
        canonical, samples = generate_sampled_reports(
            model, pil, K=K)

        if not canonical:
            continue

        # Extract findings from canonical report
        findings = extract_findings(canonical)
        finding_labels = [f[0] for f in findings]

        if not findings or finding_labels == ["no finding"]:
            image_results.append({
                "image_id": img_id, "image": img_name,
                "report": canonical,
                "findings": finding_labels or ["no finding"],
                "n_samples": K + 1,
                "finding_confidences": [],
            })
            continue

        # Compute consistency across all K+1 reports
        consistency = compute_consistency(findings, samples)

        # Token probability (teacher-forcing, secondary metric)
        try:
            tok_data, report_mean_prob = compute_token_probabilities(
                model, pil, canonical, findings)
        except Exception as e:
            tqdm.write(f"[{idx+1}] Token prob failed: {e}")
            tok_data, report_mean_prob = {}, 0.0

        # Also count per-finding appearances across samples
        sample_finding_counts = defaultdict(int)
        for sample in samples:
            for label in extract_finding_labels(sample):
                sample_finding_counts[label] += 1

        tqdm.write(
            f"[{idx+1}] {img_name} — "
            f"{len(finding_labels)} findings: "
            f"{', '.join(finding_labels)}")

        # Build per-finding confidence scores
        img_finding_confs = []
        for (label, cs, ce) in findings:
            if label == "no finding":
                continue

            cons_rate = consistency.get(label, 0.0)
            tok = tok_data.get(label, {})
            co_findings = [f[0] for f in findings
                           if f[0] != label]

            # Apply calibrated confidence with bias adjustments
            conf_data = calibrator.compute_confidence(
                label, cons_rate, co_findings)

            finding_row = {
                "finding": label,
                "consistency_rate": round(cons_rate, 4),
                "n_samples_with_finding": int(
                    round(cons_rate * (K + 1))),
                "token_prob": tok.get("token_prob"),
                "relative_token_prob": tok.get(
                    "relative_token_prob"),
                "confidence": conf_data["final_confidence"],
                "calibrated_confidence": conf_data[
                    "calibrated_confidence"],
                "bias_discount": conf_data["bias_discount"],
                "suppression_boost": conf_data.get(
                    "suppression_boost"),
                "negation_discount": conf_data.get(
                    "negation_discount"),
                "platt_type": conf_data["platt_type"],
                "image_id": img_id,
            }
            if conf_data.get("bias_adjustments"):
                finding_row["bias_adjustments"] = conf_data[
                    "bias_adjustments"]
            if conf_data.get("suppression_adjustments"):
                finding_row["suppression_adjustments"] = conf_data[
                    "suppression_adjustments"]

            all_finding_rows.append(finding_row)
            img_finding_confs.append(dict(finding_row))

            tqdm.write(
                f"    {label:30s} "
                f"consistency={cons_rate:.3f} ({int(round(cons_rate*(K+1)))}/{K+1}) "
                f"→ conf={conf_data['final_confidence']:.4f} "
                f"(cal={conf_data['calibrated_confidence']:.4f} "
                f"bias={conf_data['bias_discount']})")

        image_results.append({
            "image_id": img_id, "image": img_name,
            "report": canonical,
            "findings": finding_labels,
            "n_samples": K + 1,
            "report_mean_token_prob": round(report_mean_prob, 6),
            "finding_confidences": img_finding_confs,
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------------------------------------------------------
    # Build output JSON
    # ----------------------------------------------------------
    output = {
        "model": MODEL_ID,
        "method": "self_consistency_sampling",
        "n_images": len(image_results),
        "n_findings": len(all_finding_rows),
        "sampling": {
            "K": K,
            "canonical_temperature": CANONICAL_TEMP,
            "sample_temperature": SAMPLE_TEMP,
            "total_reports_per_image": K + 1,
        },
        "calibration": {
            "type": "self_consistency_platt_bias_aware",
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

    out_path = OUT_DIR / "confidence_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # ----------------------------------------------------------
    # Summary statistics
    # ----------------------------------------------------------
    n_bias = sum(1 for r in all_finding_rows
                 if r.get("bias_discount", 1.0) < 1.0)
    n_supp = sum(1 for r in all_finding_rows
                 if r.get("suppression_boost") is not None)
    n_neg = sum(1 for r in all_finding_rows
                if r.get("negation_discount") is not None)

    all_confs = [r["confidence"] for r in all_finding_rows
                 if r.get("confidence")]
    all_cons = [r["consistency_rate"] for r in all_finding_rows
                if r.get("consistency_rate") is not None]

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done! {len(image_results)} images, "
          f"{len(all_finding_rows)} findings")
    print(f"  Bias-adjusted:     {n_bias}/{len(all_finding_rows)}")
    print(f"  Suppression-boost: {n_supp}/{len(all_finding_rows)}")
    print(f"  Negation-adjusted: {n_neg}/{len(all_finding_rows)}")
    if all_confs:
        print(f"\n  Final confidence distribution:")
        print(f"    Mean:   {np.mean(all_confs):.4f}")
        print(f"    Std:    {np.std(all_confs):.4f}")
        print(f"    Range:  [{np.min(all_confs):.4f}, "
              f"{np.max(all_confs):.4f}]")
        print(f"    Median: {np.median(all_confs):.4f}")
        q = np.percentile(all_confs, [10, 25, 50, 75, 90])
        print(f"    P10={q[0]:.4f} P25={q[1]:.4f} P50={q[2]:.4f} "
              f"P75={q[3]:.4f} P90={q[4]:.4f}")
    if all_cons:
        print(f"\n  Raw consistency distribution:")
        print(f"    Mean:   {np.mean(all_cons):.4f}")
        print(f"    Std:    {np.std(all_cons):.4f}")
        print(f"    Range:  [{np.min(all_cons):.4f}, "
              f"{np.max(all_cons):.4f}]")

    # Per-finding breakdown
    if all_finding_rows:
        print(f"\n  Per-finding confidence:")
        by_finding = defaultdict(list)
        for r in all_finding_rows:
            by_finding[r["finding"]].append(r)
        for f in sorted(by_finding):
            rows = by_finding[f]
            confs = [r["confidence"] for r in rows]
            cons = [r["consistency_rate"] for r in rows]
            print(f"    {f:30s} n={len(rows):3d}  "
                  f"conf={np.mean(confs):.4f}±{np.std(confs):.4f}  "
                  f"consistency={np.mean(cons):.3f}±"
                  f"{np.std(cons):.3f}")

    print(f"\n  Total time: {total_time/60:.1f} min")
    print(f"  Output: {out_path}")
    print(f"{'='*60}")


# ================================================================
# Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="CXR-LLaVA v2: Self-Consistency Confidence Scoring")
    subparsers = parser.add_subparsers(dest="command")

    # Calibrate subcommand
    cal_parser = subparsers.add_parser(
        "calibrate",
        help="Fit Platt parameters on MIMIC train")
    cal_parser.add_argument("--n-images", type=int, default=1000,
                            help="Number of MIMIC train images")
    cal_parser.add_argument("--n-samples", type=int, default=DEFAULT_K,
                            help=f"Diversity samples per image "
                                 f"(default: {DEFAULT_K})")
    cal_parser.add_argument("--seed", type=int, default=SEED)
    cal_parser.add_argument("--gpu", type=str, default="2")
    cal_parser.add_argument("--resume", action="store_true",
                            help="Resume from checkpoint")

    # Infer subcommand
    inf_parser = subparsers.add_parser(
        "infer",
        help="Run inference on MIMICtest with confidence")
    inf_parser.add_argument("--limit", type=int, default=100,
                            help="Number of test images")
    inf_parser.add_argument("--n-samples", type=int, default=DEFAULT_K,
                            help=f"Diversity samples per image "
                                 f"(default: {DEFAULT_K})")
    inf_parser.add_argument("--gpu", type=str, default="2")
    inf_parser.add_argument("--calibration", type=str,
                            default=str(OUT_DIR /
                                        "consistency_calibration.json"),
                            help="Path to calibration JSON")

    args = parser.parse_args()

    if args.command == "calibrate":
        run_calibrate(args)
    elif args.command == "infer":
        run_infer(args)
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python confidencefix.py calibrate --n-images 1000 "
              "--gpu 2")
        print("  python confidencefix.py infer --limit 100 --gpu 2")


if __name__ == "__main__":
    main()
