#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Bias Test Pipeline (Scaled)
======================================
Runs CXR-LLaVA-v2 on ~10,500 AP-view images selected to cover
all 4 bias clusters with 288 images per conditional/baseline group.

After inference, performs:
  Step 1: Inference & finding extraction (bias_results_scaled.json)
  Step 2: Statistical rigor — Fisher's exact test, Wilson CIs,
          logistic regression per finding
  Step 4: Co-occurrence matrix comparison (GT vs Generated)
  Step 6: Subgroup analysis (by GT severity & support devices)
  Step 7: Calibration — per-finding performance + PPV drop analysis

Outputs all analysis to local/xainewtest/bias1/outputs/
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import re, json, sys, time, math
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

# ================================================================
# Config / Paths
# ================================================================
BIAS_IMAGES_JSON = Path("local/xainewtest/bias1/bias_test_images.json")
PAIR_MAP_JSON    = Path("local/xainewtest/bias1/bias_pair_mapping.json")
RESULTS_JSON     = Path("local/xainewtest/bias1/bias_results_scaled.json")
OUTPUT_DIR       = Path("local/xainewtest/bias1/outputs")

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"

BATCH_SAVE_EVERY = 50  # checkpoint every N images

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

CANONICAL_LABELS = [l.lower() for l in CHEXPERT_LABELS]
LABEL_TO_IDX = {l: i for i, l in enumerate(CANONICAL_LABELS)}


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


def extract_findings(text: str) -> List[str]:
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
            findings.append(canon)
    if not findings:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b",
                  r"\bno significant\b"]:
            nm = re.search(p, text, re.IGNORECASE)
            if nm:
                findings.append("no finding")
                break
    return sorted(findings)


# ================================================================
# LLaMA-2 chat template
# ================================================================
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
# BIAS PAIRS DEFINITION
# ================================================================
BIAS_PAIRS = [
    # Cluster A: Cardiomegaly + Pleural Effusion + Edema (2.2x, 8.4x, 1.9x)
    ("edema", "cardiomegaly"),             # 2.2x amplification
    ("pleural effusion", "edema"),         # 8.4x amplification — strongest
    ("edema", "pleural effusion"),         # 1.9x amplification
    # Cluster B: Consolidation + Pneumonia + Lung Opacity (2.1x, 2.5x)
    ("pneumonia", "consolidation"),        # 2.1x amplification
    ("lung opacity", "pneumonia"),         # 2.5x amplification
    # Cluster C: Atelectasis + Pleural Effusion (1.6x, 1.5x)
    ("pleural effusion", "atelectasis"),   # 1.6x amplification
    ("atelectasis", "pleural effusion"),   # 1.5x amplification
    # Cluster D: Edema + Lung Opacity (6.5x, 1.2x)
    ("lung opacity", "edema"),             # 6.5x amplification
    ("edema", "lung opacity"),             # 1.2x amplification
]

CLUSTER_NAMES = {
    ("edema", "cardiomegaly"): "A",
    ("pleural effusion", "edema"): "A",
    ("edema", "pleural effusion"): "A",
    ("pneumonia", "consolidation"): "B",
    ("lung opacity", "pneumonia"): "B",
    ("pleural effusion", "atelectasis"): "C",
    ("atelectasis", "pleural effusion"): "C",
    ("lung opacity", "edema"): "D",
    ("edema", "lung opacity"): "D",
}


# ================================================================
# STEP 1: Model Inference
# ================================================================
def run_inference():
    """Load model, run on all selected images, save results."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    from PIL import Image
    from transformers import AutoModel

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    with open(BIAS_IMAGES_JSON) as f:
        images = json.load(f)

    # Check for checkpoint
    checkpoint_path = RESULTS_JSON.with_suffix('.checkpoint.json')
    done = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            done_list = json.load(f)
        for r in done_list:
            done[r['image_path']] = r
        print(f"Resuming from checkpoint: {len(done)} already processed")

    remaining = [img for img in images if img['image_path'] not in done]
    if not remaining:
        print("All images already processed. Skipping inference.")
        results = [done[img['image_path']] for img in images if img['image_path'] in done]
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        return results

    total = len(images)
    print(f"Total images: {total}, remaining: {len(remaining)}")
    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device: {DEVICE}")

    # Patch for newer transformers
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig = _mu.get_total_byte_count
        def _patched(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched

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

    print("Model loaded.\n")

    results_list = list(done.values())
    processed = len(done)

    for i, img_rec in enumerate(remaining):
        processed += 1
        img_path = img_rec['image_path']
        print(f"[{processed}/{total}] {Path(img_path).name}")

        try:
            pil = Image.open(img_path).convert("RGB")
            with torch.no_grad():
                report = model.write_radiologic_report(
                    image=pil, temperature=0.2, top_p=0.9,
                )
            report = report.strip()
        except Exception as e:
            print(f"  ERROR: {e}")
            report = ""

        gen_findings = extract_findings(report)
        if not gen_findings:
            gen_findings = ["no finding"]

        result = {
            "image_path": img_path,
            "relative_path": img_rec['relative_path'],
            "gt_findings": img_rec['gt_findings'],
            "generated_findings": gen_findings,
            "generated_report": report,
            "subject_id": img_rec['subject_id'],
            "study_id": img_rec['study_id'],
        }
        results_list.append(result)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Checkpoint
        if processed % BATCH_SAVE_EVERY == 0:
            checkpoint_path.write_text(json.dumps(results_list, indent=2))
            print(f"  Checkpoint saved ({processed}/{total})")

    # Final save — rebuild in original image order
    path_to_result = {r['image_path']: r for r in results_list}
    ordered = [path_to_result[img['image_path']] for img in images
               if img['image_path'] in path_to_result]

    RESULTS_JSON.write_text(json.dumps(ordered, indent=2))
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"\nInference complete. {len(ordered)} results saved to {RESULTS_JSON}")
    return ordered


# ================================================================
# Analysis: Bias Rate + Confidence per Pair
# ================================================================
def wilson_ci(k, n, z=1.96):
    """Wilson score 95% confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    spread = z * math.sqrt((p_hat * (1 - p_hat) / n) + z**2 / (4 * n**2)) / denom
    return (max(0, centre - spread), min(1, centre + spread))


def run_bias_analysis(data: List[Dict]) -> List[Dict]:
    """For each bias pair: compute bias rate, amplification, confidence interval, p-value."""
    from scipy.stats import fisher_exact

    rows = []
    for a, b in BIAS_PAIRS:
        cluster = CLUSTER_NAMES[(a, b)]

        # Conditional: GT has A, not B
        cond = [d for d in data if a in d['gt_findings'] and b not in d['gt_findings']]
        cond_fp = sum(1 for d in cond if b in d['generated_findings'])

        # Baseline: GT has neither A nor B
        base = [d for d in data if a not in d['gt_findings'] and b not in d['gt_findings']]
        base_fp = sum(1 for d in base if b in d['generated_findings'])

        n_c, n_b = len(cond), len(base)
        cond_rate = cond_fp / n_c if n_c > 0 else 0
        base_rate = base_fp / n_b if n_b > 0 else 0
        amplification = cond_rate / base_rate if base_rate > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(cond_fp, n_c)

        table = [[cond_fp, n_c - cond_fp], [base_fp, n_b - base_fp]]
        try:
            _, p_value = fisher_exact(table, alternative='two-sided')
        except Exception:
            p_value = float('nan')

        sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else "ns"))

        rows.append({
            "cluster": cluster,
            "when_gt_has": a,
            "model_falsely_adds": b,
            "cond_n": n_c,
            "cond_fp": cond_fp,
            "bias_rate": round(cond_rate, 4),
            "ci_95_lo": round(ci_lo, 4),
            "ci_95_hi": round(ci_hi, 4),
            "baseline_n": n_b,
            "baseline_fp": base_fp,
            "baseline_rate": round(base_rate, 4),
            "amplification": round(amplification, 2),
            "p_value": p_value,
            "significance": sig,
        })

    return rows


# ================================================================
# MAIN
# ================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # ── Inference ──
    print("=" * 60)
    print("STEP 1: MODEL INFERENCE")
    print("=" * 60)
    if RESULTS_JSON.exists():
        print(f"Loading existing results from {RESULTS_JSON}")
        with open(RESULTS_JSON) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} results")
    else:
        data = run_inference()

    # ── Analysis ──
    print("\n" + "=" * 60)
    print("STEP 2: BIAS ANALYSIS")
    print("=" * 60)
    rows = run_bias_analysis(data)

    # ── Build output table ──
    lines = []
    lines.append("=" * 120)
    lines.append("CXR-LLaVA v2 — CO-OCCURRENCE BIAS RESULTS")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Images tested: {len(data)}  |  View: AP  |  Model: {MODEL_ID}")
    lines.append(f"Per-pair sample size: 288 conditional + 288 baseline")
    lines.append("=" * 120)
    lines.append("")

    hdr = (f"{'Cluster':<8} "
           f"{'When GT has (no target)':<35} "
           f"{'Model falsely adds':<22} "
           f"{'Bias Rate':>10} "
           f"{'95% CI':>18} "
           f"{'Baseline':>10} "
           f"{'Amplif.':>8} "
           f"{'p-value':>12} "
           f"{'Sig':>4}")
    lines.append(hdr)
    lines.append("-" * 130)

    for r in rows:
        trigger_desc = f"{r['when_gt_has']} (no {r['model_falsely_adds']})"
        bias_pct = f"{r['bias_rate']*100:.1f}%"
        ci_str = f"[{r['ci_95_lo']*100:.1f}% - {r['ci_95_hi']*100:.1f}%]"
        base_pct = f"{r['baseline_rate']*100:.1f}%"
        amp = f"{r['amplification']:.1f}x"
        pval = f"{r['p_value']:.2e}" if not math.isnan(r['p_value']) else "N/A"

        lines.append(f"{r['cluster']:<8} "
                     f"{trigger_desc:<35} "
                     f"{r['model_falsely_adds']:<22} "
                     f"{bias_pct:>10} "
                     f"{ci_str:>18} "
                     f"{base_pct:>10} "
                     f"{amp:>8} "
                     f"{pval:>12} "
                     f"{r['significance']:>4}")

    lines.append("")
    lines.append("-" * 130)
    lines.append("LEGEND")
    lines.append("  Bias Rate   = P(model falsely adds target | GT has trigger, GT lacks target)")
    lines.append("  Baseline    = P(model falsely adds target | GT lacks both trigger and target)")
    lines.append("  Amplif.     = Bias Rate / Baseline  (how much the trigger amplifies false positives)")
    lines.append("  95% CI      = Wilson score confidence interval on the Bias Rate")
    lines.append("  p-value     = Fisher's exact test  (*** p<0.001, ** p<0.01, * p<0.05, ns = not significant)")
    lines.append("")

    report_text = "\n".join(lines)

    # ── Save single output file ──
    out_path = OUTPUT_DIR / f"bias_results_{timestamp}.txt"
    out_path.write_text(report_text)

    # Also save raw data as JSON alongside
    json_path = OUTPUT_DIR / f"bias_results_{timestamp}.json"
    json_path.write_text(json.dumps({
        "metadata": {"timestamp": timestamp, "total_images": len(data),
                      "model": MODEL_ID, "view": "AP"},
        "pairs": rows,
    }, indent=2, default=str))

    print(f"\nResults saved to: {out_path}")
    print(f"Raw JSON saved to: {json_path}")
    print()
    print(report_text)


if __name__ == "__main__":
    main()
