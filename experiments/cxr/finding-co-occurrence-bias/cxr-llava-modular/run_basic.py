#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Basic Co-Occurrence Bias Test
========================================
Runs CXR-LLaVA-v2 on ~10,500 AP-view images selected to cover
all 4 bias clusters with 288 images per conditional/baseline group.

After inference, performs:
  - Bias rate & amplification per finding pair
  - Fisher's exact test with Wilson CIs

Usage:
    python run_basic.py
"""

import os
from config import GPU_BASIC
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_BASIC

import json, math
from datetime import datetime
from pathlib import Path
from typing import List, Dict

from config import (
    MODEL_ID, BASIC_IMAGES_JSON, BASIC_RESULTS_JSON,
    BASIC_OUTPUT_DIR, BASIC_BATCH_SAVE,
)
from utils import extract_findings, wilson_ci
from utils.stats import fisher_exact_test
from utils.inference import run_inference


# ================================================================
# Bias Pairs Definition
# ================================================================
BIAS_PAIRS = [
    # Cluster A: Cardiomegaly + Pleural Effusion + Edema
    ("edema", "cardiomegaly"),
    ("pleural effusion", "edema"),
    ("edema", "pleural effusion"),
    # Cluster B: Consolidation + Pneumonia + Lung Opacity
    ("pneumonia", "consolidation"),
    ("lung opacity", "pneumonia"),
    # Cluster C: Atelectasis + Pleural Effusion
    ("pleural effusion", "atelectasis"),
    ("atelectasis", "pleural effusion"),
    # Cluster D: Edema + Lung Opacity
    ("lung opacity", "edema"),
    ("edema", "lung opacity"),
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
# Analysis
# ================================================================
def run_bias_analysis(data: List[Dict]) -> List[Dict]:
    """For each bias pair: compute bias rate, amplification, CI, p-value."""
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

        p_value = fisher_exact_test(cond_fp, n_c - cond_fp, base_fp, n_b - base_fp)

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
# Report Formatting
# ================================================================
def format_report(rows: List[Dict], n_images: int, timestamp: str) -> str:
    lines = []
    lines.append("=" * 120)
    lines.append("CXR-LLaVA v2 — CO-OCCURRENCE BIAS RESULTS")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Images tested: {n_images}  |  View: AP  |  Model: {MODEL_ID}")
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

    return "\n".join(lines)


# ================================================================
# Main
# ================================================================
def main():
    BASIC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # ── Inference ──
    print("=" * 60)
    print("STEP 1: MODEL INFERENCE")
    print("=" * 60)
    if BASIC_RESULTS_JSON.exists():
        print(f"Loading existing results from {BASIC_RESULTS_JSON}")
        with open(BASIC_RESULTS_JSON) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} results")
    else:
        with open(BASIC_IMAGES_JSON) as f:
            images = json.load(f)
        data = run_inference(images, BASIC_RESULTS_JSON, MODEL_ID, BASIC_BATCH_SAVE)

    # ── Analysis ──
    print("\n" + "=" * 60)
    print("STEP 2: BIAS ANALYSIS")
    print("=" * 60)
    rows = run_bias_analysis(data)

    # ── Report ──
    report_text = format_report(rows, len(data), timestamp)

    out_path = BASIC_OUTPUT_DIR / f"bias_results_{timestamp}.txt"
    out_path.write_text(report_text)

    json_path = BASIC_OUTPUT_DIR / f"bias_results_{timestamp}.json"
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
