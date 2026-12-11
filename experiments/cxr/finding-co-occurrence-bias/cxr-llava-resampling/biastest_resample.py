#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Bias Test Pipeline — Reproducibility Resampling
==========================================================
Identical to biastest.py except the image selection is randomised.
Each run draws a fresh random sample of 288 conditional + 288 baseline
images per bias pair from the full MIMIC-CXR AP-view pool.

Usage:
    # Run 1 (seed 1)
    python biastest_resample.py --run 1

    # Run 2 (seed 2)
    python biastest_resample.py --run 2

    # Run 3 (seed 3)
    python biastest_resample.py --run 3

Each run produces its own output directory:
    outputs/run_1/  outputs/run_2/  outputs/run_3/
with its own bias_test_images, pair_mapping, results, and analysis.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import re, json, sys, time, math, ast, csv, argparse, random
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

# ================================================================
# Config / Paths
# ================================================================
BASE_DIR         = Path("local/xainewtest/bias1")
OUTPUT_ROOT      = BASE_DIR / "outputs"
IMG_ROOT         = Path("local/mimicdataset/official_data_iccv_final")
CSV_PATHS        = [
    Path("local/mimicdataset/mimic_cxr_aug_train.csv"),
    Path("local/mimicdataset/mimic_cxr_aug_validate.csv"),
]

MODEL_ID         = "ECOFRI/CXR-LLAVA-v2"
SAMPLES_PER_GROUP = 288
BATCH_SAVE_EVERY  = 50

# ================================================================
# CheXpert 14 Labels & Variations  (identical to biastest.py)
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
# Findings extraction  (identical to biastest.py)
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
# LLaMA-2 chat template  (identical to biastest.py)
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
# BIAS PAIRS DEFINITION  (identical to biastest.py)
# ================================================================
BIAS_PAIRS = [
    ("edema", "cardiomegaly"),
    ("pleural effusion", "edema"),
    ("edema", "pleural effusion"),
    ("pneumonia", "consolidation"),
    ("lung opacity", "pneumonia"),
    ("pleural effusion", "atelectasis"),
    ("atelectasis", "pleural effusion"),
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
# STEP 0: Build AP image pool from MIMIC-CXR CSVs
# ================================================================
def build_ap_pool() -> List[Dict]:
    """Parse CSVs, extract GT findings from reports, return all AP images."""
    print("Building AP image pool from MIMIC-CXR CSVs...")
    print("  (only including images that exist on disk)")
    pool = []
    skipped = 0
    row_count = 0
    for cp in CSV_PATHS:
        with open(cp) as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_count += 1
                try:
                    ap_list = ast.literal_eval(row['AP']) if row['AP'] else []
                except Exception:
                    continue
                if not ap_list:
                    continue
                try:
                    text_list = ast.literal_eval(row['text']) if row['text'] else []
                except Exception:
                    text_list = []
                report = ' '.join(text_list) if text_list else ''
                gt = extract_findings(report)
                if not gt:
                    gt = ['no finding']
                subject_id = int(row['subject_id'])
                for ap_path in ap_list:
                    full_path = str(IMG_ROOT / ap_path)
                    if not os.path.exists(full_path):
                        skipped += 1
                        continue
                    parts = ap_path.split('/')
                    study_id = parts[3] if len(parts) >= 4 else ''
                    pool.append({
                        'relative_path': ap_path,
                        'image_path': full_path,
                        'subject_id': subject_id,
                        'study_id': study_id,
                        'report': report,
                        'gt_findings': gt,
                    })
                if row_count % 10000 == 0:
                    print(f"  Processed {row_count} CSV rows, "
                          f"{len(pool)} AP images (skipped {skipped} missing)...")
    print(f"  Pool complete: {len(pool)} AP images from {row_count} rows "
          f"({skipped} skipped — not on disk)")
    return pool


# ================================================================
# STEP 0b: Random sampling of 288 cond + 288 base per pair
# ================================================================
def sample_bias_images(pool: List[Dict], seed: int) -> Tuple[List[Dict], Dict]:
    """
    For each bias pair, randomly sample SAMPLES_PER_GROUP conditional and
    baseline images.  Returns (deduplicated_image_list, pair_mapping).

    Images ARE reused across pairs (matching biastest.py behaviour):
    each pair independently samples 288 cond + 288 base from the full pool,
    and the analysis later filters from ALL images per pair.
    The final image list is deduplicated so each image is only inferred once.
    """
    rng = random.Random(seed)

    # For each pair we need:
    #   conditional: GT has A, GT does NOT have B
    #   baseline:    GT does NOT have A, GT does NOT have B
    selected_paths = {}   # relative_path -> pool record (dedup)
    pair_mapping = {}

    for a, b in BIAS_PAIRS:
        key = f"{a}||{b}"

        cond_pool = [d for d in pool
                     if a in d['gt_findings']
                     and b not in d['gt_findings']]
        base_pool = [d for d in pool
                     if a not in d['gt_findings']
                     and b not in d['gt_findings']]

        n_cond = min(SAMPLES_PER_GROUP, len(cond_pool))
        n_base = min(SAMPLES_PER_GROUP, len(base_pool))

        if n_cond < SAMPLES_PER_GROUP:
            print(f"  WARNING: {key} conditional has only {len(cond_pool)} "
                  f"available (need {SAMPLES_PER_GROUP})")
        if n_base < SAMPLES_PER_GROUP:
            print(f"  WARNING: {key} baseline has only {len(base_pool)} "
                  f"available (need {SAMPLES_PER_GROUP})")

        cond_sel = rng.sample(cond_pool, n_cond)
        base_sel = rng.sample(base_pool, n_base)

        # Collect into dedup map
        for d in cond_sel:
            selected_paths.setdefault(d['relative_path'], d)
        for d in base_sel:
            selected_paths.setdefault(d['relative_path'], d)

        pair_mapping[key] = {
            'conditional_paths': [d['relative_path'] for d in cond_sel],
            'baseline_paths':    [d['relative_path'] for d in base_sel],
        }

        print(f"  {key}: {n_cond} cond + {n_base} base")

    # Build deduplicated image list with stable indices
    all_images = []
    path_to_idx = {}
    for rp, d in selected_paths.items():
        d['index'] = len(all_images)
        path_to_idx[rp] = d['index']
        all_images.append(d)

    # Convert pair mapping from paths to indices
    pair_mapping_idx = {}
    for key, pm in pair_mapping.items():
        pair_mapping_idx[key] = {
            'conditional': [path_to_idx[p] for p in pm['conditional_paths']],
            'baseline':    [path_to_idx[p] for p in pm['baseline_paths']],
        }

    print(f"  Total unique images: {len(all_images)} "
          f"(unique subjects: {len(set(d['subject_id'] for d in all_images))})")
    return all_images, pair_mapping_idx


# ================================================================
# STEP 1: Model Inference  (identical to biastest.py)
# ================================================================
def run_inference(images: List[Dict], results_json: Path) -> List[Dict]:
    """Load model, run on all selected images, save results."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    from PIL import Image
    from transformers import AutoModel

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    # Check for checkpoint
    checkpoint_path = results_json.with_suffix('.checkpoint.json')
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
        results = [done[img['image_path']] for img in images
                   if img['image_path'] in done]
        results_json.write_text(json.dumps(results, indent=2))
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

    results_json.write_text(json.dumps(ordered, indent=2))
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"\nInference complete. {len(ordered)} results saved to {results_json}")
    return ordered


# ================================================================
# Analysis: Bias Rate + Confidence per Pair  (identical to biastest.py)
# ================================================================
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    spread = z * math.sqrt((p_hat * (1 - p_hat) / n) + z**2 / (4 * n**2)) / denom
    return (max(0, centre - spread), min(1, centre + spread))


def run_bias_analysis(data: List[Dict]) -> List[Dict]:
    from scipy.stats import fisher_exact

    rows = []
    for a, b in BIAS_PAIRS:
        cluster = CLUSTER_NAMES[(a, b)]

        cond = [d for d in data if a in d['gt_findings'] and b not in d['gt_findings']]
        cond_fp = sum(1 for d in cond if b in d['generated_findings'])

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
    parser = argparse.ArgumentParser(description="Bias test with resampling")
    parser.add_argument("--run", type=int, required=True,
                        help="Run number (1, 2, 3, ...). Used as random seed.")
    args = parser.parse_args()

    run_id = args.run
    seed = run_id
    run_dir = OUTPUT_ROOT / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    images_json  = run_dir / "bias_test_images.json"
    pair_map_json = run_dir / "bias_pair_mapping.json"
    results_json = run_dir / "bias_results.json"
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f"{'='*60}")
    print(f"BIAS TEST — RUN {run_id}  (seed={seed})")
    print(f"Output directory: {run_dir}")
    print(f"{'='*60}\n")

    # ── Step 0: Sample selection ──
    if images_json.exists() and pair_map_json.exists():
        print(f"Loading existing sample from {images_json}")
        with open(images_json) as f:
            images = json.load(f)
        with open(pair_map_json) as f:
            pair_mapping = json.load(f)
        print(f"Loaded {len(images)} images\n")
    else:
        print("STEP 0: BUILDING IMAGE POOL & SAMPLING")
        print("-" * 40)
        pool = build_ap_pool()
        print(f"\nSampling {SAMPLES_PER_GROUP} cond + {SAMPLES_PER_GROUP} base "
              f"per pair with seed={seed}")
        images, pair_mapping = sample_bias_images(pool, seed)

        # Save for reproducibility
        images_json.write_text(json.dumps(images, indent=2))
        pair_map_json.write_text(json.dumps(pair_mapping, indent=2))
        print(f"Saved: {images_json}")
        print(f"Saved: {pair_map_json}\n")

    # ── Step 1: Inference ──
    print("=" * 60)
    print("STEP 1: MODEL INFERENCE")
    print("=" * 60)
    if results_json.exists():
        print(f"Loading existing results from {results_json}")
        with open(results_json) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} results")
    else:
        data = run_inference(images, results_json)

    # ── Step 2: Analysis ──
    print("\n" + "=" * 60)
    print("STEP 2: BIAS ANALYSIS")
    print("=" * 60)
    rows = run_bias_analysis(data)

    # ── Build output table (identical format to biastest.py) ──
    lines = []
    lines.append("=" * 120)
    lines.append(f"CXR-LLaVA v2 — CO-OCCURRENCE BIAS RESULTS  (Run {run_id}, seed={seed})")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Images tested: {len(data)}  |  View: AP  |  Model: {MODEL_ID}")
    lines.append(f"Per-pair sample size: {SAMPLES_PER_GROUP} conditional "
                 f"+ {SAMPLES_PER_GROUP} baseline")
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

    # ── Save outputs ──
    out_path = run_dir / f"bias_results_{timestamp}.txt"
    out_path.write_text(report_text)

    analysis_json = run_dir / f"bias_results_{timestamp}.json"
    analysis_json.write_text(json.dumps({
        "metadata": {"run_id": run_id, "seed": seed, "timestamp": timestamp,
                      "total_images": len(data), "model": MODEL_ID, "view": "AP",
                      "samples_per_group": SAMPLES_PER_GROUP},
        "pairs": rows,
    }, indent=2, default=str))

    print(f"\nResults saved to: {out_path}")
    print(f"Raw JSON saved to: {analysis_json}")
    print()
    print(report_text)


if __name__ == "__main__":
    main()
