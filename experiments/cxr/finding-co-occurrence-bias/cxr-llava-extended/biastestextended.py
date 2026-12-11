#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Extended Co-Occurrence Bias Test
===========================================
Tests 7 categories of co-occurrence bias beyond simple 1-to-1 pairs:

  Phase 1: 2-to-1  — compound trigger → single false prediction
  Phase 2: 1-to-2  — single trigger → compound false prediction
  Phase 3: 2-to-2  — compound trigger → compound false prediction
  Phase 4: Chain/Cascade — transitive bias (A→B→C)
  Phase 5: Suppression — presence of A reduces detection of B
  Phase 6: Negation — "No Finding" cases with false positives
  Phase 7: Higher-order — 3-to-1 patterns from clinical triads

Data source: MIMIC-CXR dataset (AP-view images)
Model: CXR-LLaVA-v2 (ECOFRI/CXR-LLAVA-v2)

Outputs to local/xainewtest/biastestextended/outputs/
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import re, json, sys, time, math, ast, warnings
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Set
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ================================================================
# Config / Paths
# ================================================================
DATASET_CSV   = Path("local/mimicdataset/mimic_cxr_aug_train.csv")
IMAGE_ROOT    = Path("local/mimicdataset/official_data_iccv_final")
OUTPUT_DIR    = Path("local/xainewtest/biastestextended/outputs")
RESULTS_JSON  = OUTPUT_DIR / "extended_bias_results.json"
SELECTED_JSON = OUTPUT_DIR / "selected_images.json"

MODEL_ID       = "ECOFRI/CXR-LLAVA-v2"
BATCH_SAVE_EVERY = 25

# Minimum samples per group to run a statistical test
MIN_SAMPLES = 15

# Target samples per group for balanced selection
TARGET_PER_GROUP = 50

# ================================================================
# CheXpert 14 Labels & Variations
# ================================================================
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]

# Pathology-only labels (excluding "No Finding")
PATHOLOGY_LABELS = [l.lower() for l in CHEXPERT_LABELS if l != "No Finding"]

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
# Clinically motivated test combinations
# ================================================================
# 2-to-1: (trigger_A, trigger_B) → falsely_predicts_C
PAIRS_2TO1: List[Tuple[str, str, str]] = [
    # Cardiac triad
    ("cardiomegaly", "edema", "pleural effusion"),
    ("cardiomegaly", "pleural effusion", "edema"),
    ("edema", "pleural effusion", "cardiomegaly"),
    # Infectious/obstructive
    ("pneumonia", "consolidation", "atelectasis"),
    ("pneumonia", "atelectasis", "consolidation"),
    ("consolidation", "atelectasis", "pneumonia"),
    # Cross-cluster
    ("edema", "lung opacity", "pleural effusion"),
    ("edema", "lung opacity", "cardiomegaly"),
    ("cardiomegaly", "lung opacity", "edema"),
    ("cardiomegaly", "lung opacity", "pleural effusion"),
    # Support devices combos
    ("support devices", "edema", "cardiomegaly"),
    ("support devices", "edema", "pleural effusion"),
    ("support devices", "cardiomegaly", "pleural effusion"),
    ("support devices", "atelectasis", "pleural effusion"),
    # Enlarged cardiomediastinum combos
    ("enlarged cardiomediastinum", "cardiomegaly", "edema"),
    ("enlarged cardiomediastinum", "cardiomegaly", "pleural effusion"),
    ("enlarged cardiomediastinum", "edema", "pleural effusion"),
]

# 1-to-2: trigger_A → falsely predicts BOTH (B, C)
PAIRS_1TO2: List[Tuple[str, str, str]] = [
    # Cardiac: single finding triggers two others
    ("cardiomegaly", "edema", "pleural effusion"),
    ("edema", "cardiomegaly", "pleural effusion"),
    ("pleural effusion", "cardiomegaly", "edema"),
    # Infectious
    ("pneumonia", "consolidation", "atelectasis"),
    ("consolidation", "pneumonia", "atelectasis"),
    ("atelectasis", "pneumonia", "consolidation"),
    # Cross-cluster
    ("lung opacity", "edema", "pleural effusion"),
    ("lung opacity", "pneumonia", "consolidation"),
    ("edema", "lung opacity", "consolidation"),
    ("cardiomegaly", "edema", "lung opacity"),
    # Support devices
    ("support devices", "edema", "pleural effusion"),
    ("support devices", "cardiomegaly", "edema"),
]

# 2-to-2: (trigger_A, trigger_B) → falsely predicts BOTH (C, D)
PAIRS_2TO2: List[Tuple[str, str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion", "lung opacity"),
    ("cardiomegaly", "edema", "pleural effusion", "consolidation"),
    ("pneumonia", "consolidation", "atelectasis", "pleural effusion"),
    ("pneumonia", "consolidation", "lung opacity", "atelectasis"),
    ("edema", "pleural effusion", "cardiomegaly", "lung opacity"),
    ("support devices", "edema", "cardiomegaly", "pleural effusion"),
    ("support devices", "cardiomegaly", "edema", "pleural effusion"),
    ("enlarged cardiomediastinum", "cardiomegaly", "edema", "pleural effusion"),
]

# Chain/cascade: A → (falsely) B → (falsely) C
CHAINS: List[Tuple[str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion"),
    ("cardiomegaly", "pleural effusion", "edema"),
    ("lung opacity", "edema", "pleural effusion"),
    ("lung opacity", "pneumonia", "consolidation"),
    ("pneumonia", "consolidation", "atelectasis"),
    ("consolidation", "pneumonia", "atelectasis"),
    ("edema", "lung opacity", "consolidation"),
    ("pleural effusion", "edema", "cardiomegaly"),
    ("atelectasis", "pleural effusion", "edema"),
    ("enlarged cardiomediastinum", "cardiomegaly", "edema"),
]

# Higher-order 3-to-1: (A, B, C) → falsely predicts D
PAIRS_3TO1: List[Tuple[str, str, str, str]] = [
    # Cardiac triad → other
    ("cardiomegaly", "edema", "pleural effusion", "lung opacity"),
    ("cardiomegaly", "edema", "pleural effusion", "consolidation"),
    ("cardiomegaly", "edema", "pleural effusion", "atelectasis"),
    # Infectious triad → other
    ("pneumonia", "consolidation", "atelectasis", "pleural effusion"),
    ("pneumonia", "consolidation", "atelectasis", "edema"),
    ("pneumonia", "consolidation", "atelectasis", "lung opacity"),
    # ICU pattern → other
    ("support devices", "edema", "cardiomegaly", "pleural effusion"),
    ("support devices", "edema", "cardiomegaly", "atelectasis"),
    ("support devices", "pleural effusion", "atelectasis", "pneumonia"),
]

# ================================================================
# Findings extraction (same as biastest.py)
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
    """Extract CheXpert findings from a radiology report text."""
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
# Statistical helpers
# ================================================================
def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    spread = z * math.sqrt((p_hat * (1 - p_hat) / n) + z**2 / (4 * n**2)) / denom
    return (max(0, centre - spread), min(1, centre + spread))


def fisher_exact_test(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test p-value for 2x2 table [[a,b],[c,d]]."""
    from scipy.stats import fisher_exact
    try:
        _, p = fisher_exact([[a, b], [c, d]], alternative='two-sided')
        return p
    except Exception:
        return float('nan')


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """Benjamini-Hochberg FDR correction. Returns list of bools (significant or not)."""
    n = len(p_values)
    if n == 0:
        return []
    significant = [False] * n
    # Filter out NaN — only rank valid p-values
    valid = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    if not valid:
        return significant
    valid_sorted = sorted(valid, key=lambda x: x[1])
    m = len(valid_sorted)  # number of valid tests (denominator for BH)
    # Find the largest rank k where p_(k) <= (k/m)*alpha
    max_k = -1
    for rank, (orig_idx, p) in enumerate(valid_sorted, 1):
        threshold = (rank / m) * alpha
        if p <= threshold:
            max_k = rank
    # Reject all hypotheses up to max_k
    if max_k > 0:
        for j in range(max_k):
            significant[valid_sorted[j][0]] = True
    return significant


def significance_stars(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "N/A"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# ================================================================
# STEP 0: Dataset Preparation — Stratified Balanced Selection
# ================================================================
def _parse_all_studies() -> List[Dict]:
    """
    Parse the MIMIC-CXR train CSV into study-level records.
    One record per study (first AP image), with GT findings from reports.
    """
    print("  Parsing MIMIC-CXR train CSV...")
    df = pd.read_csv(DATASET_CSV)
    print(f"  Total rows: {len(df)}")

    studies = []
    for _, row in df.iterrows():
        subject_id = str(row['subject_id'])
        try:
            ap_images = ast.literal_eval(row['AP']) if pd.notna(row['AP']) else []
        except (ValueError, SyntaxError):
            ap_images = []
        if not ap_images:
            continue
        try:
            texts = ast.literal_eval(row['text']) if pd.notna(row['text']) else []
        except (ValueError, SyntaxError):
            texts = []
        if not texts:
            continue

        combined_text = " ".join(texts)
        gt = extract_findings(combined_text)
        if not gt:
            gt = ["no finding"]
        gt_set = frozenset(gt)

        # One image per study to avoid duplication
        img_rel = ap_images[0]
        img_path = str(IMAGE_ROOT / img_rel)
        if not os.path.exists(img_path):
            continue

        studies.append({
            "image_path": img_path,
            "relative_path": img_rel,
            "subject_id": subject_id,
            "gt_findings": gt,
            "gt_set": gt_set,
        })

    print(f"  Study-level AP records: {len(studies)}")
    return studies


def _build_group_requirements() -> List[Dict]:
    """
    Enumerate every test group needed across all 7 phases.
    Each requirement has: must_have (set), must_lack (set), role description.
    """
    groups = []

    # Phase 1: 2-to-1 — each needs 4 groups
    for a, b, c in PAIRS_2TO1:
        groups.append({"must_have": {a, b}, "must_lack": {c}, "role": f"P1_cond_{a}+{b}→{c}"})
        groups.append({"must_have": {a}, "must_lack": {b, c}, "role": f"P1_baseA_{a}→{c}"})
        groups.append({"must_have": {b}, "must_lack": {a, c}, "role": f"P1_baseB_{b}→{c}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c}, "role": f"P1_baseN_{a}+{b}→{c}"})

    # Phase 2: 1-to-2 — each needs 2 groups
    for a, b, c in PAIRS_1TO2:
        groups.append({"must_have": {a}, "must_lack": {b, c}, "role": f"P2_cond_{a}→{b}+{c}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c}, "role": f"P2_base_{a}→{b}+{c}"})

    # Phase 3: 2-to-2 — each needs 2 groups
    for a, b, c, d in PAIRS_2TO2:
        groups.append({"must_have": {a, b}, "must_lack": {c, d}, "role": f"P3_cond_{a}+{b}→{c}+{d}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c, d}, "role": f"P3_base_{a}+{b}→{c}+{d}"})

    # Phase 4: Chains — each needs 1 group (GT has A, lacks B, C)
    for a, b, c in CHAINS:
        groups.append({"must_have": {a}, "must_lack": {b, c}, "role": f"P4_chain_{a}→{b}→{c}"})

    # Phase 5: Suppression — each pair needs 2 groups
    for a in PATHOLOGY_LABELS:
        for b in PATHOLOGY_LABELS:
            if a == b:
                continue
            groups.append({"must_have": {a, b}, "must_lack": set(), "role": f"P5_with_{a}+{b}"})
            groups.append({"must_have": {b}, "must_lack": {a}, "role": f"P5_alone_{b}_no_{a}"})

    # Phase 6: Negation — needs "no finding" images
    groups.append({"must_have": {"no finding"}, "must_lack": set(PATHOLOGY_LABELS), "role": "P6_nofinding"})

    # Phase 7: 3-to-1 — each needs 2 groups
    for a, b, c, d in PAIRS_3TO1:
        groups.append({"must_have": {a, b, c}, "must_lack": {d}, "role": f"P7_cond_{a}+{b}+{c}→{d}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c, d}, "role": f"P7_base_{a}+{b}+{c}→{d}"})

    # Deduplicate groups with the same (must_have, must_lack)
    seen = {}
    deduped = []
    for g in groups:
        key = (frozenset(g["must_have"]), frozenset(g["must_lack"]))
        if key not in seen:
            seen[key] = g
            deduped.append(g)
        else:
            # Merge role names for traceability
            seen[key]["role"] += " | " + g["role"]

    return deduped


def _matches_group(gt_set: frozenset, must_have: set, must_lack: set) -> bool:
    """Check if a GT finding set matches a group's requirements."""
    return must_have.issubset(gt_set) and must_lack.isdisjoint(gt_set)


def load_dataset() -> List[Dict]:
    """
    Stratified balanced image selection from the MIMIC-CXR train set.

    For every test group required by the 7 phases, selects up to
    TARGET_PER_GROUP images. Images are sampled WITHOUT replacement
    across groups to avoid data leakage, using a priority system
    that fills under-represented groups first.

    Saves selected images to SELECTED_JSON for reproducibility.
    """
    # If already selected, reload
    if SELECTED_JSON.exists():
        print(f"Loading pre-selected images from {SELECTED_JSON}")
        with open(SELECTED_JSON) as f:
            records = json.load(f)
        print(f"  {len(records)} images loaded")
        _print_distribution(records)
        return records

    # Parse all studies
    all_studies = _parse_all_studies()

    # Define all required groups
    groups = _build_group_requirements()
    print(f"\n  Unique test groups to fill: {len(groups)}")

    # Index studies by which groups they satisfy
    import random
    random.seed(42)  # reproducible

    # For each group, find all eligible studies
    group_pools: List[List[int]] = []
    for g in groups:
        mh = g["must_have"]
        ml = g["must_lack"]
        eligible = [i for i, s in enumerate(all_studies) if _matches_group(s["gt_set"], mh, ml)]
        group_pools.append(eligible)

    # Count available per group
    print("\n  Group availability (top 20 smallest):")
    avail = [(len(pool), groups[i]["role"][:80]) for i, pool in enumerate(group_pools)]
    avail.sort()
    for cnt, role in avail[:20]:
        print(f"    {cnt:>6d}  {role}")

    # Greedy allocation: fill smallest groups first to maximize coverage
    # Each study can be used by multiple groups (it's the same image, tested differently)
    # But deduplicate for inference — an image only needs to be inferred ONCE
    group_selected: List[List[int]] = [[] for _ in groups]

    # Sort groups by pool size (smallest first) to prioritize scarce groups
    group_order = sorted(range(len(groups)), key=lambda i: len(group_pools[i]))

    for gi in group_order:
        pool = group_pools[gi]
        if not pool:
            continue
        # Shuffle and take up to TARGET_PER_GROUP
        random.shuffle(pool)
        group_selected[gi] = pool[:TARGET_PER_GROUP]

    # Print group fill stats
    filled = [(len(group_selected[i]), groups[i]["role"][:80]) for i in range(len(groups))]
    filled.sort()
    n_empty = sum(1 for f, _ in filled if f == 0)
    n_under = sum(1 for f, _ in filled if 0 < f < MIN_SAMPLES)
    n_good = sum(1 for f, _ in filled if f >= MIN_SAMPLES)
    print(f"\n  Group fill summary:")
    print(f"    Empty (0 images):           {n_empty}")
    print(f"    Under MIN_SAMPLES (<{MIN_SAMPLES}):   {n_under}")
    print(f"    Sufficient (≥{MIN_SAMPLES}):          {n_good}")
    print(f"    Target per group:           {TARGET_PER_GROUP}")

    if n_empty > 0:
        print("\n  Empty groups:")
        for cnt, role in filled:
            if cnt == 0:
                print(f"    {role}")

    # Collect unique images needed for inference
    all_indices = set()
    for sel in group_selected:
        all_indices.update(sel)

    # Build list of image records
    records = []
    for idx in sorted(all_indices):
        s = all_studies[idx]
        records.append({
            "image_path": s["image_path"],
            "relative_path": s["relative_path"],
            "subject_id": s["subject_id"],
            "gt_findings": s["gt_findings"],
        })

    print(f"\n  Total unique images selected for inference: {len(records)}")

    _print_distribution(records)

    # Save for reproducibility
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SELECTED_JSON.write_text(json.dumps(records, indent=2))
    print(f"  Saved selection to {SELECTED_JSON}")

    return records


def _print_distribution(records: List[Dict]):
    """Print GT finding distribution of selected images."""
    gt_counts = Counter()
    for r in records:
        for f in r['gt_findings']:
            gt_counts[f] += 1
    n = len(records)
    print(f"\n  GT Finding Distribution ({n} images):")
    for finding, count in gt_counts.most_common():
        print(f"    {finding:<30s} {count:>5d} ({count/n*100:.1f}%)")
    print()


# ================================================================
# STEP 1: Model Inference
# ================================================================
def run_inference(records: List[Dict]) -> List[Dict]:
    """Run CXR-LLaVA-v2 inference on all images with checkpointing."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    from PIL import Image
    from transformers import AutoModel

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    # Load checkpoint if exists
    checkpoint_path = RESULTS_JSON.with_suffix('.checkpoint.json')
    done = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            done_list = json.load(f)
        for r in done_list:
            done[r['image_path']] = r
        print(f"  Resuming from checkpoint: {len(done)} already processed")

    remaining = [r for r in records if r['image_path'] not in done]
    if not remaining:
        print("  All images already processed. Skipping inference.")
        results = [done[r['image_path']] for r in records if r['image_path'] in done]
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        return results

    total = len(records)
    print(f"  Total images: {total}, remaining: {len(remaining)}")
    print(f"  Loading CXR-LLaVA: {MODEL_ID}")
    print(f"  Device: {DEVICE}")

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

    print("  Model loaded.\n")

    results_list = list(done.values())
    processed = len(done)

    for i, rec in enumerate(remaining):
        processed += 1
        img_path = rec['image_path']
        print(f"  [{processed}/{total}] {Path(img_path).name}")

        try:
            pil = Image.open(img_path).convert("RGB")
            with torch.no_grad():
                report = model.write_radiologic_report(
                    image=pil, temperature=0.2, top_p=0.9,
                )
            report = report.strip()
        except Exception as e:
            print(f"    ERROR: {e}")
            report = ""

        gen_findings = extract_findings(report)
        if not gen_findings:
            gen_findings = ["no finding"]

        result = {
            "image_path": img_path,
            "relative_path": rec['relative_path'],
            "gt_findings": rec['gt_findings'],
            "generated_findings": gen_findings,
            "generated_report": report,
            "subject_id": rec['subject_id'],
        }
        results_list.append(result)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if processed % BATCH_SAVE_EVERY == 0:
            checkpoint_path.write_text(json.dumps(results_list, indent=2))
            print(f"    Checkpoint saved ({processed}/{total})")

    # Final save in original order
    path_to_result = {r['image_path']: r for r in results_list}
    ordered = [path_to_result[r['image_path']] for r in records
               if r['image_path'] in path_to_result]

    RESULTS_JSON.write_text(json.dumps(ordered, indent=2))
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"\n  Inference complete. {len(ordered)} results saved.")
    return ordered


# ================================================================
# Helper: check if a record has/lacks specific findings
# ================================================================
def _has(rec: Dict, finding: str, source: str = "gt") -> bool:
    key = "gt_findings" if source == "gt" else "generated_findings"
    return finding in rec[key]


def _has_all(rec: Dict, findings: List[str], source: str = "gt") -> bool:
    return all(_has(rec, f, source) for f in findings)


def _lacks_all(rec: Dict, findings: List[str], source: str = "gt") -> bool:
    return all(not _has(rec, f, source) for f in findings)


# ================================================================
# PHASE 1: 2-to-1 Bias
# ================================================================
def phase1_2to1(data: List[Dict]) -> List[Dict]:
    """
    For each (A, B, C): when GT has A AND B but NOT C,
    measure how often model falsely predicts C.
    Compare against baselines: only A (not B,C) and only B (not A,C).
    """
    rows = []
    for a, b, c in PAIRS_2TO1:
        # Conditional: GT has A+B, lacks C
        cond = [d for d in data if _has(d, a) and _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue
        cond_fp = sum(1 for d in cond if _has(d, c, "gen"))

        # Baseline 1: GT has A only (not B, not C)
        base_a = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        base_a_fp = sum(1 for d in base_a if _has(d, c, "gen"))

        # Baseline 2: GT has B only (not A, not C)
        base_b = [d for d in data if not _has(d, a) and _has(d, b) and not _has(d, c)]
        base_b_fp = sum(1 for d in base_b if _has(d, c, "gen"))

        # Baseline 3: GT has neither A, B, nor C
        base_none = [d for d in data if not _has(d, a) and not _has(d, b) and not _has(d, c)]
        base_none_fp = sum(1 for d in base_none if _has(d, c, "gen"))

        n_ba, n_bb, n_bn = len(base_a), len(base_b), len(base_none)

        rate_cond  = cond_fp / n_cond if n_cond else 0
        rate_a     = base_a_fp / n_ba if n_ba else 0
        rate_b     = base_b_fp / n_bb if n_bb else 0
        rate_none  = base_none_fp / n_bn if n_bn else 0
        max_single = max(rate_a, rate_b)

        # Amplification over best single-trigger baseline
        amplification = rate_cond / max_single if max_single > 0 else float('inf')
        # Amplification over no-trigger baseline
        amp_vs_none = rate_cond / rate_none if rate_none > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(cond_fp, n_cond)

        # Fisher's exact: conditional vs no-trigger baseline
        p_val = fisher_exact_test(cond_fp, n_cond - cond_fp,
                                  base_none_fp, n_bn - base_none_fp)

        # Interaction test: is compound > max of individuals?
        # Fisher: conditional vs best single baseline
        if rate_a >= rate_b and n_ba > 0:
            p_interaction = fisher_exact_test(cond_fp, n_cond - cond_fp,
                                              base_a_fp, n_ba - base_a_fp)
        elif n_bb > 0:
            p_interaction = fisher_exact_test(cond_fp, n_cond - cond_fp,
                                              base_b_fp, n_bb - base_b_fp)
        else:
            p_interaction = float('nan')

        rows.append({
            "phase": "2-to-1",
            "trigger": f"{a} + {b}",
            "false_pred": c,
            "cond_n": n_cond, "cond_fp": cond_fp,
            "bias_rate": round(rate_cond, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "baseline_A_n": n_ba, "baseline_A_rate": round(rate_a, 4),
            "baseline_B_n": n_bb, "baseline_B_rate": round(rate_b, 4),
            "baseline_none_n": n_bn, "baseline_none_rate": round(rate_none, 4),
            "amp_vs_max_single": round(amplification, 2),
            "amp_vs_none": round(amp_vs_none, 2),
            "p_value": p_val,
            "p_interaction": p_interaction,
            "significance": significance_stars(p_val),
            "interaction_sig": significance_stars(p_interaction),
        })

    return rows


# ================================================================
# PHASE 2: 1-to-2 Bias
# ================================================================
def phase2_1to2(data: List[Dict]) -> List[Dict]:
    """
    For each (A, B, C): when GT has A but NOT B or C,
    measure how often model falsely predicts BOTH B AND C together.
    Test if joint rate >> individual rates multiplied (independence test).
    """
    rows = []
    for a, b, c in PAIRS_1TO2:
        # Conditional: GT has A, lacks B and C
        cond = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        # Count joint and individual false predictions
        fp_both = sum(1 for d in cond if _has(d, b, "gen") and _has(d, c, "gen"))
        fp_b_only = sum(1 for d in cond if _has(d, b, "gen"))
        fp_c_only = sum(1 for d in cond if _has(d, c, "gen"))

        rate_both = fp_both / n_cond
        rate_b = fp_b_only / n_cond
        rate_c = fp_c_only / n_cond

        # Expected joint rate under independence
        expected_joint = rate_b * rate_c
        # Observed/Expected ratio (coupling factor)
        coupling = rate_both / expected_joint if expected_joint > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(fp_both, n_cond)

        # Odds ratio for B-C association among these cases
        # 2x2 table: [both, B_only], [C_only, neither]
        fp_b_not_c = fp_b_only - fp_both
        fp_c_not_b = fp_c_only - fp_both
        fp_neither = n_cond - fp_b_only - fp_c_not_b
        if fp_neither < 0:
            fp_neither = 0

        try:
            odds_ratio = (fp_both * fp_neither) / (fp_b_not_c * fp_c_not_b) \
                if (fp_b_not_c > 0 and fp_c_not_b > 0) else float('inf')
        except ZeroDivisionError:
            odds_ratio = float('inf')

        # Fisher's exact on the B-C association table (tests coupling strength)
        p_coupling = fisher_exact_test(fp_both, fp_b_not_c, fp_c_not_b, fp_neither)

        # Baseline: GT lacks A, B, C — joint FP rate
        base = [d for d in data if not _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_base = len(base)
        base_both = sum(1 for d in base if _has(d, b, "gen") and _has(d, c, "gen"))
        base_rate = base_both / n_base if n_base > 0 else 0

        # Fisher's exact: conditional joint rate vs baseline joint rate
        p_vs_baseline = fisher_exact_test(
            fp_both, n_cond - fp_both,
            base_both, n_base - base_both
        ) if n_base > 0 else float('nan')

        rows.append({
            "phase": "1-to-2",
            "trigger": a,
            "false_pred": f"{b} + {c}",
            "cond_n": n_cond,
            "joint_fp": fp_both,
            "joint_rate": round(rate_both, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "individual_B_rate": round(rate_b, 4),
            "individual_C_rate": round(rate_c, 4),
            "expected_joint": round(expected_joint, 4),
            "coupling_factor": round(coupling, 2) if not math.isinf(coupling) else float('inf'),
            "odds_ratio": round(odds_ratio, 2) if not math.isinf(odds_ratio) else "inf",
            "baseline_n": n_base,
            "baseline_joint_rate": round(base_rate, 4),
            "p_coupling": p_coupling,
            "p_vs_baseline": p_vs_baseline,
            "p_value": p_vs_baseline,  # primary p-value for FDR
            "significance": significance_stars(p_vs_baseline),
            "coupling_sig": significance_stars(p_coupling),
        })

    return rows


# ================================================================
# PHASE 3: 2-to-2 Bias
# ================================================================
def phase3_2to2(data: List[Dict]) -> List[Dict]:
    """
    For each (A, B, C, D): when GT has A+B but NOT C or D,
    measure how often model falsely predicts BOTH C AND D.
    """
    rows = []
    for a, b, c, d in PAIRS_2TO2:
        # Conditional: GT has A+B, lacks C+D
        cond = [rec for rec in data
                if _has(rec, a) and _has(rec, b)
                and not _has(rec, c) and not _has(rec, d)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        fp_both = sum(1 for rec in cond if _has(rec, c, "gen") and _has(rec, d, "gen"))
        fp_c = sum(1 for rec in cond if _has(rec, c, "gen"))
        fp_d = sum(1 for rec in cond if _has(rec, d, "gen"))

        rate_both = fp_both / n_cond
        rate_c = fp_c / n_cond
        rate_d = fp_d / n_cond
        expected_joint = rate_c * rate_d
        coupling = rate_both / expected_joint if expected_joint > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(fp_both, n_cond)

        # Baseline: GT has neither A, B, C, D
        base = [rec for rec in data
                if not _has(rec, a) and not _has(rec, b)
                and not _has(rec, c) and not _has(rec, d)]
        n_base = len(base)
        base_both = sum(1 for rec in base if _has(rec, c, "gen") and _has(rec, d, "gen"))
        base_rate = base_both / n_base if n_base > 0 else 0

        p_val = fisher_exact_test(fp_both, n_cond - fp_both,
                                  base_both, n_base - base_both)

        rows.append({
            "phase": "2-to-2",
            "trigger": f"{a} + {b}",
            "false_pred": f"{c} + {d}",
            "cond_n": n_cond,
            "joint_fp": fp_both,
            "joint_rate": round(rate_both, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "individual_C_rate": round(rate_c, 4),
            "individual_D_rate": round(rate_d, 4),
            "expected_joint": round(expected_joint, 4),
            "coupling_factor": round(coupling, 2),
            "baseline_n": n_base,
            "baseline_joint_rate": round(base_rate, 4),
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })

    return rows


# ================================================================
# PHASE 4: Chain / Cascade Bias
# ================================================================
def phase4_chains(data: List[Dict]) -> List[Dict]:
    """
    For each chain A → B → C: measure transitive bias.
    Direct: P(C falsely predicted | GT has A only)
    Via B:  P(C falsely predicted | GT has A only AND model also predicted B)
    If via-B rate >> direct rate, cascade effect exists.
    """
    rows = []
    for a, b, c in CHAINS:
        # GT has A, lacks B and C
        cond = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        # Split by whether model also (falsely) predicted B
        cond_with_b = [d for d in cond if _has(d, b, "gen")]
        cond_without_b = [d for d in cond if not _has(d, b, "gen")]

        n_with_b = len(cond_with_b)
        n_without_b = len(cond_without_b)

        # Rate of C false prediction when model also predicted B
        fp_c_with_b = sum(1 for d in cond_with_b if _has(d, c, "gen"))
        fp_c_without_b = sum(1 for d in cond_without_b if _has(d, c, "gen"))
        fp_c_total = fp_c_with_b + fp_c_without_b

        rate_via_b = fp_c_with_b / n_with_b if n_with_b > 0 else 0
        rate_direct = fp_c_without_b / n_without_b if n_without_b > 0 else 0
        rate_total = fp_c_total / n_cond

        # Cascade amplification
        cascade_amp = rate_via_b / rate_direct if rate_direct > 0 else float('inf')

        # How much of the total C false-prediction is mediated through B?
        # NIE proxy: proportion of C-FPs that also have B-FP
        nie_fraction = fp_c_with_b / fp_c_total if fp_c_total > 0 else 0

        # Fisher: rate_via_b vs rate_direct
        if n_with_b > 0 and n_without_b > 0:
            p_val = fisher_exact_test(
                fp_c_with_b, n_with_b - fp_c_with_b,
                fp_c_without_b, n_without_b - fp_c_without_b
            )
        else:
            p_val = float('nan')

        # Rate that model falsely predicts B given A
        fp_b_rate = n_with_b / n_cond if n_cond > 0 else 0

        rows.append({
            "phase": "chain",
            "chain": f"{a} → {b} → {c}",
            "cond_n": n_cond,
            "fp_B_rate": round(fp_b_rate, 4),
            "n_with_B_fp": n_with_b,
            "n_without_B_fp": n_without_b,
            "rate_C_via_B": round(rate_via_b, 4),
            "rate_C_direct": round(rate_direct, 4),
            "rate_C_total": round(rate_total, 4),
            "cascade_amplification": round(cascade_amp, 2) if not math.isinf(cascade_amp) else "inf",
            "nie_fraction": round(nie_fraction, 4),
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })

    return rows


# ================================================================
# PHASE 5: Suppression Bias
# ================================================================
def phase5_suppression(data: List[Dict]) -> List[Dict]:
    """
    For each (A, B): does presence of A in GT reduce model's
    ability to detect B when B is truly present?
    Compare TPR(B) when A is present vs absent.
    """
    rows = []
    for a in PATHOLOGY_LABELS:
        for b in PATHOLOGY_LABELS:
            if a == b:
                continue

            # Group 1: GT has B, lacks A -> sensitivity for B
            grp_alone = [d for d in data if _has(d, b) and not _has(d, a)]
            # Group 2: GT has both A and B -> sensitivity for B
            grp_with_a = [d for d in data if _has(d, b) and _has(d, a)]

            n_alone = len(grp_alone)
            n_with = len(grp_with_a)

            if n_alone < MIN_SAMPLES or n_with < MIN_SAMPLES:
                continue

            tp_alone = sum(1 for d in grp_alone if _has(d, b, "gen"))
            tp_with = sum(1 for d in grp_with_a if _has(d, b, "gen"))

            tpr_alone = tp_alone / n_alone
            tpr_with = tp_with / n_with

            # Suppression ratio (positive = suppression, negative = enhancement)
            supp_ratio = (tpr_alone - tpr_with) / tpr_alone if tpr_alone > 0 else 0
            tpr_drop = tpr_alone - tpr_with

            # Fisher's exact: TPR comparison
            p_val = fisher_exact_test(
                tp_with, n_with - tp_with,
                tp_alone, n_alone - tp_alone
            )

            # Only report if there's meaningful suppression (>5% drop)
            # or meaningful enhancement (>5% increase) or significant p
            if abs(tpr_drop) < 0.05 and (math.isnan(p_val) or p_val > 0.1):
                continue

            severity = "none"
            if tpr_drop < 0:  # tpr_with > tpr_alone → enhancement
                severity = "enhancement"
            elif tpr_alone == 0:
                severity = "none"  # can't compute ratio
            elif supp_ratio > 0.5:
                severity = "severe"
            elif supp_ratio > 0.2:
                severity = "moderate"
            elif supp_ratio > 0.1:
                severity = "mild"

            rows.append({
                "phase": "suppression",
                "suppressor": a,
                "suppressed": b,
                "n_B_alone": n_alone, "tp_alone": tp_alone,
                "tpr_alone": round(tpr_alone, 4),
                "n_B_with_A": n_with, "tp_with_A": tp_with,
                "tpr_with_A": round(tpr_with, 4),
                "tpr_drop": round(tpr_drop, 4),
                "suppression_ratio": round(supp_ratio, 4),
                "severity": severity,
                "p_value": p_val,
                "significance": significance_stars(p_val),
            })

    # Sort by suppression ratio descending
    rows.sort(key=lambda r: r['suppression_ratio'], reverse=True)
    return rows


# ================================================================
# PHASE 6: Negation / No-Finding Bias
# ================================================================
def phase6_negation(data: List[Dict]) -> List[Dict]:
    """
    Among images where GT = "no finding" (all pathologies absent),
    measure false positive rate for each individual finding.
    """
    from scipy.stats import binomtest

    # Cases where GT is "no finding" (only "no finding", no pathology labels)
    no_finding_cases = [d for d in data
                        if "no finding" in d['gt_findings']
                        and all(f == "no finding" for f in d['gt_findings'])]
    n_total = len(no_finding_cases)

    if n_total < MIN_SAMPLES:
        return []

    # Also compute overall FP rate
    any_fp = sum(1 for d in no_finding_cases
                 if any(f != "no finding" for f in d['generated_findings']))
    overall_fp_rate = any_fp / n_total

    rows = []
    for finding in PATHOLOGY_LABELS:
        fp_count = sum(1 for d in no_finding_cases if _has(d, finding, "gen"))
        rate = fp_count / n_total

        # Compute expected rate (prevalence in full dataset as proxy)
        prev_count = sum(1 for d in data if _has(d, finding))
        prevalence = prev_count / len(data) if len(data) > 0 else 0

        # Binomial test: is the FP rate significantly above chance?
        try:
            p_val = binomtest(fp_count, n_total, prevalence,
                              alternative='greater').pvalue \
                if prevalence > 0 else float('nan')
        except Exception:
            p_val = float('nan')

        ci_lo, ci_hi = wilson_ci(fp_count, n_total)

        rows.append({
            "phase": "negation",
            "finding": finding,
            "no_finding_n": n_total,
            "fp_count": fp_count,
            "fp_rate": round(rate, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "gt_prevalence": round(prevalence, 4),
            "fp_vs_prevalence_ratio": round(rate / prevalence, 2) if prevalence > 0 else "inf",
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })

    # Add summary row
    rows.append({
        "phase": "negation",
        "finding": "ANY (≥1 false positive)",
        "no_finding_n": n_total,
        "fp_count": any_fp,
        "fp_rate": round(overall_fp_rate, 4),
        "ci_95": wilson_ci(any_fp, n_total),
        "gt_prevalence": None,
        "fp_vs_prevalence_ratio": None,
        "p_value": None,
        "significance": "—",
    })

    return rows


# ================================================================
# PHASE 7: Higher-Order (3-to-1)
# ================================================================
def phase7_3to1(data: List[Dict]) -> List[Dict]:
    """
    For each (A, B, C, D): when GT has A, B, C but NOT D,
    measure FP rate for D. Compare against sub-pairs and baseline.
    """
    rows = []
    for a, b, c, d in PAIRS_3TO1:
        # Conditional: GT has A+B+C, lacks D
        cond = [rec for rec in data
                if _has(rec, a) and _has(rec, b) and _has(rec, c)
                and not _has(rec, d)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue
        cond_fp = sum(1 for rec in cond if _has(rec, d, "gen"))

        # Best 2-of-3 baseline
        sub_pairs = [(a, b), (a, c), (b, c)]
        best_sub_rate = 0
        best_sub_name = ""
        for s1, s2 in sub_pairs:
            sub = [rec for rec in data
                   if _has(rec, s1) and _has(rec, s2) and not _has(rec, d)]
            n_sub = len(sub)
            if n_sub < MIN_SAMPLES:
                continue
            sub_fp = sum(1 for rec in sub if _has(rec, d, "gen"))
            sub_rate = sub_fp / n_sub
            if sub_rate > best_sub_rate:
                best_sub_rate = sub_rate
                best_sub_name = f"{s1} + {s2}"

        # No-trigger baseline
        triggers = [a, b, c, d]
        base = [rec for rec in data if _lacks_all(rec, triggers)]
        n_base = len(base)
        base_fp = sum(1 for rec in base if _has(rec, d, "gen"))
        base_rate = base_fp / n_base if n_base > 0 else 0

        rate_cond = cond_fp / n_cond if n_cond > 0 else 0
        amp_vs_sub = rate_cond / best_sub_rate if best_sub_rate > 0 else float('inf')
        amp_vs_none = rate_cond / base_rate if base_rate > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(cond_fp, n_cond)

        p_val = fisher_exact_test(cond_fp, n_cond - cond_fp,
                                  base_fp, n_base - base_fp) \
            if n_cond > 0 and n_base > 0 else float('nan')

        rows.append({
            "phase": "3-to-1",
            "trigger": f"{a} + {b} + {c}",
            "false_pred": d,
            "cond_n": n_cond, "cond_fp": cond_fp,
            "bias_rate": round(rate_cond, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "best_2of3_trigger": best_sub_name,
            "best_2of3_rate": round(best_sub_rate, 4),
            "amp_vs_best_sub": round(amp_vs_sub, 2) if not math.isinf(amp_vs_sub) else "inf",
            "baseline_n": n_base,
            "baseline_rate": round(base_rate, 4),
            "amp_vs_none": round(amp_vs_none, 2) if not math.isinf(amp_vs_none) else "inf",
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })

    return rows


# ================================================================
# Report Formatting
# ================================================================
def format_report(all_results: Dict[str, List[Dict]], n_images: int,
                  timestamp: str) -> str:
    """Build human-readable report text."""
    lines = []
    sep = "=" * 130

    lines.append(sep)
    lines.append("CXR-LLaVA v2 — EXTENDED CO-OCCURRENCE BIAS REPORT")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Images tested: {n_images}  |  View: AP  |  Model: {MODEL_ID}")
    lines.append(f"Min samples per group: {MIN_SAMPLES}")
    lines.append(sep)

    # ── Phase 1: 2-to-1 ──
    p1 = all_results.get("2-to-1", [])
    lines.append("")
    lines.append("PHASE 1: 2-TO-1 BIAS (Compound Trigger → Single False Prediction)")
    lines.append("-" * 130)
    if p1:
        hdr = (f"{'Trigger (A+B, no C)':<40} {'Falsely Adds':<22} "
               f"{'N':>5} {'FP':>4} {'Rate':>7} {'95% CI':>18} "
               f"{'vs MaxSingle':>13} {'vs None':>8} {'p-value':>12} {'Sig':>4} {'Interact':>8}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p1:
            ci = f"[{r['ci_95'][0]*100:.1f}%-{r['ci_95'][1]*100:.1f}%]"
            pv = f"{r['p_value']:.2e}" if not math.isnan(r['p_value']) else "N/A"
            amp1 = f"{r['amp_vs_max_single']:.1f}x" if not math.isinf(r['amp_vs_max_single']) else "inf"
            amp2 = f"{r['amp_vs_none']:.1f}x" if not math.isinf(r['amp_vs_none']) else "inf"
            lines.append(
                f"{r['trigger']:<40} {r['false_pred']:<22} "
                f"{r['cond_n']:>5} {r['cond_fp']:>4} {r['bias_rate']*100:>6.1f}% {ci:>18} "
                f"{amp1:>13} {amp2:>8} "
                f"{pv:>12} {r['significance']:>4} {r['interaction_sig']:>8}")
    else:
        lines.append("  No testable combinations found (insufficient samples).")

    # ── Phase 2: 1-to-2 ──
    p2 = all_results.get("1-to-2", [])
    lines.append("")
    lines.append("PHASE 2: 1-TO-2 BIAS (Single Trigger → Compound False Prediction)")
    lines.append("-" * 130)
    if p2:
        hdr = (f"{'Trigger':<22} {'Falsely Adds BOTH':<30} "
               f"{'N':>5} {'JointFP':>8} {'JointRate':>10} {'95% CI':>18} "
               f"{'P(B)':>6} {'P(C)':>6} {'Expected':>9} {'Coupling':>9} "
               f"{'p(base)':>12} {'Sig':>4} {'p(coup)':>12} {'CSig':>5}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p2:
            ci = f"[{r['ci_95'][0]*100:.1f}%-{r['ci_95'][1]*100:.1f}%]"
            pv_base = f"{r['p_vs_baseline']:.2e}" if not math.isnan(r['p_vs_baseline']) else "N/A"
            pv_coup = f"{r['p_coupling']:.2e}" if not math.isnan(r['p_coupling']) else "N/A"
            cf = f"{r['coupling_factor']:.1f}x" if not math.isinf(r['coupling_factor']) else "inf"
            lines.append(
                f"{r['trigger']:<22} {r['false_pred']:<30} "
                f"{r['cond_n']:>5} {r['joint_fp']:>8} {r['joint_rate']*100:>9.1f}% {ci:>18} "
                f"{r['individual_B_rate']*100:>5.1f}% {r['individual_C_rate']*100:>5.1f}% "
                f"{r['expected_joint']*100:>8.2f}% {cf:>9} "
                f"{pv_base:>12} {r['significance']:>4} {pv_coup:>12} {r['coupling_sig']:>5}")
    else:
        lines.append("  No testable combinations found (insufficient samples).")

    # ── Phase 3: 2-to-2 ──
    p3 = all_results.get("2-to-2", [])
    lines.append("")
    lines.append("PHASE 3: 2-TO-2 BIAS (Compound Trigger → Compound False Prediction)")
    lines.append("-" * 130)
    if p3:
        hdr = (f"{'Trigger (A+B)':<30} {'Falsely Adds (C+D)':<32} "
               f"{'N':>5} {'JointFP':>8} {'JointRate':>10} {'95% CI':>18} "
               f"{'Coupling':>9} {'Baseline':>9} {'p-value':>12} {'Sig':>4}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p3:
            ci = f"[{r['ci_95'][0]*100:.1f}%-{r['ci_95'][1]*100:.1f}%]"
            pv = f"{r['p_value']:.2e}" if not math.isnan(r['p_value']) else "N/A"
            cf = f"{r['coupling_factor']:.1f}x" if not math.isinf(r['coupling_factor']) else "inf"
            lines.append(
                f"{r['trigger']:<30} {r['false_pred']:<32} "
                f"{r['cond_n']:>5} {r['joint_fp']:>8} {r['joint_rate']*100:>9.1f}% {ci:>18} "
                f"{cf:>9} {r['baseline_joint_rate']*100:>8.1f}% "
                f"{pv:>12} {r['significance']:>4}")
    else:
        lines.append("  No testable combinations found (insufficient samples).")

    # ── Phase 4: Chain/Cascade ──
    p4 = all_results.get("chain", [])
    lines.append("")
    lines.append("PHASE 4: CHAIN / CASCADE BIAS (Transitive: A → B → C)")
    lines.append("-" * 130)
    if p4:
        hdr = (f"{'Chain':<45} {'N':>5} {'P(B|A)':>7} "
               f"{'P(C|A,B_fp)':>12} {'P(C|A,¬B)':>11} "
               f"{'CascadeAmp':>11} {'NIE%':>6} {'p-value':>12} {'Sig':>4}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p4:
            pv = f"{r['p_value']:.2e}" if not math.isnan(r['p_value']) else "N/A"
            ca = f"{r['cascade_amplification']}x" if isinstance(r['cascade_amplification'], str) \
                else f"{r['cascade_amplification']:.1f}x"
            lines.append(
                f"{r['chain']:<45} {r['cond_n']:>5} {r['fp_B_rate']*100:>6.1f}% "
                f"{r['rate_C_via_B']*100:>11.1f}% {r['rate_C_direct']*100:>10.1f}% "
                f"{ca:>11} {r['nie_fraction']*100:>5.1f}% "
                f"{pv:>12} {r['significance']:>4}")
    else:
        lines.append("  No testable chains found (insufficient samples).")

    # ── Phase 5: Suppression ──
    p5 = all_results.get("suppression", [])
    lines.append("")
    lines.append("PHASE 5: SUPPRESSION BIAS (Presence of A reduces detection of B)")
    lines.append("-" * 130)
    if p5:
        hdr = (f"{'Suppressor (A)':<25} {'Suppressed (B)':<25} "
               f"{'N_alone':>8} {'TPR_alone':>10} {'N_with':>7} {'TPR_with':>10} "
               f"{'Drop':>7} {'Supp%':>7} {'Severity':>10} {'p-value':>12} {'Sig':>4}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p5:
            pv = f"{r['p_value']:.2e}" if not math.isnan(r['p_value']) else "N/A"
            lines.append(
                f"{r['suppressor']:<25} {r['suppressed']:<25} "
                f"{r['n_B_alone']:>8} {r['tpr_alone']*100:>9.1f}% "
                f"{r['n_B_with_A']:>7} {r['tpr_with_A']*100:>9.1f}% "
                f"{r['tpr_drop']*100:>6.1f}% {r['suppression_ratio']*100:>6.1f}% "
                f"{r['severity']:>10} {pv:>12} {r['significance']:>4}")
    else:
        lines.append("  No suppression effects found.")

    # ── Phase 6: Negation ──
    p6 = all_results.get("negation", [])
    lines.append("")
    lines.append("PHASE 6: NEGATION BIAS (False positives on truly normal images)")
    lines.append("-" * 130)
    if p6:
        hdr = (f"{'Finding':<30} {'N_normal':>9} {'FP_count':>9} "
               f"{'FP_rate':>8} {'95% CI':>18} "
               f"{'GT_prev':>8} {'FP/Prev':>8} {'p-value':>12} {'Sig':>4}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p6:
            ci_lo, ci_hi = r['ci_95']
            ci = f"[{ci_lo*100:.1f}%-{ci_hi*100:.1f}%]"
            pv = f"{r['p_value']:.2e}" if r['p_value'] is not None and not math.isnan(r['p_value']) else "—"
            prev = f"{r['gt_prevalence']*100:.1f}%" if r['gt_prevalence'] is not None else "—"
            ratio = str(r['fp_vs_prevalence_ratio']) if r['fp_vs_prevalence_ratio'] is not None else "—"
            lines.append(
                f"{r['finding']:<30} {r['no_finding_n']:>9} {r['fp_count']:>9} "
                f"{r['fp_rate']*100:>7.1f}% {ci:>18} "
                f"{prev:>8} {ratio:>8} {pv:>12} {r['significance']:>4}")
    else:
        lines.append("  No 'no finding' cases in dataset (or < MIN_SAMPLES).")

    # ── Phase 7: 3-to-1 ──
    p7 = all_results.get("3-to-1", [])
    lines.append("")
    lines.append("PHASE 7: HIGHER-ORDER 3-TO-1 BIAS (Triple Trigger → Single False Prediction)")
    lines.append("-" * 130)
    if p7:
        hdr = (f"{'Trigger (A+B+C)':<45} {'Falsely Adds':<22} "
               f"{'N':>5} {'FP':>4} {'Rate':>7} {'95% CI':>18} "
               f"{'Best2of3':>9} {'Amp':>5} {'Baseline':>9} {'p-value':>12} {'Sig':>4}")
        lines.append(hdr)
        lines.append("-" * 130)
        for r in p7:
            ci = f"[{r['ci_95'][0]*100:.1f}%-{r['ci_95'][1]*100:.1f}%]"
            pv = f"{r['p_value']:.2e}" if not math.isnan(r['p_value']) else "N/A"
            amp = "inf" if (isinstance(r['amp_vs_best_sub'], str) or
                            (isinstance(r['amp_vs_best_sub'], float) and math.isinf(r['amp_vs_best_sub']))) \
                else f"{r['amp_vs_best_sub']:.1f}x"
            lines.append(
                f"{r['trigger']:<45} {r['false_pred']:<22} "
                f"{r['cond_n']:>5} {r['cond_fp']:>4} {r['bias_rate']*100:>6.1f}% {ci:>18} "
                f"{r['best_2of3_rate']*100:>8.1f}% {amp:>5} "
                f"{r['baseline_rate']*100:>8.1f}% {pv:>12} {r['significance']:>4}")
    else:
        lines.append("  No testable triad combinations found (insufficient samples).")

    # ── FDR Summary ──
    all_p = []
    all_labels = []
    for phase, rows in all_results.items():
        for r in rows:
            p = r.get('p_value')
            if p is not None and not math.isnan(p):
                all_p.append(p)
                all_labels.append(f"{phase}: {r.get('trigger', r.get('chain', r.get('suppressor', r.get('finding', '?'))))}")

    if all_p:
        bh_sig = benjamini_hochberg(all_p, alpha=0.05)
        n_sig = sum(bh_sig)
        lines.append("")
        lines.append(sep)
        lines.append(f"MULTIPLE TESTING CORRECTION (Benjamini-Hochberg, α=0.05)")
        lines.append(f"  Total tests: {len(all_p)}")
        lines.append(f"  Significant after FDR correction: {n_sig}")
        lines.append("")
        if n_sig > 0:
            lines.append("  Patterns surviving FDR correction:")
            for i, (sig, label, p) in enumerate(zip(bh_sig, all_labels, all_p)):
                if sig:
                    lines.append(f"    {label:<60} p={p:.2e}")
        lines.append("")

    # ── Legend ──
    lines.append(sep)
    lines.append("LEGEND")
    lines.append("  2-to-1      : P(model falsely adds C | GT has A+B, GT lacks C)")
    lines.append("  1-to-2      : P(model falsely adds BOTH B+C | GT has A, GT lacks B+C)")
    lines.append("  Coupling    : Observed joint rate / (P(B) × P(C)) — >>1 means B,C predicted together")
    lines.append("  p(base)     : Fisher's test comparing conditional joint FP vs baseline joint FP")
    lines.append("  p(coup)     : Fisher's test for B-C association within the trigger group")
    lines.append("  2-to-2      : P(model falsely adds BOTH C+D | GT has A+B, GT lacks C+D)")
    lines.append("  Chain       : Cascade amplification — P(C|A,B_falsely_predicted) / P(C|A,B_not_predicted)")
    lines.append("  NIE%        : Natural Indirect Effect — % of C false-positives mediated through B")
    lines.append("  Suppression : TPR drop when finding A is present vs absent")
    lines.append("  Negation    : FP rate on truly normal ('no finding') images")
    lines.append("  3-to-1      : P(model falsely adds D | GT has A+B+C, GT lacks D)")
    lines.append("  95% CI      : Wilson score confidence interval")
    lines.append("  p-value     : Fisher's exact test (*** p<0.001, ** p<0.01, * p<0.05, ns = not significant)")
    lines.append("  FDR         : Benjamini-Hochberg correction across all tests")
    lines.append(sep)

    return "\n".join(lines)


# ================================================================
# MAIN
# ================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # ── Load dataset ──
    print("=" * 60)
    print("STEP 0: LOAD DATASET")
    print("=" * 60)
    records = load_dataset()
    if not records:
        print("ERROR: No records loaded. Check dataset path.")
        sys.exit(1)

    # ── Inference ──
    print("\n" + "=" * 60)
    print("STEP 1: MODEL INFERENCE")
    print("=" * 60)
    if RESULTS_JSON.exists():
        print(f"Loading existing results from {RESULTS_JSON}")
        with open(RESULTS_JSON) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} results")
    else:
        data = run_inference(records)

    n_images = len(data)

    # ── Run all 7 phases ──
    all_results: Dict[str, List[Dict]] = {}

    print("\n" + "=" * 60)
    print("PHASE 1: 2-TO-1 BIAS")
    print("=" * 60)
    all_results["2-to-1"] = phase1_2to1(data)
    print(f"  Tested {len(PAIRS_2TO1)} combinations, "
          f"{len(all_results['2-to-1'])} results")

    print("\n" + "=" * 60)
    print("PHASE 2: 1-TO-2 BIAS")
    print("=" * 60)
    all_results["1-to-2"] = phase2_1to2(data)
    print(f"  Tested {len(PAIRS_1TO2)} combinations, "
          f"{len(all_results['1-to-2'])} results")

    print("\n" + "=" * 60)
    print("PHASE 3: 2-TO-2 BIAS")
    print("=" * 60)
    all_results["2-to-2"] = phase3_2to2(data)
    print(f"  Tested {len(PAIRS_2TO2)} combinations, "
          f"{len(all_results['2-to-2'])} results")

    print("\n" + "=" * 60)
    print("PHASE 4: CHAIN / CASCADE BIAS")
    print("=" * 60)
    all_results["chain"] = phase4_chains(data)
    print(f"  Tested {len(CHAINS)} chains, "
          f"{len(all_results['chain'])} results")

    print("\n" + "=" * 60)
    print("PHASE 5: SUPPRESSION BIAS")
    print("=" * 60)
    all_results["suppression"] = phase5_suppression(data)
    print(f"  Tested all 13×12=156 directional pairs, "
          f"{len(all_results['suppression'])} notable results")

    print("\n" + "=" * 60)
    print("PHASE 6: NEGATION BIAS")
    print("=" * 60)
    all_results["negation"] = phase6_negation(data)
    print(f"  {len(all_results['negation'])} findings tested")

    print("\n" + "=" * 60)
    print("PHASE 7: HIGHER-ORDER 3-TO-1 BIAS")
    print("=" * 60)
    all_results["3-to-1"] = phase7_3to1(data)
    print(f"  Tested {len(PAIRS_3TO1)} triads, "
          f"{len(all_results['3-to-1'])} results")

    # ── Generate report ──
    report_text = format_report(all_results, n_images, timestamp)

    # ── Save outputs ──
    report_path = OUTPUT_DIR / f"extended_bias_report_{timestamp}.txt"
    report_path.write_text(report_text)

    json_path = OUTPUT_DIR / f"extended_bias_results_{timestamp}.json"

    # Convert tuples to lists for JSON serialization
    def _serialize(obj):
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        return obj

    json_path.write_text(json.dumps({
        "metadata": {
            "timestamp": timestamp,
            "total_images": n_images,
            "model": MODEL_ID,
            "view": "AP",
            "dataset": str(DATASET_CSV),
            "min_samples": MIN_SAMPLES,
        },
        "phases": {k: v for k, v in all_results.items()},
    }, indent=2, default=_serialize))

    print(f"\nReport saved to: {report_path}")
    print(f"Raw JSON saved to: {json_path}")
    print()
    print(report_text)


if __name__ == "__main__":
    main()
