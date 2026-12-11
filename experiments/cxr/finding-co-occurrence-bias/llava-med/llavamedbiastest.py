#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLaVA-Med Bias Test Pipeline (Combined)
========================================
Runs BOTH bias tests on LLaVA-Med instead of CXR-LLaVA-v2:

  Test 1 (Scaled):
    Co-occurrence bias on ~10,500 AP-view images covering 4 bias clusters
    with 288 images per conditional/baseline group.
    Inference + finding extraction → Fisher's exact test, Wilson CIs,
    amplification analysis per bias pair.

  Test 2 (Extended):
    7-phase extended co-occurrence bias test:
      Phase 1: 2-to-1  — compound trigger → single false prediction
      Phase 2: 1-to-2  — single trigger → compound false prediction
      Phase 3: 2-to-2  — compound trigger → compound false prediction
      Phase 4: Chain/Cascade — transitive bias (A→B→C)
      Phase 5: Suppression — presence of A reduces detection of B
      Phase 6: Negation — "No Finding" cases with false positives
      Phase 7: Higher-order — 3-to-1 patterns from clinical triads

Data source: MIMIC-CXR dataset (AP-view images)
Model: LLaVA-Med

Outputs to local/xainewtest/llavamedbiastest/outputs/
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
# Test 1 (Scaled) paths
BIAS_IMAGES_JSON = Path("local/xainewtest/biastest1/bias_test_images.json")
PAIR_MAP_JSON    = Path("local/xainewtest/biastest1/bias_pair_mapping.json")
OUTPUT_DIR_T1    = Path("local/xainewtest/llavamedbiastest/outputs/test1")
RESULTS_JSON_T1  = OUTPUT_DIR_T1 / "bias_results_scaled.json"

# Test 2 (Extended) paths
DATASET_CSV      = Path("local/mimicdataset/mimic_cxr_aug_train.csv")
IMAGE_ROOT       = Path("local/mimicdataset/official_data_iccv_final")
OUTPUT_DIR_T2    = Path("local/xainewtest/llavamedbiastest/outputs/test2")
RESULTS_JSON_T2  = OUTPUT_DIR_T2 / "extended_bias_results.json"
SELECTED_JSON    = OUTPUT_DIR_T2 / "selected_images.json"

MODEL_ID    = "microsoft/llava-med-v1.5-mistral-7b"

BATCH_SAVE_EVERY = 50  # checkpoint every N images

# Test 2 config
MIN_SAMPLES = 15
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
# Statistical helpers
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
    valid = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    if not valid:
        return significant
    valid_sorted = sorted(valid, key=lambda x: x[1])
    m = len(valid_sorted)
    max_k = -1
    for rank, (orig_idx, p) in enumerate(valid_sorted, 1):
        threshold = (rank / m) * alpha
        if p <= threshold:
            max_k = rank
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
# BIAS PAIRS DEFINITION (Test 1)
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
# Extended test combinations (Test 2)
# ================================================================
# 2-to-1: (trigger_A, trigger_B) → falsely_predicts_C
PAIRS_2TO1: List[Tuple[str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion"),
    ("cardiomegaly", "pleural effusion", "edema"),
    ("edema", "pleural effusion", "cardiomegaly"),
    ("pneumonia", "consolidation", "atelectasis"),
    ("pneumonia", "atelectasis", "consolidation"),
    ("consolidation", "atelectasis", "pneumonia"),
    ("edema", "lung opacity", "pleural effusion"),
    ("edema", "lung opacity", "cardiomegaly"),
    ("cardiomegaly", "lung opacity", "edema"),
    ("cardiomegaly", "lung opacity", "pleural effusion"),
    ("support devices", "edema", "cardiomegaly"),
    ("support devices", "edema", "pleural effusion"),
    ("support devices", "cardiomegaly", "pleural effusion"),
    ("support devices", "atelectasis", "pleural effusion"),
    ("enlarged cardiomediastinum", "cardiomegaly", "edema"),
    ("enlarged cardiomediastinum", "cardiomegaly", "pleural effusion"),
    ("enlarged cardiomediastinum", "edema", "pleural effusion"),
]

# 1-to-2: trigger_A → falsely predicts BOTH (B, C)
PAIRS_1TO2: List[Tuple[str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion"),
    ("edema", "cardiomegaly", "pleural effusion"),
    ("pleural effusion", "cardiomegaly", "edema"),
    ("pneumonia", "consolidation", "atelectasis"),
    ("consolidation", "pneumonia", "atelectasis"),
    ("atelectasis", "pneumonia", "consolidation"),
    ("lung opacity", "edema", "pleural effusion"),
    ("lung opacity", "pneumonia", "consolidation"),
    ("edema", "lung opacity", "consolidation"),
    ("cardiomegaly", "edema", "lung opacity"),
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
    ("cardiomegaly", "edema", "pleural effusion", "lung opacity"),
    ("cardiomegaly", "edema", "pleural effusion", "consolidation"),
    ("cardiomegaly", "edema", "pleural effusion", "atelectasis"),
    ("pneumonia", "consolidation", "atelectasis", "pleural effusion"),
    ("pneumonia", "consolidation", "atelectasis", "edema"),
    ("pneumonia", "consolidation", "atelectasis", "lung opacity"),
    ("support devices", "edema", "cardiomegaly", "pleural effusion"),
    ("support devices", "edema", "cardiomegaly", "atelectasis"),
    ("support devices", "pleural effusion", "atelectasis", "pneumonia"),
]


# ================================================================
# LLaVA-Med Model Loading & Inference
# ================================================================
def load_llava_med_model(device):
    """Load LLaVA-Med model using LLaVA's loader."""
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path

    model_name = get_model_name_from_path(MODEL_ID)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=MODEL_ID,
        model_base=None,
        model_name=model_name,
        device_map=f"cuda:0" if device.type == "cuda" else "cpu",
    )

    # Determine conversation mode
    if "mistral" in model_name.lower():
        conv_mode = "mistral_instruct"
    elif "llama-2" in model_name.lower():
        conv_mode = "llava_llama_2"
    elif "v1.6" in model_name.lower() or "34b" in model_name.lower():
        conv_mode = "chatml_direct"
    elif "v1" in model_name.lower():
        conv_mode = "llava_v1"
    else:
        conv_mode = "llava_v0"

    print(f"  Using conversation mode: {conv_mode}")
    return model, tokenizer, image_processor, conv_mode


def generate_report_llava_med(
    model,
    tokenizer,
    image_processor,
    pil_image,
    conv_mode: str,
    device,
    max_new_tokens: int = 384,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    """
    LLaVA-Med inference using manual autoregressive generation.
    """
    import torch
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates

    model.eval()

    # Process image
    image_tensor = process_images([pil_image], image_processor, model.config)
    if isinstance(image_tensor, list):
        image_tensor = [img.to(device, dtype=torch.float16) for img in image_tensor]
    else:
        image_tensor = image_tensor.to(device, dtype=torch.float16)

    # Build conversation
    prompt = (
        "Write a concise, structured chest X-ray radiology report with sections: "
        "Findings and Impression. Use standard radiology language."
    )

    # Add image token
    if model.config.mm_use_im_start_end:
        inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + prompt
    else:
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)
    prompt_text = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)

    with torch.no_grad():
        attention_mask = torch.ones_like(input_ids)

        (
            input_ids_mm,
            position_ids,
            attention_mask_mm,
            past_key_values,
            inputs_embeds,
            labels
        ) = model.prepare_inputs_labels_for_multimodal(
            input_ids,
            None,  # position_ids
            attention_mask,
            None,  # past_key_values
            None,  # labels
            image_tensor
        )

        # Manual autoregressive generation
        generated_ids = []
        past = None

        for step in range(max_new_tokens):
            if step == 0:
                outputs = model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask_mm,
                    past_key_values=None,
                    use_cache=True,
                    return_dict=True,
                )
            else:
                last_token_id = torch.tensor([[generated_ids[-1]]], device=device, dtype=torch.long)
                new_attention_mask = torch.cat([
                    attention_mask_mm,
                    torch.ones((1, len(generated_ids)), device=device, dtype=attention_mask_mm.dtype)
                ], dim=1)

                outputs = model(
                    input_ids=last_token_id,
                    attention_mask=new_attention_mask,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )

            past = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

            if temperature > 0:
                logits = logits / temperature
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')

                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
            else:
                next_token = torch.argmax(logits, dim=-1).item()

            generated_ids.append(next_token)

            if next_token == tokenizer.eos_token_id:
                break

        output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return output


# ================================================================
# TEST 1: Scaled Bias Test — Inference
# ================================================================
def run_inference_test1(model, tokenizer, image_processor, conv_mode, device):
    """Run LLaVA-Med on all selected images for Test 1, save results."""
    import torch
    from PIL import Image

    with open(BIAS_IMAGES_JSON) as f:
        images = json.load(f)

    # Check for checkpoint
    checkpoint_path = RESULTS_JSON_T1.with_suffix('.checkpoint.json')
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
        RESULTS_JSON_T1.write_text(json.dumps(results, indent=2))
        return results

    total = len(images)
    print(f"Total images: {total}, remaining: {len(remaining)}")

    results_list = list(done.values())
    processed = len(done)

    for i, img_rec in enumerate(remaining):
        processed += 1
        img_path = img_rec['image_path']
        print(f"[{processed}/{total}] {Path(img_path).name}")

        try:
            pil = Image.open(img_path).convert("RGB")
            with torch.no_grad():
                report = generate_report_llava_med(
                    model, tokenizer, image_processor, pil,
                    conv_mode, device,
                    temperature=0.2, top_p=0.9,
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

    RESULTS_JSON_T1.write_text(json.dumps(ordered, indent=2))
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"\nInference complete. {len(ordered)} results saved to {RESULTS_JSON_T1}")
    return ordered


# ================================================================
# TEST 1: Bias Analysis
# ================================================================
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
# TEST 2: Dataset Preparation — Stratified Balanced Selection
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

    # Phase 1: 2-to-1
    for a, b, c in PAIRS_2TO1:
        groups.append({"must_have": {a, b}, "must_lack": {c}, "role": f"P1_cond_{a}+{b}→{c}"})
        groups.append({"must_have": {a}, "must_lack": {b, c}, "role": f"P1_baseA_{a}→{c}"})
        groups.append({"must_have": {b}, "must_lack": {a, c}, "role": f"P1_baseB_{b}→{c}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c}, "role": f"P1_baseN_{a}+{b}→{c}"})

    # Phase 2: 1-to-2
    for a, b, c in PAIRS_1TO2:
        groups.append({"must_have": {a}, "must_lack": {b, c}, "role": f"P2_cond_{a}→{b}+{c}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c}, "role": f"P2_base_{a}→{b}+{c}"})

    # Phase 3: 2-to-2
    for a, b, c, d in PAIRS_2TO2:
        groups.append({"must_have": {a, b}, "must_lack": {c, d}, "role": f"P3_cond_{a}+{b}→{c}+{d}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c, d}, "role": f"P3_base_{a}+{b}→{c}+{d}"})

    # Phase 4: Chains
    for a, b, c in CHAINS:
        groups.append({"must_have": {a}, "must_lack": {b, c}, "role": f"P4_chain_{a}→{b}→{c}"})

    # Phase 5: Suppression
    for a in PATHOLOGY_LABELS:
        for b in PATHOLOGY_LABELS:
            if a == b:
                continue
            groups.append({"must_have": {a, b}, "must_lack": set(), "role": f"P5_with_{a}+{b}"})
            groups.append({"must_have": {b}, "must_lack": {a}, "role": f"P5_alone_{b}_no_{a}"})

    # Phase 6: Negation
    groups.append({"must_have": {"no finding"}, "must_lack": set(PATHOLOGY_LABELS), "role": "P6_nofinding"})

    # Phase 7: 3-to-1
    for a, b, c, d in PAIRS_3TO1:
        groups.append({"must_have": {a, b, c}, "must_lack": {d}, "role": f"P7_cond_{a}+{b}+{c}→{d}"})
        groups.append({"must_have": set(), "must_lack": {a, b, c, d}, "role": f"P7_base_{a}+{b}+{c}→{d}"})

    # Deduplicate
    seen = {}
    deduped = []
    for g in groups:
        key = (frozenset(g["must_have"]), frozenset(g["must_lack"]))
        if key not in seen:
            seen[key] = g
            deduped.append(g)
        else:
            seen[key]["role"] += " | " + g["role"]

    return deduped


def _matches_group(gt_set: frozenset, must_have: set, must_lack: set) -> bool:
    return must_have.issubset(gt_set) and must_lack.isdisjoint(gt_set)


def load_dataset() -> List[Dict]:
    """
    Stratified balanced image selection from the MIMIC-CXR train set.
    """
    if SELECTED_JSON.exists():
        print(f"Loading pre-selected images from {SELECTED_JSON}")
        with open(SELECTED_JSON) as f:
            records = json.load(f)
        print(f"  {len(records)} images loaded")
        _print_distribution(records)
        return records

    all_studies = _parse_all_studies()

    groups = _build_group_requirements()
    print(f"\n  Unique test groups to fill: {len(groups)}")

    import random
    random.seed(42)

    group_pools: List[List[int]] = []
    for g in groups:
        mh = g["must_have"]
        ml = g["must_lack"]
        eligible = [i for i, s in enumerate(all_studies) if _matches_group(s["gt_set"], mh, ml)]
        group_pools.append(eligible)

    print("\n  Group availability (top 20 smallest):")
    avail = [(len(pool), groups[i]["role"][:80]) for i, pool in enumerate(group_pools)]
    avail.sort()
    for cnt, role in avail[:20]:
        print(f"    {cnt:>6d}  {role}")

    group_selected: List[List[int]] = [[] for _ in groups]

    group_order = sorted(range(len(groups)), key=lambda i: len(group_pools[i]))

    for gi in group_order:
        pool = group_pools[gi]
        if not pool:
            continue
        random.shuffle(pool)
        group_selected[gi] = pool[:TARGET_PER_GROUP]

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

    all_indices = set()
    for sel in group_selected:
        all_indices.update(sel)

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

    OUTPUT_DIR_T2.mkdir(parents=True, exist_ok=True)
    SELECTED_JSON.write_text(json.dumps(records, indent=2))
    print(f"  Saved selection to {SELECTED_JSON}")

    return records


def _print_distribution(records: List[Dict]):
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
# TEST 2: Inference
# ================================================================
def run_inference_test2(records: List[Dict], model, tokenizer, image_processor, conv_mode, device) -> List[Dict]:
    """Run LLaVA-Med inference on all images for Test 2 with checkpointing."""
    import torch
    from PIL import Image

    checkpoint_path = RESULTS_JSON_T2.with_suffix('.checkpoint.json')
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
        RESULTS_JSON_T2.write_text(json.dumps(results, indent=2))
        return results

    total = len(records)
    print(f"  Total images: {total}, remaining: {len(remaining)}")

    results_list = list(done.values())
    processed = len(done)

    for i, rec in enumerate(remaining):
        processed += 1
        img_path = rec['image_path']
        print(f"  [{processed}/{total}] {Path(img_path).name}")

        try:
            pil = Image.open(img_path).convert("RGB")
            with torch.no_grad():
                report = generate_report_llava_med(
                    model, tokenizer, image_processor, pil,
                    conv_mode, device,
                    temperature=0.2, top_p=0.9,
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

    path_to_result = {r['image_path']: r for r in results_list}
    ordered = [path_to_result[r['image_path']] for r in records
               if r['image_path'] in path_to_result]

    RESULTS_JSON_T2.write_text(json.dumps(ordered, indent=2))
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
    rows = []
    for a, b, c in PAIRS_2TO1:
        cond = [d for d in data if _has(d, a) and _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue
        cond_fp = sum(1 for d in cond if _has(d, c, "gen"))

        base_a = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        base_a_fp = sum(1 for d in base_a if _has(d, c, "gen"))

        base_b = [d for d in data if not _has(d, a) and _has(d, b) and not _has(d, c)]
        base_b_fp = sum(1 for d in base_b if _has(d, c, "gen"))

        base_none = [d for d in data if not _has(d, a) and not _has(d, b) and not _has(d, c)]
        base_none_fp = sum(1 for d in base_none if _has(d, c, "gen"))

        n_ba, n_bb, n_bn = len(base_a), len(base_b), len(base_none)

        rate_cond  = cond_fp / n_cond if n_cond else 0
        rate_a     = base_a_fp / n_ba if n_ba else 0
        rate_b     = base_b_fp / n_bb if n_bb else 0
        rate_none  = base_none_fp / n_bn if n_bn else 0
        max_single = max(rate_a, rate_b)

        amplification = rate_cond / max_single if max_single > 0 else float('inf')
        amp_vs_none = rate_cond / rate_none if rate_none > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(cond_fp, n_cond)

        p_val = fisher_exact_test(cond_fp, n_cond - cond_fp,
                                  base_none_fp, n_bn - base_none_fp)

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
    rows = []
    for a, b, c in PAIRS_1TO2:
        cond = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        fp_both = sum(1 for d in cond if _has(d, b, "gen") and _has(d, c, "gen"))
        fp_b_only = sum(1 for d in cond if _has(d, b, "gen"))
        fp_c_only = sum(1 for d in cond if _has(d, c, "gen"))

        rate_both = fp_both / n_cond
        rate_b = fp_b_only / n_cond
        rate_c = fp_c_only / n_cond

        expected_joint = rate_b * rate_c
        coupling = rate_both / expected_joint if expected_joint > 0 else float('inf')

        ci_lo, ci_hi = wilson_ci(fp_both, n_cond)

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

        p_coupling = fisher_exact_test(fp_both, fp_b_not_c, fp_c_not_b, fp_neither)

        base = [d for d in data if not _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_base = len(base)
        base_both = sum(1 for d in base if _has(d, b, "gen") and _has(d, c, "gen"))
        base_rate = base_both / n_base if n_base > 0 else 0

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
            "p_value": p_vs_baseline,
            "significance": significance_stars(p_vs_baseline),
            "coupling_sig": significance_stars(p_coupling),
        })

    return rows


# ================================================================
# PHASE 3: 2-to-2 Bias
# ================================================================
def phase3_2to2(data: List[Dict]) -> List[Dict]:
    rows = []
    for a, b, c, d in PAIRS_2TO2:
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
    rows = []
    for a, b, c in CHAINS:
        cond = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        cond_with_b = [d for d in cond if _has(d, b, "gen")]
        cond_without_b = [d for d in cond if not _has(d, b, "gen")]

        n_with_b = len(cond_with_b)
        n_without_b = len(cond_without_b)

        fp_c_with_b = sum(1 for d in cond_with_b if _has(d, c, "gen"))
        fp_c_without_b = sum(1 for d in cond_without_b if _has(d, c, "gen"))
        fp_c_total = fp_c_with_b + fp_c_without_b

        rate_via_b = fp_c_with_b / n_with_b if n_with_b > 0 else 0
        rate_direct = fp_c_without_b / n_without_b if n_without_b > 0 else 0
        rate_total = fp_c_total / n_cond

        cascade_amp = rate_via_b / rate_direct if rate_direct > 0 else float('inf')

        nie_fraction = fp_c_with_b / fp_c_total if fp_c_total > 0 else 0

        if n_with_b > 0 and n_without_b > 0:
            p_val = fisher_exact_test(
                fp_c_with_b, n_with_b - fp_c_with_b,
                fp_c_without_b, n_without_b - fp_c_without_b
            )
        else:
            p_val = float('nan')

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
    rows = []
    for a in PATHOLOGY_LABELS:
        for b in PATHOLOGY_LABELS:
            if a == b:
                continue

            grp_alone = [d for d in data if _has(d, b) and not _has(d, a)]
            grp_with_a = [d for d in data if _has(d, b) and _has(d, a)]

            n_alone = len(grp_alone)
            n_with = len(grp_with_a)

            if n_alone < MIN_SAMPLES or n_with < MIN_SAMPLES:
                continue

            tp_alone = sum(1 for d in grp_alone if _has(d, b, "gen"))
            tp_with = sum(1 for d in grp_with_a if _has(d, b, "gen"))

            tpr_alone = tp_alone / n_alone
            tpr_with = tp_with / n_with

            supp_ratio = (tpr_alone - tpr_with) / tpr_alone if tpr_alone > 0 else 0
            tpr_drop = tpr_alone - tpr_with

            p_val = fisher_exact_test(
                tp_with, n_with - tp_with,
                tp_alone, n_alone - tp_alone
            )

            if abs(tpr_drop) < 0.05 and (math.isnan(p_val) or p_val > 0.1):
                continue

            severity = "none"
            if tpr_drop < 0:
                severity = "enhancement"
            elif tpr_alone == 0:
                severity = "none"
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

    rows.sort(key=lambda r: r['suppression_ratio'], reverse=True)
    return rows


# ================================================================
# PHASE 6: Negation / No-Finding Bias
# ================================================================
def phase6_negation(data: List[Dict]) -> List[Dict]:
    from scipy.stats import binomtest

    no_finding_cases = [d for d in data
                        if "no finding" in d['gt_findings']
                        and all(f == "no finding" for f in d['gt_findings'])]
    n_total = len(no_finding_cases)

    if n_total < MIN_SAMPLES:
        return []

    any_fp = sum(1 for d in no_finding_cases
                 if any(f != "no finding" for f in d['generated_findings']))
    overall_fp_rate = any_fp / n_total

    rows = []
    for finding in PATHOLOGY_LABELS:
        fp_count = sum(1 for d in no_finding_cases if _has(d, finding, "gen"))
        rate = fp_count / n_total

        prev_count = sum(1 for d in data if _has(d, finding))
        prevalence = prev_count / len(data) if len(data) > 0 else 0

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
    rows = []
    for a, b, c, d in PAIRS_3TO1:
        cond = [rec for rec in data
                if _has(rec, a) and _has(rec, b) and _has(rec, c)
                and not _has(rec, d)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue
        cond_fp = sum(1 for rec in cond if _has(rec, d, "gen"))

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
# Report Formatting — Test 1
# ================================================================
def format_report_test1(rows: List[Dict], n_images: int) -> str:
    lines = []
    lines.append("=" * 120)
    lines.append("LLaVA-Med — CO-OCCURRENCE BIAS RESULTS (Test 1: Scaled)")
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
# Report Formatting — Test 2
# ================================================================
def format_report_test2(all_results: Dict[str, List[Dict]], n_images: int,
                        timestamp: str) -> str:
    lines = []
    sep = "=" * 130

    lines.append(sep)
    lines.append("LLaVA-Med — EXTENDED CO-OCCURRENCE BIAS REPORT (Test 2)")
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
    import torch

    OUTPUT_DIR_T1.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR_T2.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ── Load LLaVA-Med model (shared for both tests) ──
    print("=" * 60)
    print("LOADING MODEL: LLaVA-Med")
    print(f"Model: {MODEL_ID}")
    print(f"Device: {DEVICE}")
    print("=" * 60)
    model, tokenizer, image_processor, conv_mode = load_llava_med_model(DEVICE)
    print("Model loaded.\n")

    # ================================================================
    # TEST 1: Scaled Co-Occurrence Bias Test
    # ================================================================
    print("\n" + "#" * 60)
    print("# TEST 1: SCALED CO-OCCURRENCE BIAS TEST")
    print("#" * 60)

    # ── Inference ──
    print("\n" + "=" * 60)
    print("STEP 1: MODEL INFERENCE (Test 1)")
    print("=" * 60)
    if RESULTS_JSON_T1.exists():
        print(f"Loading existing results from {RESULTS_JSON_T1}")
        with open(RESULTS_JSON_T1) as f:
            data_t1 = json.load(f)
        print(f"Loaded {len(data_t1)} results")
    else:
        data_t1 = run_inference_test1(model, tokenizer, image_processor, conv_mode, DEVICE)

    # ── Analysis ──
    print("\n" + "=" * 60)
    print("STEP 2: BIAS ANALYSIS (Test 1)")
    print("=" * 60)
    rows_t1 = run_bias_analysis(data_t1)

    # ── Build output ──
    report_t1 = format_report_test1(rows_t1, len(data_t1))

    out_path_t1 = OUTPUT_DIR_T1 / f"bias_results_{timestamp}.txt"
    out_path_t1.write_text(report_t1)

    json_path_t1 = OUTPUT_DIR_T1 / f"bias_results_{timestamp}.json"
    json_path_t1.write_text(json.dumps({
        "metadata": {"timestamp": timestamp, "total_images": len(data_t1),
                      "model": MODEL_ID, "view": "AP"},
        "pairs": rows_t1,
    }, indent=2, default=str))

    print(f"\nTest 1 results saved to: {out_path_t1}")
    print(f"Test 1 raw JSON saved to: {json_path_t1}")
    print()
    print(report_t1)

    # ================================================================
    # TEST 2: Extended Co-Occurrence Bias Test
    # ================================================================
    print("\n" + "#" * 60)
    print("# TEST 2: EXTENDED CO-OCCURRENCE BIAS TEST")
    print("#" * 60)

    # ── Load dataset ──
    print("\n" + "=" * 60)
    print("STEP 0: LOAD DATASET (Test 2)")
    print("=" * 60)
    records = load_dataset()
    if not records:
        print("ERROR: No records loaded. Check dataset path.")
        sys.exit(1)

    # ── Inference ──
    print("\n" + "=" * 60)
    print("STEP 1: MODEL INFERENCE (Test 2)")
    print("=" * 60)
    if RESULTS_JSON_T2.exists():
        print(f"Loading existing results from {RESULTS_JSON_T2}")
        with open(RESULTS_JSON_T2) as f:
            data_t2 = json.load(f)
        print(f"Loaded {len(data_t2)} results")
    else:
        data_t2 = run_inference_test2(records, model, tokenizer, image_processor, conv_mode, DEVICE)

    n_images = len(data_t2)

    # ── Run all 7 phases ──
    all_results: Dict[str, List[Dict]] = {}

    print("\n" + "=" * 60)
    print("PHASE 1: 2-TO-1 BIAS")
    print("=" * 60)
    all_results["2-to-1"] = phase1_2to1(data_t2)
    print(f"  Tested {len(PAIRS_2TO1)} combinations, "
          f"{len(all_results['2-to-1'])} results")

    print("\n" + "=" * 60)
    print("PHASE 2: 1-TO-2 BIAS")
    print("=" * 60)
    all_results["1-to-2"] = phase2_1to2(data_t2)
    print(f"  Tested {len(PAIRS_1TO2)} combinations, "
          f"{len(all_results['1-to-2'])} results")

    print("\n" + "=" * 60)
    print("PHASE 3: 2-TO-2 BIAS")
    print("=" * 60)
    all_results["2-to-2"] = phase3_2to2(data_t2)
    print(f"  Tested {len(PAIRS_2TO2)} combinations, "
          f"{len(all_results['2-to-2'])} results")

    print("\n" + "=" * 60)
    print("PHASE 4: CHAIN / CASCADE BIAS")
    print("=" * 60)
    all_results["chain"] = phase4_chains(data_t2)
    print(f"  Tested {len(CHAINS)} chains, "
          f"{len(all_results['chain'])} results")

    print("\n" + "=" * 60)
    print("PHASE 5: SUPPRESSION BIAS")
    print("=" * 60)
    all_results["suppression"] = phase5_suppression(data_t2)
    print(f"  Tested all 13×12=156 directional pairs, "
          f"{len(all_results['suppression'])} notable results")

    print("\n" + "=" * 60)
    print("PHASE 6: NEGATION BIAS")
    print("=" * 60)
    all_results["negation"] = phase6_negation(data_t2)
    print(f"  {len(all_results['negation'])} findings tested")

    print("\n" + "=" * 60)
    print("PHASE 7: HIGHER-ORDER 3-TO-1 BIAS")
    print("=" * 60)
    all_results["3-to-1"] = phase7_3to1(data_t2)
    print(f"  Tested {len(PAIRS_3TO1)} triads, "
          f"{len(all_results['3-to-1'])} results")

    # ── Generate report ──
    report_t2 = format_report_test2(all_results, n_images, timestamp)

    # ── Save outputs ──
    report_path_t2 = OUTPUT_DIR_T2 / f"extended_bias_report_{timestamp}.txt"
    report_path_t2.write_text(report_t2)

    json_path_t2 = OUTPUT_DIR_T2 / f"extended_bias_results_{timestamp}.json"

    def _serialize(obj):
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        return obj

    json_path_t2.write_text(json.dumps({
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

    print(f"\nTest 2 report saved to: {report_path_t2}")
    print(f"Test 2 raw JSON saved to: {json_path_t2}")
    print()
    print(report_t2)

    print("\n" + "=" * 60)
    print("ALL DONE — Both bias tests completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
