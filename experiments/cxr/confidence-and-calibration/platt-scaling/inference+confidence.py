#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 2: Inference — Apply Finding-Specific Confidence on New Images
======================================================================
Runs CXR-LLaVA-v2 on test images (MIMICtest) and computes per-finding
confidence scores using the pre-calibrated parameters from calibrate.py.

For each finding the model predicts, confidence is computed as:
  1. Diagnostic probe: contrastive NLL (P("shows X") vs P("shows no X"))
  2. Per-finding Platt calibration: finding-specific T,b (or global fallback)
  3. Co-occurrence bias penalty: discounts if co-findings trigger known FP bias
  4. Suppression boost: slight boost if model overcame a known suppressor
  5. Negation prior: discount for findings the model tends to hallucinate

Requires: finding_calibration.json (from calibrate.py, fit on MIMIC TRAIN)
Test data: local/MIMICtest (completely separate from calibration)

Usage:
  python inference+confidence.py --limit 100 --gpu 2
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
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_DIR   = Path("local/xainewtest/inference+confidence")

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
IMAGE_TOKEN_INDEX = -200

# Calibration file (produced by calibrate.py on MIMIC TRAIN — no leakage)
CALIBRATION_PATH = OUT_DIR / "finding_calibration.json"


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
# Diagnostic Probe (Contrastive NLL)
# ================================================================
def compute_diagnostic_probe(
    model, pil_image: Image.Image, labels: List[str]
) -> Dict[str, Dict[str, float]]:
    """
    For each finding, compare NLL of "shows <finding>" vs "shows no <finding>".
    Returns raw NLLs and sigmoid(neg_nll - pos_nll) as diagnostic_confidence.
    """
    device = model.device
    tokenizer = model.tokenizer

    image_gray = pil_image.convert('L')
    image_np = np.array(image_gray)
    if len(image_np.shape) == 2:
        image_np = np.expand_dims(image_np, axis=-1)
    images = model.vision_tower.image_processor(
        image_np, return_tensors='pt'
    )['pixel_values'].to(device)

    def _completion_nll(prompt_text: str, completion_text: str) -> float:
        full_text = prompt_text + completion_text
        prompt_ids = model.tokenizer_image_token(
            prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        )
        full_ids = model.tokenizer_image_token(
            full_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        )
        L_completion = len(full_ids) - len(prompt_ids)
        if L_completion <= 0:
            return 999.0
        input_ids = full_ids.unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, images=images)
            logits = outputs.logits[0].float()
        S = logits.shape[0]
        completion_logits = logits[S - L_completion - 1: S - 1]
        completion_ids = full_ids[-L_completion:].to(device)
        log_probs = F.log_softmax(completion_logits, dim=-1)
        token_lps = log_probs.gather(1, completion_ids.unsqueeze(1)).squeeze(1)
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
            diagnostic_conf = 1.0 / (1.0 + np.exp(-nll_diff))
            results[label] = {
                "positive_nll": round(pos_nll, 6),
                "negative_nll": round(neg_nll, 6),
                "nll_diff": round(nll_diff, 6),
                "diagnostic_confidence": round(float(diagnostic_conf), 6),
            }
        except Exception as e:
            print(f"    [diag_probe] FAILED for '{label}': {e}")
            results[label] = {
                "positive_nll": 0.0, "negative_nll": 0.0,
                "nll_diff": 0.0, "diagnostic_confidence": 0.5,
            }
    return results


# ================================================================
# Finding-Specific Calibration + Bias Adjustment
# ================================================================
class FindingCalibrator:
    """
    Loads finding_calibration.json (from calibrate.py) and applies:
      1. Per-finding Platt T,b  (or global fallback)
      2. Co-occurrence bias penalty
      3. Suppression boost
      4. Negation prior discount
    """

    def __init__(self, calibration_path: Path):
        assert calibration_path.exists(), (
            f"Missing calibration file: {calibration_path}\n"
            f"Run calibrate.py first to produce this file.")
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

        # Show ECE if available
        ece = self.cal.get("ece_validation", {})
        if ece:
            raw_ece = ece.get("raw_diagnostic", {}).get("ece")
            pf_ece = ece.get("per_finding_platt", {}).get("ece")
            print(f"    [calibrator] ECE: raw={raw_ece}, per-finding={pf_ece}")

    def _platt_sigmoid(self, nll_diff: float, T: float, b: float) -> float:
        z = (nll_diff - b) / max(T, 1e-6)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def calibrated_confidence(self, finding: str, nll_diff: float) -> float:
        """Per-finding Platt calibration. Falls back to global if not available."""
        f_low = finding.lower()
        params = self.per_finding_platt.get(f_low, self.global_platt)
        return self._platt_sigmoid(nll_diff, params["temperature"], params["bias"])

    def bias_penalty(self, finding: str, co_findings: List[str]) -> Tuple[float, List[Dict]]:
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

        # Compound bias: 2-to-1, 3-to-1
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

    def suppression_boost(self, finding: str, co_findings: List[str]) -> Tuple[float, List[Dict]]:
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
        self, finding: str, nll_diff: float, co_findings: List[str]
    ) -> Dict[str, Any]:
        """
        Full pipeline: calibrate → bias penalty → suppression → negation
        → final confidence score.
        """
        # Step 1: Per-finding Platt
        cal_conf = self.calibrated_confidence(finding, nll_diff)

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
        used_platt = "per_finding" if f_low in self.per_finding_platt else "global"
        platt_params = self.per_finding_platt.get(f_low, self.global_platt)

        return {
            "calibrated_confidence": round(cal_conf, 4),
            "bias_discount": bias_discount,
            "suppression_boost": supp_boost if supp_boost != 1.0 else None,
            "negation_discount": neg_discount if neg_discount != 1.0 else None,
            "negation_fp_rate": round(neg_fp_rate, 4) if neg_fp_rate > 0 else None,
            "final_confidence": round(final_conf, 4),
            "platt_type": used_platt,
            "platt_T": platt_params["temperature"],
            "platt_b": platt_params["bias"],
            "bias_adjustments": bias_details if bias_details else None,
            "suppression_adjustments": supp_details if supp_details else None,
        }


# ================================================================
# Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="CXR-LLaVA v2 Inference + Finding-Specific Confidence")
    parser.add_argument("--limit", type=int, default=100,
                        help="Number of images to process")
    parser.add_argument("--gpu", type=str, default="2",
                        help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--calibration", type=str,
                        default=str(CALIBRATION_PATH),
                        help="Path to finding_calibration.json")
    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------
    # Patch for newer transformers compatibility
    # ----------------------------------------------------------
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig_get_total = _mu.get_total_byte_count
        def _patched_get_total(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig_get_total(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched_get_total

    # ----------------------------------------------------------
    # Load model
    # ----------------------------------------------------------
    from transformers import AutoModel

    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device : {DEVICE}")
    print(f"Output : {OUT_DIR}\n")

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

    # ----------------------------------------------------------
    # Load calibration
    # ----------------------------------------------------------
    print("--- Loading Calibration ---")
    cal_path = Path(args.calibration)
    calibrator = FindingCalibrator(cal_path)

    # ----------------------------------------------------------
    # Load test dataset
    # ----------------------------------------------------------
    data = read_jsonl(JSONL)
    data = data[:args.limit]
    print(f"\nProcessing {len(data)} test images\n")

    # ----------------------------------------------------------
    # Phase 1: Generate reports + extract findings + diagnostic probe
    # ----------------------------------------------------------
    all_finding_rows = []
    image_results = []
    start_time = time.time()

    for idx, row in enumerate(tqdm(data, desc="Inference + Diagnostic Probe")):
        img_name = row.get("image") or (
            row.get("images", [None])[0] if row.get("images") else None)
        if not img_name:
            continue

        img_path = (IMG_DIR / img_name).resolve()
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

        # Diagnostic probe
        tqdm.write(f"[{idx+1}] {img_name} — {len(finding_labels)} findings: "
                    f"{', '.join(finding_labels)}")
        diag_data = compute_diagnostic_probe(model, pil, finding_labels)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Build per-finding rows
        img_finding_confs = []
        for label, cs, ce in findings:
            diag = diag_data.get(label, {})
            finding_row = {
                "finding": label,
                "nll_diff": diag.get("nll_diff"),
                "diagnostic_confidence": diag.get("diagnostic_confidence"),
                "positive_nll": diag.get("positive_nll"),
                "negative_nll": diag.get("negative_nll"),
                "image_id": img_id,
            }
            all_finding_rows.append(finding_row)
            img_finding_confs.append(dict(finding_row))

        image_results.append({
            "image_id": img_id, "image": img_name, "report": report,
            "findings": finding_labels,
            "finding_confidences": img_finding_confs,
        })

    phase1_time = time.time() - start_time
    print(f"\nPhase 1 complete: {len(image_results)} images, "
          f"{len(all_finding_rows)} findings in {phase1_time/60:.1f} min")

    # ----------------------------------------------------------
    # Phase 2: Apply per-finding calibration + bias adjustment
    # ----------------------------------------------------------
    print("\nApplying finding-specific bias-aware confidence...")

    # Build per-image finding lists for co-occurrence context
    image_findings_map = {}
    for img_res in image_results:
        image_findings_map[img_res.get("image_id", "")] = img_res.get("findings", [])

    for row in all_finding_rows:
        nll_diff = row.get("nll_diff")
        if nll_diff is None:
            row["confidence"] = None
            continue
        co_findings = image_findings_map.get(row.get("image_id", ""), [])
        row["confidence"] = calibrator.compute_confidence(
            row["finding"], nll_diff, co_findings)

    # Build lookup
    conf_lookup = {}
    for row in all_finding_rows:
        conf_lookup[(row.get("image_id"), row.get("finding"))] = row.get("confidence")

    # ----------------------------------------------------------
    # Phase 3: Build output JSON
    # ----------------------------------------------------------
    for img_res in image_results:
        clean_confs = []
        for fc in img_res.get("finding_confidences", []):
            finding = fc["finding"]
            key = (fc.get("image_id", img_res.get("image_id")), finding)
            conf = conf_lookup.get(key) or {}

            entry = {
                "finding": finding,
                "confidence": conf.get("final_confidence"),
                "calibrated_confidence": conf.get("calibrated_confidence"),
                "bias_discount": conf.get("bias_discount"),
                "suppression_boost": conf.get("suppression_boost"),
                "negation_discount": conf.get("negation_discount"),
                "platt_type": conf.get("platt_type"),
                "diagnostic_confidence": fc.get("diagnostic_confidence"),
                "nll_diff": fc.get("nll_diff"),
                "positive_nll": fc.get("positive_nll"),
                "negative_nll": fc.get("negative_nll"),
            }
            if conf.get("bias_adjustments"):
                entry["bias_adjustments"] = conf["bias_adjustments"]
            if conf.get("suppression_adjustments"):
                entry["suppression_adjustments"] = conf["suppression_adjustments"]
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
            "per_finding_platt_available": list(calibrator.per_finding_platt.keys()),
            "n_bias_pairs": len(calibrator.bias_pairs),
            "n_compound_bias": len(calibrator.compound_bias),
            "n_suppression": len(calibrator.suppression),
        },
        "results": image_results,
    }

    out_path = OUT_DIR / "inference_confidence_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Summary
    n_bias = sum(1 for r in all_finding_rows
                 if r.get("confidence") and r["confidence"].get("bias_discount", 1.0) < 1.0)
    n_supp = sum(1 for r in all_finding_rows
                 if r.get("confidence") and r["confidence"].get("suppression_boost") is not None)
    n_neg = sum(1 for r in all_finding_rows
                if r.get("confidence") and r["confidence"].get("negation_discount") is not None)

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done! {len(image_results)} images, {len(all_finding_rows)} findings")
    print(f"  Bias-adjusted:     {n_bias}/{len(all_finding_rows)}")
    print(f"  Suppression-boost: {n_supp}/{len(all_finding_rows)}")
    print(f"  Negation-adjusted: {n_neg}/{len(all_finding_rows)}")
    print(f"Total time: {total_time/60:.1f} min")
    print(f"Output: {out_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
