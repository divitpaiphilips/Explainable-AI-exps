#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Finding Confidence Pipeline (No Heatmaps)
====================================================
Computes 5 confidence signals per finding for every image:

  1. Diagnostic Probe Confidence   — contrastive NLL (positive vs negative)
  2. Temperature-Scaled Diagnostic — Platt-calibrated version of (1)
  3. Token Probability             — teacher-forcing per-token log-prob
  4. Calibrated Embedding Softmax  — temperature-scaled softmax over 14 CheXpert
  5. XAI-Weighted Confidence       — patch similarity × attention rollout weights

After all images:
  - Per-finding aggregate statistics (mean, std, median, quartiles)
  - Calibration curves + Expected Calibration Error (ECE)
  - Platt scaling fit (learned temperature + bias on GT labels)

Output:
  <OUT_ROOT>/
      <image_id>/summary.json           — per-image results
      all_findings.jsonl                 — one row per (image, finding)
      per_finding_stats.json             — aggregate confidence stats
      calibration_results.json           — ECE, reliability bins, Platt params
      checkpoint.json                    — for resuming interrupted runs

Usage:
  python findingconfidence.py                   # all images
  python findingconfidence.py --limit 50        # first 50
  python findingconfidence.py --resume          # resume from checkpoint
  python findingconfidence.py --gpu 2           # GPU index
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import re, json, shutil, time, argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_ROOT  = Path("local/xainewtest/confidence")

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# ViT geometry: 512px input / 16px patch -> 32x32 patch grid
NUM_IMAGE_TOKENS = 1024
GRID_SIZE = 32
IMAGE_TOKEN_INDEX = -200

# Attention rollout (used for XAI-weighted confidence)
ATTN_DISCARD_RATIO = 0.1

# Calibration
CALIBRATION_N_BINS = 10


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

def load_image(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")

def get_image_id(p: Path) -> str:
    return p.stem

def _extract_gt_report(row: Dict[str, Any]) -> str:
    conv = row.get("conversation", [])
    for turn in conv:
        if turn.get("from") == "gpt":
            return turn.get("value", "")
    return row.get("answer", row.get("report", row.get("text", "")))


# ================================================================
# Tokeniser & prompt helpers
# ================================================================
SYSTEM_MSG = ("You are a helpful radiologist. Try to interpret chest x ray "
              "image and answer to the question that user provides.")
USER_MSG   = ("<image>\nWrite a radiologic report on the given chest "
              "radiograph, including information about atelectasis, "
              "cardiomegaly, consolidation, pulmonary edema, pleural "
              "effusion, and pneumothorax.\n")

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

def _build_prompt(tokenizer) -> str:
    return (f"{tokenizer.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n"
            f"{USER_MSG.strip()} [/INST]")

def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX,
                          return_tensors=None):
    chunks = prompt.split("<image>")
    input_ids = []
    if chunks and chunks[0]:
        input_ids = tokenizer.encode(chunks[0])
    for chunk in chunks[1:]:
        input_ids.append(image_token_index)
        if chunk:
            input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))
    if return_tensors == "pt":
        return torch.tensor(input_ids, dtype=torch.long)
    return input_ids


# ================================================================
# Vision encoding helpers
# ================================================================
def _preprocess_image(pil_image: Image.Image, device, dtype):
    from torchvision import transforms
    gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.5], [0.5])])
    return tf(gray).unsqueeze(0).to(device, dtype=dtype)

def _vit_forward_from_conv(model, conv_out: torch.Tensor):
    """ViT forward from post-conv1 feature map (no gradient). Returns (patches, gh, gw)."""
    vt = model.vision_tower
    grid_h, grid_w = conv_out.shape[-2], conv_out.shape[-1]
    with torch.no_grad():
        x = conv_out.reshape(conv_out.shape[0], conv_out.shape[1], -1).permute(0, 2, 1)
        if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
            cls = vt.class_embedding.to(x.dtype)
            if cls.dim() == 1:
                cls = cls.unsqueeze(0).unsqueeze(0)
            x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
        if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
            pe = vt.positional_embedding.to(x.dtype)
            x = x + pe[:x.shape[1]]
        x = vt.ln_pre(x)
        x = x.permute(1, 0, 2)
        for block in vt.transformer.resblocks:
            res = x
            x_ln = block.ln_1(x)
            ao, _ = block.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + block.mlp(block.ln_2(x))
        x = x.permute(1, 0, 2)
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)
        P = grid_h * grid_w
        patches = x[:, 1:1 + P, :]
    return patches, grid_h, grid_w


# ================================================================
# Projector & embedding helpers
# ================================================================
def _get_projector(model) -> Optional[nn.Module]:
    proj = getattr(model, "vision_proj", None) or getattr(model, "mm_projector", None)
    if proj is not None:
        return proj
    for name, module in model.named_modules():
        if "proj" in name.lower() and isinstance(module, (nn.Linear, nn.Sequential)):
            return module
    return None

def _get_finding_embedding(model, label: str) -> torch.Tensor:
    ids = model.tokenizer.encode(label, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        emb = model.llama.embed_tokens(ids).mean(dim=1)[0].float()
    return emb.cpu().detach()


# ================================================================
# Lightweight cache (ViT + projector output, no RISE masks)
# ================================================================
@dataclass
class EmbCache:
    model: Any
    projector: nn.Module
    base_proj_patches: torch.Tensor   # (1, P, D_llm) — for XAI-weighted conf
    base_mean_norm: torch.Tensor      # (D_llm,)       — for calibrated embedding
    base_conv: torch.Tensor           # (1, D_vit, gh, gw) — for attention rollout
    grid_h: int
    grid_w: int

def precompute_embedding_cache(model, pil_image: Image.Image,
                               projector: nn.Module) -> EmbCache:
    """Single ViT + projector forward pass (~0.2s). No RISE masks."""
    device, dtype = model.device, model.dtype
    pix = _preprocess_image(pil_image, device, dtype)
    vt = model.vision_tower
    expected = vt.conv1.weight.dtype
    pix_cast = pix.to(expected) if pix.dtype != expected else pix
    with torch.no_grad():
        base_conv = vt.conv1(pix_cast)
    patches, gh, gw = _vit_forward_from_conv(model, base_conv)
    proj_dtype = next(projector.parameters()).dtype
    with torch.no_grad():
        base_proj = projector(patches.to(proj_dtype)).float()         # (1, P, D_llm)
        base_mean = F.normalize(base_proj.mean(dim=1), dim=-1)[0]    # (D,)
    return EmbCache(
        model=model, projector=projector,
        base_proj_patches=base_proj.cpu(),
        base_mean_norm=base_mean.cpu(),
        base_conv=base_conv.cpu(),
        grid_h=gh, grid_w=gw,
    )


# ================================================================
# Attention Rollout (lightweight, for XAI-weighted confidence)
# ================================================================
def compute_attention_rollout(model, emb_cache: EmbCache,
                              discard_ratio: float = ATTN_DISCARD_RATIO
                              ) -> Optional[np.ndarray]:
    """
    Attention rollout over ViT layers → (gh, gw) map of where model looked.
    Returns at patch-grid resolution (not pixel resolution).
    """
    try:
        vt = model.vision_tower
        device = model.device
        expected = vt.conv1.weight.dtype
        base_conv = emb_cache.base_conv.to(device=device, dtype=expected)
        gh, gw = emb_cache.grid_h, emb_cache.grid_w
        P = gh * gw

        with torch.no_grad():
            x = base_conv.reshape(1, base_conv.shape[1], -1).permute(0, 2, 1)
            if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
                cls_emb = vt.class_embedding.to(x.dtype)
                if cls_emb.dim() == 1:
                    cls_emb = cls_emb.unsqueeze(0).unsqueeze(0)
                x = torch.cat([cls_emb.expand(x.shape[0], -1, -1), x], dim=1)
            if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
                pe = vt.positional_embedding.to(x.dtype)
                x = x + pe[:x.shape[1]]
            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)  # (S, 1, D)

        S = x.shape[0]
        attn_weights_list = []
        with torch.no_grad():
            for block in vt.transformer.resblocks:
                res = x
                x_ln = block.ln_1(x)
                ao, aw = block.attn(
                    x_ln, x_ln, x_ln,
                    need_weights=True, average_attn_weights=True
                )
                x = res + ao
                x = x + block.mlp(block.ln_2(x))
                attn_weights_list.append(aw.detach().float())

        rollout = torch.eye(S, dtype=torch.float32, device=device).unsqueeze(0)
        for aw in attn_weights_list:
            if discard_ratio > 0:
                flat = aw.view(-1)
                k = max(1, int(flat.numel() * discard_ratio))
                threshold = flat.kthvalue(k).values.item()
                aw = aw.clone()
                aw[aw < threshold] = 0.0
            aw = aw / (aw.sum(dim=-1, keepdim=True) + 1e-12)
            aw = 0.5 * aw + 0.5 * torch.eye(S, device=device).unsqueeze(0)
            rollout = torch.bmm(aw, rollout)

        cls_attn = rollout[0, 0, 1:1 + P].cpu().numpy()
        cls_attn = cls_attn - cls_attn.min()
        if cls_attn.max() > 0:
            cls_attn = cls_attn / cls_attn.max()

        return cls_attn.reshape(gh, gw)

    except Exception as e:
        print(f"    [attn_rollout] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ================================================================
# XAI-Weighted Confidence (uses attention rollout, not full heatmaps)
# ================================================================
def xai_weighted_confidence(emb_cache: EmbCache, model, label: str,
                            attn_map: np.ndarray) -> float:
    """
    Per-patch cosine similarity between projected image patches and the finding
    embedding, weighted by attention rollout map. Answers: does the model's
    attention focus on regions that encode this finding?
    """
    device = model.device
    gh, gw = emb_cache.grid_h, emb_cache.grid_w

    text_emb = _get_finding_embedding(model, label).to(device)
    text_dir = F.normalize(text_emb.unsqueeze(0), dim=-1)

    base_proj = emb_cache.base_proj_patches.to(device)
    patch_sims = (F.normalize(base_proj, dim=-1)
                  * text_dir.unsqueeze(1)).sum(dim=-1)
    patch_sims = patch_sims[0].reshape(gh, gw)

    hm_grid = torch.from_numpy(attn_map).float().to(device)
    hm_grid = hm_grid / (hm_grid.sum() + 1e-8)

    return (patch_sims * hm_grid).sum().item()


# ================================================================
# Confidence 1: Diagnostic Probe (Contrastive NLL)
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
# Confidence 2: Token Probability (Teacher Forcing)
# ================================================================
def _find_subseq(seq: list, subseq: list) -> int:
    n, m = len(seq), len(subseq)
    for i in range(n - m + 1):
        if seq[i:i + m] == subseq:
            return i
    return -1

def compute_token_probability(
    model, pil_image: Image.Image, report: str,
    findings: List[Tuple[str, int, int]]
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """
    Teacher-forcing forward pass to get per-token probabilities.
    Returns per-finding token confidence + report-level mean token prob.
    """
    device = model.device
    tokenizer = model.tokenizer

    chat = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": USER_MSG}
    ]
    prompt = model.apply_chat_template(chat)
    prompt_ids = model.tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    )
    report_token_ids = tokenizer.encode(report, add_special_tokens=False)
    report_ids = torch.tensor(report_token_ids, dtype=torch.long)
    L_report = len(report_ids)
    full_ids = torch.cat([prompt_ids, report_ids]).unsqueeze(0).to(device)

    image_gray = pil_image.convert('L')
    image_np = np.array(image_gray)
    if len(image_np.shape) == 2:
        image_np = np.expand_dims(image_np, axis=-1)
    images = model.vision_tower.image_processor(
        image_np, return_tensors='pt'
    )['pixel_values'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=full_ids, images=images)
        logits = outputs.logits

    report_logits = logits[0, -(L_report + 1):-1, :].float()
    report_log_probs = F.log_softmax(report_logits, dim=-1)
    report_ids_gpu = report_ids.to(device)
    per_token_lp = report_log_probs.gather(
        1, report_ids_gpu.unsqueeze(1)
    ).squeeze(1).cpu()
    per_token_prob = per_token_lp.exp()
    report_mean_lp = per_token_lp.mean().item()
    report_mean_prob = float(np.exp(report_mean_lp))

    decoded_full = tokenizer.decode(report_token_ids)
    token_char_ends = []
    for ti in range(L_report):
        prefix_text = tokenizer.decode(report_token_ids[:ti + 1])
        token_char_ends.append(len(prefix_text))
    decoded_lower = decoded_full.lower()

    results = {}
    for (label, char_start, char_end) in findings:
        finding_text = report[char_start:char_end]
        tok_start, tok_end = None, None

        finding_lower = finding_text.lower()
        dec_pos = decoded_lower.find(finding_lower)
        if dec_pos >= 0:
            dec_end = dec_pos + len(finding_lower)
            for ti in range(L_report):
                if tok_start is None and token_char_ends[ti] > dec_pos:
                    tok_start = ti
                if token_char_ends[ti] >= dec_end:
                    tok_end = ti + 1
                    break

        if tok_start is None or tok_end is None:
            search_terms = [finding_text]
            if label.lower() != finding_text.lower():
                search_terms.append(label)
            for term in search_terms:
                for prefix in [" ", ""]:
                    fids = tokenizer.encode(prefix + term, add_special_tokens=False)
                    idx = _find_subseq(report_token_ids, fids)
                    if idx >= 0:
                        tok_start, tok_end = idx, idx + len(fids)
                        break
                if tok_start is not None:
                    break

        if tok_start is not None and tok_end is not None and tok_end > tok_start:
            span_lp = per_token_lp[tok_start:tok_end]
            span_prob = per_token_prob[tok_start:tok_end]
            mean_prob = float(np.exp(span_lp.mean().item()))
            min_prob = float(span_prob.min().item())
        else:
            mean_prob = report_mean_prob
            min_prob = float(per_token_prob.min().item())

        # Sentence-level probability
        sent_start_char = max(0, report.rfind('.', 0, char_start) + 1)
        sent_end_char = report.find('.', char_end)
        if sent_end_char < 0:
            sent_end_char = len(report)
        else:
            sent_end_char += 1
        sent_text = report[sent_start_char:sent_end_char].strip()
        sent_tok_start, sent_tok_end = 0, L_report
        _sent_start_found = False
        if sent_text:
            s_lower = sent_text.lower()
            s_pos = decoded_lower.find(s_lower[:min(30, len(s_lower))])
            if s_pos >= 0:
                for ti in range(L_report):
                    if not _sent_start_found and token_char_ends[ti] > s_pos:
                        sent_tok_start = ti
                        _sent_start_found = True
                    if token_char_ends[ti] >= s_pos + len(s_lower):
                        sent_tok_end = min(ti + 1, L_report)
                        break
        sent_lp = per_token_lp[sent_tok_start:sent_tok_end]
        sentence_prob = float(np.exp(sent_lp.mean().item())) if len(sent_lp) > 0 else mean_prob

        results[label] = {
            "mean_token_prob": round(mean_prob, 6),
            "min_token_prob": round(min_prob, 6),
            "sentence_prob": round(sentence_prob, 6),
        }

    return results, report_mean_prob


# ================================================================
# Confidence 3: Calibrated Embedding (Softmax over 14 CheXpert)
# ================================================================
def compute_calibrated_embedding(
    model, emb_cache: EmbCache, labels: List[str],
    temperature: float = 0.05
) -> Dict[str, Dict[str, float]]:
    """
    Cosine similarity between mean projected image embedding and all 14
    CheXpert label embeddings, then temperature-scaled softmax.
    """
    device = model.device
    base_mean = emb_cache.base_mean_norm.to(device)

    all_sims = {}
    for chex_label in CHEXPERT_LABELS:
        text_emb = _get_finding_embedding(model, chex_label).to(device)
        text_dir = F.normalize(text_emb.unsqueeze(0), dim=-1)[0]
        sim = (base_mean * text_dir).sum().item()
        all_sims[chex_label.lower()] = sim

    sim_keys = list(all_sims.keys())
    sim_values = [all_sims[k] for k in sim_keys]
    sim_tensor = torch.tensor(sim_values, dtype=torch.float32) / temperature
    softmax_probs = F.softmax(sim_tensor, dim=0)
    prob_dict = {k: float(softmax_probs[i]) for i, k in enumerate(sim_keys)}

    sim_arr = np.array(sim_values, dtype=np.float32)
    mean_sim, std_sim = float(sim_arr.mean()), float(sim_arr.std()) + 1e-8

    results = {}
    for label in labels:
        label_lower = label.lower()
        softmax_prob = prob_dict.get(label_lower, 0.0)
        z_score = (all_sims.get(label_lower, 0.0) - mean_sim) / std_sim
        sigmoid_conf = 1.0 / (1.0 + np.exp(-z_score))
        results[label] = {
            "softmax_prob": round(softmax_prob, 6),
            "sigmoid_confidence": round(float(sigmoid_conf), 6),
        }
    return results


# ================================================================
# Disagreement Score
# ================================================================
def compute_disagreement_score(diag_conf, tok_prob, softmax_prob) -> Optional[float]:
    """
    Standard deviation of the 3 main confidence metrics.

    All three are [0,1] but measure different things:
      - diagnostic_confidence: does the model prefer "shows X" over "no X"?
      - token_probability:     how fluently does it generate the finding text?
      - calibrated_softmax:    how well does the image embedding match this finding?

    High disagreement (>0.2) means the metrics conflict — e.g. the model writes
    the finding fluently (high token prob) but the image embedding doesn't
    support it (low softmax). This flags findings where confidence is unreliable.

    Low disagreement (<0.1) means all signals agree — confidence is trustworthy
    regardless of whether it's high or low.
    """
    vals = [v for v in [diag_conf, tok_prob, softmax_prob] if v is not None]
    if len(vals) < 2:
        return None
    return round(float(np.std(vals)), 6)


# ================================================================
# Platt Scaling (Temperature-Scaled Diagnostic Probe)
# ================================================================
def fit_platt_scaling(all_rows: List[Dict]) -> Dict[str, float]:
    """
    Fit Platt scaling: learn temperature T and bias b such that
      calibrated = sigmoid( (nll_diff - b) / T )
    minimizes log-loss against GT labels.

    Uses simple grid search (no scipy dependency). If you have scipy,
    this could use L-BFGS, but grid search is fine for 1D+1D.

    Returns {"temperature": T, "bias": b} or None if insufficient data.
    """
    # Collect (nll_diff, gt_label) pairs where GT is available
    pairs = []
    for row in all_rows:
        nll_diff = row.get("nll_diff")
        gt_match = row.get("gt_match")
        if nll_diff is not None and gt_match is not None:
            pairs.append((nll_diff, 1.0 if gt_match else 0.0))

    if len(pairs) < 20:
        print(f"    [platt] Insufficient data ({len(pairs)} pairs, need >= 20)")
        return None

    nll_diffs = np.array([p[0] for p in pairs], dtype=np.float64)
    labels = np.array([p[1] for p in pairs], dtype=np.float64)

    def _log_loss(T, b):
        z = (nll_diffs - b) / max(T, 1e-6)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    best_loss = float('inf')
    best_T, best_b = 1.0, 0.0

    for T in np.arange(0.1, 5.1, 0.1):
        for b in np.arange(-3.0, 3.1, 0.1):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    # Fine-tune around best
    for T in np.arange(max(0.01, best_T - 0.15), best_T + 0.15, 0.01):
        for b in np.arange(best_b - 0.15, best_b + 0.15, 0.01):
            loss = _log_loss(T, b)
            if loss < best_loss:
                best_loss = loss
                best_T, best_b = T, b

    print(f"    [platt] Fit: T={best_T:.3f}, b={best_b:.3f}, log_loss={best_loss:.4f} "
          f"({len(pairs)} samples)")

    return {
        "temperature": round(best_T, 4),
        "bias": round(best_b, 4),
        "log_loss": round(best_loss, 6),
        "n_samples": len(pairs),
    }


def apply_platt_scaling(nll_diff: float, platt_params: Dict) -> float:
    """Apply learned Platt scaling to a raw nll_diff score."""
    T = platt_params["temperature"]
    b = platt_params["bias"]
    z = (nll_diff - b) / max(T, 1e-6)
    return round(1.0 / (1.0 + np.exp(-z)), 6)


# ================================================================
# Calibration Curve + ECE
# ================================================================
def compute_calibration(all_rows: List[Dict], n_bins: int = CALIBRATION_N_BINS
                        ) -> Dict[str, Any]:
    """
    Compute reliability diagram data + Expected Calibration Error (ECE)
    for each confidence metric against GT match labels.

    Returns calibration info per metric + overall.
    """
    metrics = {
        "diagnostic_confidence": [],
        "platt_scaled_confidence": [],
        "token_probability": [],
        "calibrated_softmax": [],
        "disagreement_score": [],
    }

    for row in all_rows:
        gt = row.get("gt_match")
        if gt is None:
            continue
        y = 1.0 if gt else 0.0
        for m_name in metrics:
            val = row.get(m_name)
            if val is not None:
                metrics[m_name].append((val, y))

    results = {}
    for m_name, pairs in metrics.items():
        if len(pairs) < 10:
            results[m_name] = {"ece": None, "bins": [], "n_samples": len(pairs)}
            continue

        confs = np.array([p[0] for p in pairs])
        accs = np.array([p[1] for p in pairs])

        bin_edges = np.linspace(0, 1, n_bins + 1)
        bins = []
        ece = 0.0
        total = len(confs)

        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            if i == n_bins - 1:
                mask = (confs >= lo) & (confs <= hi)
            else:
                mask = (confs >= lo) & (confs < hi)
            n_in_bin = mask.sum()
            if n_in_bin == 0:
                bins.append({
                    "bin_lo": round(float(lo), 2),
                    "bin_hi": round(float(hi), 2),
                    "avg_confidence": None,
                    "avg_accuracy": None,
                    "count": 0,
                })
                continue
            avg_conf = float(confs[mask].mean())
            avg_acc = float(accs[mask].mean())
            ece += (n_in_bin / total) * abs(avg_acc - avg_conf)
            bins.append({
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
                "count": int(n_in_bin),
            })

        results[m_name] = {
            "ece": round(float(ece), 6),
            "bins": bins,
            "n_samples": len(pairs),
        }

    return results


# ================================================================
# Per-finding aggregate statistics
# ================================================================
def compute_aggregates(all_rows: List[Dict]) -> List[Dict]:
    by_finding: Dict[str, List[Dict]] = {}
    for row in all_rows:
        label = row["finding"]
        by_finding.setdefault(label, []).append(row)

    def _stats(vals):
        if not vals:
            return {"mean": None, "std": None, "median": None,
                    "q25": None, "q75": None}
        a = np.array(vals)
        return {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "median": round(float(np.median(a)), 4),
            "q25": round(float(np.percentile(a, 25)), 4),
            "q75": round(float(np.percentile(a, 75)), 4),
        }

    stats_rows = []
    for label in sorted(by_finding.keys()):
        rows = by_finding[label]
        n = len(rows)
        gt_matches = sum(1 for r in rows if r.get("gt_match") is True)
        gt_available = sum(1 for r in rows if r.get("gt_match") is not None)

        diag_s = _stats([r["diagnostic_confidence"] for r in rows
                         if r.get("diagnostic_confidence") is not None])
        platt_s = _stats([r["platt_scaled_confidence"] for r in rows
                          if r.get("platt_scaled_confidence") is not None])
        tok_s = _stats([r["token_probability"] for r in rows
                        if r.get("token_probability") is not None])
        emb_s = _stats([r["calibrated_softmax"] for r in rows
                        if r.get("calibrated_softmax") is not None])
        xai_s = _stats([r["xai_weighted_confidence"] for r in rows
                        if r.get("xai_weighted_confidence") is not None])
        rpt_s = _stats([r["report_mean_token_prob"] for r in rows
                        if r.get("report_mean_token_prob") is not None])
        dis_s = _stats([r["disagreement_score"] for r in rows
                        if r.get("disagreement_score") is not None])

        stats_rows.append({
            "finding": label,
            "count": n,
            "gt_match_rate": round(gt_matches / gt_available, 4) if gt_available > 0 else None,
            "diagnostic": diag_s,
            "platt_scaled": platt_s,
            "token_prob": tok_s,
            "calibrated_softmax": emb_s,
            "xai_weighted": xai_s,
            "report_mean_token_prob": rpt_s,
            "disagreement": dis_s,
        })

    return stats_rows


# ================================================================
# Process one image
# ================================================================
def process_image(model, pil_image: Image.Image, img_path: Path,
                  out_dir: Path, gt_report: str = "",
                  projector: Optional[nn.Module] = None) -> Dict:
    """
    Process a single image: generate report, extract findings, compute
    all confidence scores. Returns a dict with results (no heatmap files).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    W_img, H_img = pil_image.size

    # 1) Generate report
    model.eval()
    with torch.no_grad():
        try:
            report = model.write_radiologic_report(
                image=pil_image, temperature=0.2, top_p=0.9,
            )
        except Exception as e:
            print(f"    ERROR generating report: {e}")
            report = ""

    report = report.strip()
    if not report:
        return {"error": "empty_report", "findings": []}

    (out_dir / "report.txt").write_text(report, encoding="utf-8")

    # 2) Extract findings
    findings = extract_findings(report)
    finding_labels = [f[0] for f in findings]

    # GT comparison
    gt_list = []
    if gt_report:
        gt_raw = extract_findings(gt_report)
        gt_list = [f[0] for f in gt_raw]
        if not gt_list:
            for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b"]:
                if re.search(p, gt_report, re.IGNORECASE):
                    gt_list = ["no finding"]
                    break

    if not findings:
        finding_labels = ["no finding"]

    if not findings or finding_labels == ["no finding"]:
        summary = {
            "image": img_path.name, "report": report,
            "findings": finding_labels,
            "gt_findings": gt_list or None,
            "finding_confidences": [],
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    labels_for_metrics = [f[0] for f in findings]
    gt_set = set(g.lower() for g in gt_list)

    # 3) Diagnostic Probe
    print(f"    [diag_probe] {len(labels_for_metrics)} findings ...")
    diag_data = compute_diagnostic_probe(model, pil_image, labels_for_metrics)
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 4) Token Probability
    print(f"    [token_prob] Teacher-forcing ...")
    tok_data, report_mean_prob = compute_token_probability(
        model, pil_image, report, findings
    )
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 5) Calibrated Embedding + Attention Rollout + XAI-weighted
    calib_data = {}
    xai_data = {}
    if projector is not None:
        print(f"    [embedding] ViT forward ...")
        emb_cache = precompute_embedding_cache(model, pil_image, projector)

        calib_data = compute_calibrated_embedding(
            model, emb_cache, labels_for_metrics
        )

        print(f"    [attn_rollout] Computing ...")
        attn_map = compute_attention_rollout(model, emb_cache)
        if attn_map is not None:
            for label in labels_for_metrics:
                xai_conf = xai_weighted_confidence(emb_cache, model, label, attn_map)
                xai_data[label] = round(xai_conf, 6)

        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Build per-finding results
    finding_confidences = []
    for (label, cs, ce) in findings:
        diag = diag_data.get(label, {})
        tok = tok_data.get(label, {})
        cal = calib_data.get(label, {})

        disagree = compute_disagreement_score(
            diag.get("diagnostic_confidence"),
            tok.get("mean_token_prob"),
            cal.get("softmax_prob"),
        )

        finding_confidences.append({
            "finding": label,
            "gt_match": label.lower() in gt_set if gt_list else None,
            "diagnostic_confidence": diag.get("diagnostic_confidence"),
            "positive_nll": diag.get("positive_nll"),
            "negative_nll": diag.get("negative_nll"),
            "nll_diff": diag.get("nll_diff"),
            "token_probability": tok.get("mean_token_prob"),
            "min_token_prob": tok.get("min_token_prob"),
            "sentence_prob": tok.get("sentence_prob"),
            "calibrated_softmax": cal.get("softmax_prob"),
            "calibrated_sigmoid": cal.get("sigmoid_confidence"),
            "xai_weighted_confidence": xai_data.get(label),
            "report_mean_token_prob": round(report_mean_prob, 6) if report_mean_prob else None,
            "disagreement_score": disagree,
        })

        d_str = f"{disagree:.4f}" if disagree is not None else "N/A"
        print(f"    {label}: diag={diag.get('diagnostic_confidence', 'N/A'):.4f}  "
              f"tok={tok.get('mean_token_prob', 'N/A')}  "
              f"softmax={cal.get('softmax_prob', 'N/A')}  "
              f"xai={xai_data.get(label, 'N/A')}  "
              f"disagree={d_str}")

    # Write per-image summary
    m_set = set(finding_labels)
    gt_set_orig = set(gt_list)
    summary = {
        "image": img_path.name,
        "report": report,
        "findings": finding_labels,
        "gt_report": gt_report or None,
        "gt_findings": gt_list or None,
        "matched": sorted(m_set & gt_set_orig) if gt_report else None,
        "model_only": sorted(m_set - gt_set_orig) if gt_report else None,
        "gt_only": sorted(gt_set_orig - m_set) if gt_report else None,
        "report_mean_token_prob": round(report_mean_prob, 6) if report_mean_prob else None,
        "finding_confidences": finding_confidences,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    return summary


# ================================================================
# Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="CXR-LLaVA Finding Confidence (no heatmaps)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max images to process (0 = all)")
    parser.add_argument("--gpu", type=str, default="2",
                        help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint")
    parser.add_argument("--calibration", type=Path,
                        help="Reuse Platt parameters from a calibration_results.json file")
    args = parser.parse_args()

    platt_params = None
    if args.calibration is not None:
        try:
            platt_params = json.loads(args.calibration.read_text(encoding="utf-8"))["platt_params"]
            temperature = platt_params["temperature"]
            bias = platt_params["bias"]
            if not (np.isfinite(temperature) and temperature > 0 and np.isfinite(bias)):
                raise ValueError("expected a positive finite temperature and a finite bias")
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid calibration file {args.calibration}: {error}")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device : {DEVICE}")
    print(f"Output : {OUT_ROOT}\n")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Checkpoint for resume
    checkpoint_file = OUT_ROOT / "checkpoint.json"
    findings_file = OUT_ROOT / "all_findings.jsonl"
    processed_ids = set()
    if args.resume and checkpoint_file.exists():
        ckpt = json.loads(checkpoint_file.read_text())
        processed_ids = set(ckpt.get("processed_ids", []))
        print(f"Resuming: {len(processed_ids)} images already done\n")

    # Patch for newer transformers
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig_get_total = _mu.get_total_byte_count
        def _patched_get_total(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig_get_total(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched_get_total

    from transformers import AutoModel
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

    projector = _get_projector(model)
    if projector is not None:
        for layer in (projector.modules() if hasattr(projector, 'modules') else [projector]):
            if isinstance(layer, nn.Linear):
                print(f"Projector: {layer.in_features} -> {layer.out_features}")
                break
    else:
        print("WARNING: no projector — calibrated embedding + XAI-weighted will be skipped")

    print("Model loaded\n")

    # Load dataset
    data = read_jsonl(JSONL)
    if args.limit > 0:
        data = data[:args.limit]
    else:
        data = data[:200]
    print(f"Processing {len(data)} images\n")

    # Open findings file
    mode = "a" if args.resume and findings_file.exists() else "w"
    f_out = open(findings_file, mode)

    start_time = time.time()
    n_processed = 0
    n_findings = 0
    errors = []

    try:
        for idx, row in enumerate(data, start=1):
            img_name = row.get("image") or (
                row.get("images", [None])[0] if row.get("images") else None)
            if not img_name:
                continue
            img_path = (IMG_DIR / img_name).resolve()
            img_id = img_path.stem

            if img_id in processed_ids:
                continue
            if not img_path.exists():
                print(f"[{idx}/{len(data)}] SKIP: {img_path}")
                continue

            t0 = time.time()
            pil = load_image(img_path)
            gt_report = _extract_gt_report(row)
            sample_dir = OUT_ROOT / img_id

            print(f"[{idx}/{len(data)}] {img_path.name}")

            try:
                result = process_image(
                    model, pil, img_path, sample_dir,
                    gt_report=gt_report, projector=projector
                )

                # Write each finding to the aggregate JSONL
                for fc in result.get("finding_confidences", []):
                    fc_row = {"image_id": img_id, "image": img_name}
                    fc_row.update(fc)
                    f_out.write(json.dumps(fc_row) + "\n")
                    n_findings += 1

                n_processed += 1
                processed_ids.add(img_id)

                elapsed = time.time() - t0
                remaining = len(data) - idx
                eta = elapsed * remaining
                n_fc = len(result.get("finding_confidences", []))
                print(f"    {n_fc} findings, {elapsed:.1f}s "
                      f"(ETA ~{eta/60:.0f}min)\n")

            except Exception as e:
                errors.append({"image": img_name, "error": str(e)})
                print(f"    ERROR: {e}\n")
                import traceback; traceback.print_exc()

            # Checkpoint every 10 images
            if n_processed % 10 == 0 and n_processed > 0:
                f_out.flush()
                checkpoint_file.write_text(json.dumps({
                    "processed_ids": sorted(processed_ids),
                    "n_processed": n_processed,
                    "n_findings": n_findings,
                }))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    finally:
        f_out.close()
        checkpoint_file.write_text(json.dumps({
            "processed_ids": sorted(processed_ids),
            "n_processed": n_processed,
            "n_findings": n_findings,
            "completed": True,
        }))

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Processed {n_processed} images, {n_findings} findings "
          f"in {total_time/60:.1f} min")
    if errors:
        print(f"Errors: {len(errors)}")
        (OUT_ROOT / "errors.json").write_text(json.dumps(errors, indent=2))

    # ============================================================
    # Post-processing: Platt scaling, calibration, aggregates
    # ============================================================
    if n_findings == 0:
        print("No findings to aggregate.")
        return

    # Re-read all findings
    print(f"\nPost-processing {n_findings} finding rows ...")
    all_rows = []
    with open(findings_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                all_rows.append(json.loads(line))

    # --- Platt scaling ---
    print("\n--- Platt Scaling (Temperature-Scaled Diagnostic Probe) ---")
    if platt_params is None:
        platt_params = fit_platt_scaling(all_rows)
    else:
        print(f"Using saved Platt parameters from {args.calibration}")

    if platt_params is not None:
        # Apply Platt scaling to all rows and rewrite the JSONL
        for row in all_rows:
            nll_diff = row.get("nll_diff")
            if nll_diff is not None:
                row["platt_scaled_confidence"] = apply_platt_scaling(
                    nll_diff, platt_params)
            else:
                row["platt_scaled_confidence"] = None

        # Rewrite all_findings.jsonl with Platt-scaled scores
        with open(findings_file, "w") as f:
            for row in all_rows:
                f.write(json.dumps(row) + "\n")

        # Also update per-image summary.json files
        for row in all_rows:
            img_id = row.get("image_id")
            if img_id:
                summary_path = OUT_ROOT / img_id / "summary.json"
                if summary_path.exists():
                    try:
                        summary = json.loads(summary_path.read_text())
                        for fc in summary.get("finding_confidences", []):
                            if fc.get("finding") == row.get("finding"):
                                fc["platt_scaled_confidence"] = row.get(
                                    "platt_scaled_confidence")
                        summary_path.write_text(
                            json.dumps(summary, indent=2), encoding="utf-8")
                    except Exception:
                        pass
    else:
        for row in all_rows:
            row["platt_scaled_confidence"] = None

    # --- Calibration curves + ECE ---
    print("\n--- Calibration Curves + ECE ---")
    calibration = compute_calibration(all_rows)
    for m_name, cal in calibration.items():
        if cal["ece"] is not None:
            print(f"  {m_name}: ECE = {cal['ece']:.4f} ({cal['n_samples']} samples)")
        else:
            print(f"  {m_name}: insufficient data ({cal['n_samples']} samples)")

    cal_output = {
        "platt_params": platt_params,
        "calibration": calibration,
    }
    (OUT_ROOT / "calibration_results.json").write_text(
        json.dumps(cal_output, indent=2), encoding="utf-8")

    # --- Aggregate stats ---
    print("\n--- Per-Finding Aggregate Statistics ---")
    agg_stats = compute_aggregates(all_rows)
    for s in agg_stats:
        print(f"\n  {s['finding']} (n={s['count']}, "
              f"GT match={s['gt_match_rate']})")
        d = s['diagnostic']
        print(f"    Diagnostic:     mean={d['mean']}  std={d['std']}  "
              f"median={d['median']}")
        p = s['platt_scaled']
        print(f"    Platt-Scaled:   mean={p['mean']}  std={p['std']}  "
              f"median={p['median']}")
        t = s['token_prob']
        print(f"    Token Prob:     mean={t['mean']}  std={t['std']}  "
              f"median={t['median']}")
        e = s['calibrated_softmax']
        print(f"    Calib Softmax:  mean={e['mean']}  std={e['std']}  "
              f"median={e['median']}")
        x = s['xai_weighted']
        print(f"    XAI-Weighted:   mean={x['mean']}  std={x['std']}  "
              f"median={x['median']}")
        ds = s['disagreement']
        print(f"    Disagreement:   mean={ds['mean']}  std={ds['std']}  "
              f"median={ds['median']}")

    (OUT_ROOT / "per_finding_stats.json").write_text(
        json.dumps(agg_stats, indent=2), encoding="utf-8")

    # --- CSV export (open in Excel / Google Sheets) ---
    import csv
    csv_path = OUT_ROOT / "all_findings.csv"
    csv_cols = [
        "image_id", "finding", "gt_match",
        "diagnostic_confidence", "platt_scaled_confidence",
        "token_probability", "calibrated_softmax",
        "xai_weighted_confidence", "disagreement_score",
        "report_mean_token_prob",
        "positive_nll", "negative_nll", "nll_diff",
        "min_token_prob", "sentence_prob",
        "calibrated_sigmoid",
    ]
    with open(csv_path, "w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nCSV exported: {csv_path}")

    # --- Dashboard: highlight interesting cases ---
    print(f"\n{'='*70}")
    print("DASHBOARD — Key findings across all {len(all_rows)} results")
    print(f"{'='*70}")

    rows_with_gt = [r for r in all_rows if r.get("gt_match") is not None]

    # 1) Overconfident false positives: high confidence but wrong
    fps = [r for r in rows_with_gt
           if not r["gt_match"]
           and r.get("diagnostic_confidence") is not None
           and r["diagnostic_confidence"] > 0.6]
    fps.sort(key=lambda r: r["diagnostic_confidence"], reverse=True)
    print(f"\n  OVERCONFIDENT FALSE POSITIVES (diag > 0.6 but GT says no): {len(fps)}")
    for r in fps[:10]:
        print(f"    {r['image_id']:30s}  {r['finding']:25s}  "
              f"diag={r['diagnostic_confidence']:.3f}  "
              f"tok={r.get('token_probability', 'N/A')}  "
              f"dis={r.get('disagreement_score', 'N/A')}")

    # 2) Underconfident true positives: low confidence but correct
    tps_low = [r for r in rows_with_gt
               if r["gt_match"]
               and r.get("diagnostic_confidence") is not None
               and r["diagnostic_confidence"] < 0.5]
    tps_low.sort(key=lambda r: r["diagnostic_confidence"])
    print(f"\n  UNDERCONFIDENT TRUE POSITIVES (diag < 0.5 but GT says yes): {len(tps_low)}")
    for r in tps_low[:10]:
        print(f"    {r['image_id']:30s}  {r['finding']:25s}  "
              f"diag={r['diagnostic_confidence']:.3f}  "
              f"tok={r.get('token_probability', 'N/A')}  "
              f"dis={r.get('disagreement_score', 'N/A')}")

    # 3) Highest disagreement (metrics conflict most)
    dis_rows = [r for r in all_rows if r.get("disagreement_score") is not None]
    dis_rows.sort(key=lambda r: r["disagreement_score"], reverse=True)
    print(f"\n  HIGHEST METRIC DISAGREEMENT (top 10):")
    for r in dis_rows[:10]:
        gt_str = "Y" if r.get("gt_match") else ("N" if r.get("gt_match") is False else "?")
        print(f"    {r['image_id']:30s}  {r['finding']:25s}  "
              f"dis={r['disagreement_score']:.3f}  "
              f"diag={r.get('diagnostic_confidence', 'N/A')}  "
              f"tok={r.get('token_probability', 'N/A')}  "
              f"soft={r.get('calibrated_softmax', 'N/A')}  "
              f"GT={gt_str}")

    # 4) Most confident correct predictions
    tps_high = [r for r in rows_with_gt
                if r["gt_match"]
                and r.get("diagnostic_confidence") is not None]
    tps_high.sort(key=lambda r: r["diagnostic_confidence"], reverse=True)
    print(f"\n  MOST CONFIDENT CORRECT PREDICTIONS (top 10):")
    for r in tps_high[:10]:
        print(f"    {r['image_id']:30s}  {r['finding']:25s}  "
              f"diag={r['diagnostic_confidence']:.3f}  "
              f"tok={r.get('token_probability', 'N/A')}  "
              f"dis={r.get('disagreement_score', 'N/A')}")

    # 5) Quick per-finding table
    print(f"\n  PER-FINDING SUMMARY TABLE:")
    print(f"  {'Finding':25s} {'Count':>6s} {'GT%':>6s} {'Diag':>7s} {'Platt':>7s} "
          f"{'TokPr':>7s} {'Soft':>7s} {'Disag':>7s}")
    print(f"  {'-'*25} {'-'*6} {'-'*6} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for s in agg_stats:
        gt_r = f"{s['gt_match_rate']:.2f}" if s['gt_match_rate'] is not None else "N/A"
        d_m = f"{s['diagnostic']['mean']:.3f}" if s['diagnostic']['mean'] is not None else "  N/A"
        p_m = f"{s['platt_scaled']['mean']:.3f}" if s['platt_scaled']['mean'] is not None else "  N/A"
        t_m = f"{s['token_prob']['mean']:.3f}" if s['token_prob']['mean'] is not None else "  N/A"
        e_m = f"{s['calibrated_softmax']['mean']:.3f}" if s['calibrated_softmax']['mean'] is not None else "  N/A"
        ds_m = f"{s['disagreement']['mean']:.3f}" if s['disagreement']['mean'] is not None else "  N/A"
        print(f"  {s['finding']:25s} {s['count']:6d} {gt_r:>6s} {d_m:>7s} {p_m:>7s} "
              f"{t_m:>7s} {e_m:>7s} {ds_m:>7s}")

    print(f"\n{'='*70}")

    # --- Run log ---
    (OUT_ROOT / "run_log.json").write_text(json.dumps({
        "n_images": n_processed,
        "n_findings": n_findings,
        "n_errors": len(errors),
        "total_seconds": round(total_time, 1),
        "avg_seconds_per_image": round(total_time / max(n_processed, 1), 1),
        "model": MODEL_ID,
        "platt_params": platt_params,
    }, indent=2))

    print(f"\nDone. Outputs in {OUT_ROOT}")
    print(f"  Open {csv_path} in a spreadsheet to sort/filter all results.")


if __name__ == "__main__":
    main()
