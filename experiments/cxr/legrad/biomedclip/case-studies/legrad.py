#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BiomedCLIP + LeGrad + CheXpert14 Pipeline (FINAL CLEAN VERSION)
--------------------------------------------------------------

Performs:

1. Load BiomedCLIP (OpenCLIP ViT).
2. Zero-shot CHEXPERT-14 multi-label classification.
3. For each positive label:
       -> Compute correct LeGrad heatmap (CLS grad × attention).
       -> Save overlay PNG.

Place this file at:
  local/CXRLLaVAtest/xainewtest/vit/legrad/1/1.py
"""

import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import open_clip
import cv2
import matplotlib
import matplotlib.pyplot as plt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------
# CheXpert 14 Labels
# ---------------------------------------------------------------
CHEXPERT_LABELS = [
    "enlarged cardiomediastinum",
    "cardiomegaly",
    "lung opacity",
    "lung lesion",
    "edema",
    "consolidation",
    "pneumonia",
    "atelectasis",
    "pneumothorax",
    "pleural effusion",
    "pleural other",
    "fracture",
    "support devices",
    "no finding"
]

# ---------------------------------------------------------------
# Ground-truth finding extraction from report text
# ---------------------------------------------------------------
import re

LABEL_VARIATIONS = {
    "no finding": ["no finding","no acute","unremarkable","normal","clear lungs","no abnormality","no significant"],
    "enlarged cardiomediastinum": ["enlarged cardiomediastinum","widened mediastinum","mediastinal widening","mediastinal enlargement"],
    "cardiomegaly": ["cardiomegaly","enlarged heart","cardiac enlargement","heart enlargement","prominent heart","mildly enlarged"],
    "lung opacity": ["lung opacity","opacity","opacities","ground glass","airspace opacity"],
    "atelectasis": ["atelectasis","collapse","volume loss"],
    "pneumothorax": ["pneumothorax","pneumothoraces"],
    "pleural effusion": ["pleural effusion","effusion","effusions"],
    "edema": ["edema","pulmonary edema","vascular congestion","congestion"],
    "consolidation": ["consolidation","consolidative"],
    "pneumonia": ["pneumonia"],
    "lung lesion": ["lung lesion","lesion","mass","nodule","nodules"],
    "pleural other": ["pleural thickening","pleural abnormality","pleural other"],
    "fracture": ["fracture","fractures"],
    "support devices": ["support devices","device","tube","catheter","pacemaker","line","picc","ett","central line","chest tube","tracheostomy"],
}

NEGATION_CUES = [
    "no ", "no evidence of", "without", "absence of", "negative for",
    "not ", "denies", "no acute", "no focal", "clear of", "free of",
]

_GT_TERMS = []
_GT_TERM_TO_LABEL = {}
for _lbl, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        _GT_TERMS.append(_v)
        _GT_TERM_TO_LABEL[_v.lower()] = _lbl


def _is_negated(text, start, window=60):
    ctx = text[max(0, start - window):start].lower()
    return any(c in ctx for c in NEGATION_CUES)


def extract_gt_findings(text):
    """Extract canonical CheXpert findings from a report, respecting negations."""
    findings, seen = [], set()
    for term in sorted(_GT_TERMS, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for m in pat.finditer(text):
            canon = _GT_TERM_TO_LABEL[term.lower()]
            if canon in seen:
                continue
            if _is_negated(text, m.start()):
                continue
            seen.add(canon)
            findings.append(canon)
    return findings


def get_gt_report(row):
    """Extract the ground-truth report from a JSONL row."""
    conv = row.get("conversation", [])
    for turn in conv:
        if turn.get("from") == "gpt":
            return turn.get("value", "")
    return row.get("answer", row.get("report", row.get("text", "")))


# ---------------------------------------------------------------
# Extract ViT parts (FIXED — no tensor boolean ops)
# ---------------------------------------------------------------
def get_vit_parts(model):
    vis = getattr(model, "visual", model)
    trunk = getattr(vis, "trunk", vis)

    # Blocks
    blocks = getattr(trunk, "blocks", None)
    if blocks is None:
        transformer = getattr(trunk, "transformer", None)
        if transformer is not None:
            blocks = getattr(transformer, "resblocks", None)
            if blocks is None:
                blocks = getattr(transformer, "blocks", None)

    # Patch embed
    patch_embed = getattr(trunk, "patch_embed", None)
    if patch_embed is None:
        patch_embed = getattr(trunk, "conv1", None)

    # Positional embedding
    pos_embed = getattr(trunk, "pos_embed", None)
    if pos_embed is None:
        pos_embed = getattr(trunk, "positional_embedding", None)

    # Class token
    cls_token = getattr(trunk, "class_embedding", None)
    if cls_token is None:
        cls_token = getattr(trunk, "cls_token", None)

    # Layer norm
    ln_post = getattr(trunk, "ln_post", None)
    if ln_post is None:
        ln_post = getattr(trunk, "norm", None)

    # Projection — may live on trunk or on visual.head
    proj = getattr(trunk, "proj", None)
    if proj is None:
        head = getattr(vis, "head", None)
        if head is not None:
            proj = head

    return {
        "blocks": blocks,
        "patch_embed": patch_embed,
        "pos_embed": pos_embed,
        "cls_token": cls_token,
        "ln_post": ln_post,
        "proj": proj,
    }


# ---------------------------------------------------------------
# Forward ViT block and extract attention maps
# ---------------------------------------------------------------
def forward_block_with_attn(block, x):
    attn = getattr(block, "attn", None) or getattr(block, "attention", None)
    norm1 = getattr(block, "norm1", None) or getattr(block, "ln1", None)
    norm2 = getattr(block, "norm2", None) or getattr(block, "ln2", None)
    mlp = getattr(block, "mlp", None)

    if attn is None:
        return block(x), None

    x_norm = norm1(x)
    qkv = attn.qkv(x_norm)

    B, S, threeD = qkv.shape
    D = threeD // 3
    q, k, v = qkv[..., :D], qkv[..., D:2*D], qkv[..., 2*D:]

    heads = attn.num_heads
    head_dim = D // heads

    q = q.view(B, S, heads, head_dim).permute(0,2,1,3)
    k = k.view(B, S, heads, head_dim).permute(0,2,1,3)
    v = v.view(B, S, heads, head_dim).permute(0,2,1,3)

    scale = head_dim ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    probs = scores.softmax(dim=-1)

    out = torch.matmul(probs, v)
    out = out.permute(0,2,1,3).reshape(B, S, D)
    out = attn.proj(out)

    x = x + out
    x = x + mlp(norm2(x))
    return x, probs


# ---------------------------------------------------------------
# Correct LeGrad implementation (CLS grad × attention)
# ---------------------------------------------------------------
def legrad_biomedclip(img_pil, finding, model, tokenizer, preprocess, last_k=6):
    # Text encoding
    prompt = f"a chest X-ray showing {finding}"
    txt_tokens = tokenizer([prompt]).to(DEVICE)

    with torch.no_grad():
        txt_feat = model.encode_text(txt_tokens)
        txt_feat = F.normalize(txt_feat.float(), dim=-1)

    # Image
    img = preprocess(img_pil).unsqueeze(0).to(DEVICE).requires_grad_(True)

    vit = get_vit_parts(model)
    patch_embed = vit["patch_embed"]
    pos_embed = vit["pos_embed"]
    cls_token = vit["cls_token"]
    blocks = vit["blocks"]
    ln_post = vit["ln_post"]
    proj = vit["proj"]
    logit_scale = model.logit_scale.exp()

    x = patch_embed(img)

    if x.ndim == 4:
        B, D, H, W = x.shape
        P = H * W
        x = x.reshape(B, D, P).permute(0,2,1)
    else:
        B, P, D = x.shape
        H = W = int(P**0.5)

    # CLS
    cls = cls_token.view(1,1,-1).to(x.dtype).to(x.device)
    x = torch.cat([cls.repeat(B,1,1), x], dim=1)

    # Position embedding
    x = x + pos_embed[:, :x.shape[1], :].to(x.dtype).to(x.device)

    attn_maps = []
    tokens = []

    for blk in blocks:
        x, attn = forward_block_with_attn(blk, x)

        if attn is not None:
            attn_maps.append(attn)
        tokens.append(x)

    cls_tok = tokens[-1][:, 0, :]

    if ln_post is not None:
        cls_tok = ln_post(cls_tok)
    if proj is not None:
        if isinstance(proj, torch.nn.Module):
            img_feat = proj(cls_tok)
        else:
            img_feat = cls_tok @ proj
    else:
        img_feat = cls_tok

    img_feat = F.normalize(img_feat.float(), dim=-1)

    score = (img_feat * txt_feat).sum() * logit_scale

    last_attn = attn_maps[-last_k:]
    grads = torch.autograd.grad(score, last_attn)

    heatmaps = []

    for g, A in zip(grads, last_attn):
        g = F.relu(g)
        weighted = (g * A).mean(dim=1)[0]

        cls_row = weighted[0, 1:1+P]
        m = cls_row.view(H,W).unsqueeze(0).unsqueeze(0)

        m = F.interpolate(m, size=(img_pil.height, img_pil.width),
                          mode="bilinear", align_corners=False)[0,0]

        heatmaps.append(m.detach().cpu().numpy())

    hm = np.mean(heatmaps, axis=0)
    hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-6)

    return hm


# ---------------------------------------------------------------
# Zero-shot CheXpert multi-label classification
# ---------------------------------------------------------------
def zeroshot_chexpert(img_pil, model, tokenizer, preprocess):
    img = preprocess(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        img_feat = model.encode_image(img)
        img_feat = F.normalize(img_feat.float(), dim=-1)

    prompts = [f"a chest X-ray showing {lbl}" for lbl in CHEXPERT_LABELS]
    tokens = tokenizer(prompts).to(DEVICE)

    with torch.no_grad():
        txt_feat = model.encode_text(tokens)
        txt_feat = F.normalize(txt_feat.float(), dim=-1)

    sims = (img_feat @ txt_feat.T)[0].cpu().numpy()
    sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-6)

    return sims


# ---------------------------------------------------------------
# Overlay saver
# ---------------------------------------------------------------
def save_overlay(img_pil, heatmap, path, alpha=0.5):
    lo, hi = np.percentile(heatmap, [70, 99.3])
    hm = np.clip((heatmap - lo) / (hi - lo + 1e-6), 0, 1)

    hm = cv2.GaussianBlur(hm, (0,0), 0.5)

    cmap = matplotlib.colormaps["magma"]
    color = (cmap(hm)[..., :3] * 255).astype(np.uint8)
    color = cv2.resize(color, img_pil.size)

    blend = (alpha * color + (1-alpha) * np.asarray(img_pil)).astype(np.uint8)
    Image.fromarray(blend).save(path)


# ---------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------
import json
from pathlib import Path

DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_ROOT  = Path("local/CXRLLaVAtest/xainewtest/vit/legrad/1")
LIMIT     = 3


def run_pipeline(threshold=0.25):

    print("\nLoading BiomedCLIP…")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    model = model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )

    rows = []
    with open(JSONL, "r") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
            if len(rows) >= LIMIT:
                break

    total = 0
    for idx, row in enumerate(rows, start=1):
        img_name = row.get("image") or (row.get("images", [None])[0] if row.get("images") else None)
        if not img_name:
            continue
        img_path = IMG_DIR / img_name
        if not img_path.exists():
            print(f"[{idx}] SKIP: {img_path}")
            continue

        image_id = Path(img_name).stem
        sample_dir = OUT_ROOT / image_id
        os.makedirs(sample_dir, exist_ok=True)

        img = Image.open(img_path).convert("RGB")
        print(f"\n[{idx}] {image_id} -> {sample_dir}")

        # Extract GT findings from report
        gt_report = get_gt_report(row)
        gt_findings = set(extract_gt_findings(gt_report))
        print(f"  GT findings: {sorted(gt_findings)}")

        print("  Zero-shot classification…")
        scores = zeroshot_chexpert(img, model, tokenizer, preprocess)
        positive = [CHEXPERT_LABELS[i] for i, s in enumerate(scores) if s > threshold]
        print(f"  Model findings: {positive}")

        # Only keep findings that match ground truth
        matched = [f for f in positive if f in gt_findings]
        print(f"  Matched findings: {matched}")

        count = 0
        for finding in matched:
            print(f"  Computing LeGrad for: {finding}")
            hm = legrad_biomedclip(img, finding, model, tokenizer, preprocess)
            fname = finding.replace(" ", "_") + "_legrad.png"
            save_overlay(img, hm, str(sample_dir / fname))
            print(f"    Saved {fname}")
            count += 1

        total += count
        print(f"  -> {count} heatmaps")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nDone -- {total} heatmaps in {OUT_ROOT}")


# ---------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------
if __name__ == "__main__":
    run_pipeline()
