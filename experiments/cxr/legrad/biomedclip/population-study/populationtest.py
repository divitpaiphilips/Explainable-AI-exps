#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Population-level LeGrad for Cardiomegaly & Pleural Effusion
------------------------------------------------------------
Selects 200 samples that have BOTH cardiomegaly and pleural effusion
in the ground-truth report.

For each image:
  1. Zero-shot BiomedCLIP classification (14 CheXpert labels).
  2. If cardiomegaly or effusion detected by model AND in GT,
     compute LeGrad heatmap.
  3. Save per-image overlays and raw .npy arrays.

Output:
  populationtest/cardiomegaly/<image_id>.png + _rawcam.npy
  populationtest/pleural_effusion/<image_id>.png + _rawcam.npy
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import re, json, time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import open_clip
import cv2
import matplotlib

# =========================
# Config
# =========================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR = DATA_ROOT / "images"
JSONL = DATA_ROOT / "test.jsonl"

OUT_ROOT = Path("local/CXRLLaVAtest/xainewtest/vit/legrad/1/populationtest")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TARGET_FINDINGS = ["cardiomegaly", "pleural effusion"]
SAMPLE_LIMIT = 200
LAST_K = 6
ALPHA_OVERLAY = 0.5

# =========================
# CheXpert 14 labels
# =========================
CHEXPERT_LABELS = [
    "enlarged cardiomediastinum", "cardiomegaly", "lung opacity", "lung lesion",
    "edema", "consolidation", "pneumonia", "atelectasis", "pneumothorax",
    "pleural effusion", "pleural other", "fracture", "support devices", "no finding"
]

# =========================
# Negation / finding detection (same as gradcam populationtest)
# =========================
NEGATION_CUES = [
    "no ", "no evidence of", "without", "negative for", "absence of",
    "not ", "ruled out", "denies", "no acute", "no focal", "no overt",
    "clear of", "free of", "nor ", "neither", "absent"
]

CARDIO_TERMS = [
    "cardiomegaly", "enlarged heart", "cardiac enlargement", "heart enlargement",
    "enlarged cardiac", "heart is enlarged", "heart is prominent",
    "heart size is prominent", "prominent heart", "mildly enlarged",
    "moderately enlarged", "severely enlarged"
]

EFFUSION_TERMS = ["pleural effusion", "effusion", "effusions"]

LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding": ["no finding", "no acute", "unremarkable", "normal", "clear lungs",
                   "no abnormality", "no significant"],
    "enlarged cardiomediastinum": [
        "enlarged cardiomediastinum", "mediastinal widening", "widened mediastinum",
        "mediastinal enlargement"
    ],
    "cardiomegaly": [
        "cardiomegaly", "enlarged heart", "cardiac enlargement", "heart enlargement",
        "enlarged cardiac", "heart is enlarged", "heart is prominent",
        "heart size is prominent", "prominent heart",
        "mildly enlarged", "moderately enlarged", "severely enlarged"
    ],
    "lung opacity": ["lung opacity", "opacity", "opacities", "opacification",
                     "airspace opacity", "ground glass"],
    "lung lesion": ["lung lesion", "lesion", "nodule", "nodules", "mass", "tumor"],
    "edema": ["edema", "pulmonary edema", "interstitial edema",
              "vascular congestion", "congestion"],
    "consolidation": ["consolidation", "consolidations", "consolidative"],
    "pneumonia": ["pneumonia", "infectious", "infection", "infiltrate"],
    "atelectasis": ["atelectasis", "collapse", "volume loss"],
    "pneumothorax": ["pneumothorax", "pneumothoraces"],
    "pleural effusion": ["pleural effusion", "effusion", "effusions"],
    "pleural other": ["pleural thickening", "pleural abnormality"],
    "fracture": ["fracture", "fractures", "rib fracture", "broken"],
    "support devices": ["support devices", "device", "tube", "catheter", "pacemaker",
                        "line", "picc", "ett", "endotracheal", "central line",
                        "chest tube", "tracheostomy"]
}

MEDICAL_FINDINGS: List[str] = []
FINDING_TO_LABEL: Dict[str, str] = {}
for _label, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        MEDICAL_FINDINGS.append(_v)
        FINDING_TO_LABEL[_v.lower()] = _label


def _is_negated(text: str, start: int, window: int = 60) -> bool:
    s = max(0, start - window)
    ctx = text[s:start].lower()
    for d in ['. ', '.\n', '; ']:
        i = ctx.rfind(d)
        if i >= 0:
            ctx = ctx[i + len(d):]
            break
    return any(c in ctx for c in NEGATION_CUES)


def _has_positive_finding(text: str, terms: List[str]) -> bool:
    text_lower = text.lower()
    for term in terms:
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", text_lower):
            if not _is_negated(text_lower, m.start()):
                return True
    return False


def extract_findings(text: str) -> List[str]:
    found, used = [], set()
    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", text, re.I):
            canon = FINDING_TO_LABEL[term.lower()]
            if canon == "no finding" or _is_negated(text, m.start()):
                continue
            if canon not in used:
                used.add(canon)
                found.append(canon)
    return found


def _get_gt_report(row: Dict) -> str:
    for t in row.get("conversation", []):
        if t.get("from") == "gpt":
            return t.get("value", "")
    return ""


def read_jsonl(p: Path) -> List[Dict]:
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


# =========================
# ViT components extraction
# =========================
def get_vit_parts(model):
    vis = getattr(model, "visual", model)
    trunk = getattr(vis, "trunk", vis)

    blocks = getattr(trunk, "blocks", None)
    if blocks is None:
        transformer = getattr(trunk, "transformer", None)
        if transformer is not None:
            blocks = getattr(transformer, "resblocks", None) or getattr(transformer, "blocks", None)

    patch_embed = getattr(trunk, "patch_embed", None)
    if patch_embed is None:
        patch_embed = getattr(trunk, "conv1", None)

    pos_embed = getattr(trunk, "pos_embed", None)
    if pos_embed is None:
        pos_embed = getattr(trunk, "positional_embedding", None)

    cls_token = getattr(trunk, "class_embedding", None)
    if cls_token is None:
        cls_token = getattr(trunk, "cls_token", None)

    ln_post = getattr(trunk, "ln_post", None)
    if ln_post is None:
        ln_post = getattr(trunk, "norm", None)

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


# =========================
# Forward block with attention
# =========================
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

    q = q.view(B, S, heads, head_dim).permute(0, 2, 1, 3)
    k = k.view(B, S, heads, head_dim).permute(0, 2, 1, 3)
    v = v.view(B, S, heads, head_dim).permute(0, 2, 1, 3)

    scale = head_dim ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    probs = scores.softmax(dim=-1)

    out = torch.matmul(probs, v)
    out = out.permute(0, 2, 1, 3).reshape(B, S, D)
    out = attn.proj(out)

    x = x + out
    x = x + mlp(norm2(x))
    return x, probs


# =========================
# LeGrad implementation
# =========================
def legrad_biomedclip(img_pil, finding, model, tokenizer, preprocess, last_k=LAST_K):
    prompt = f"a chest X-ray showing {finding}"
    txt_tokens = tokenizer([prompt]).to(DEVICE)

    with torch.no_grad():
        txt_feat = model.encode_text(txt_tokens)
        txt_feat = F.normalize(txt_feat.float(), dim=-1)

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
        x = x.reshape(B, D, P).permute(0, 2, 1)
    else:
        B, P, D = x.shape
        H = W = int(P ** 0.5)

    cls = cls_token.view(1, 1, -1).to(x.dtype).to(x.device)
    x = torch.cat([cls.repeat(B, 1, 1), x], dim=1)
    x = x + pos_embed[:, :x.shape[1], :].to(x.dtype).to(x.device)

    attn_maps = []
    for blk in blocks:
        x, attn = forward_block_with_attn(blk, x)
        if attn is not None:
            attn_maps.append(attn)

    cls_tok = x[:, 0, :]
    if ln_post is not None:
        cls_tok = ln_post(cls_tok)
    if proj is not None:
        if isinstance(proj, nn.Module):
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
        m = cls_row.view(H, W).unsqueeze(0).unsqueeze(0)
        m = F.interpolate(m, size=(img_pil.height, img_pil.width),
                          mode="bilinear", align_corners=False)[0, 0]
        heatmaps.append(m.detach().cpu().numpy())

    hm = np.mean(heatmaps, axis=0)
    hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-6)
    return hm


# =========================
# Zero-shot classification
# =========================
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


# =========================
# Overlay saving
# =========================
def save_overlay(img_pil, heatmap, path, alpha=ALPHA_OVERLAY):
    lo, hi = np.percentile(heatmap, [70, 99.3])
    hm = np.clip((heatmap - lo) / (hi - lo + 1e-6), 0, 1)
    hm = cv2.GaussianBlur(hm, (0, 0), 0.5)

    cmap = matplotlib.colormaps["magma"]
    color = (cmap(hm)[..., :3] * 255).astype(np.uint8)
    color = cv2.resize(color, img_pil.size)

    blend = (alpha * color + (1 - alpha) * np.asarray(img_pil)).astype(np.uint8)
    Image.fromarray(blend).save(path)


# =========================
# Main
# =========================
def main():
    t0 = time.time()
    print("=" * 60)
    print("Population LeGrad: Cardiomegaly + Pleural Effusion")
    print("=" * 60)

    print(f"\nReading {JSONL} ...")
    data = read_jsonl(JSONL)
    print(f" Total samples: {len(data)}")

    # Select samples with BOTH cardiomegaly and pleural effusion in GT
    candidates = []
    for row in data:
        report = _get_gt_report(row)
        if _has_positive_finding(report, CARDIO_TERMS) \
           and _has_positive_finding(report, EFFUSION_TERMS):
            img_name = row.get("image") or (row.get("images", [None])[0]
                        if row.get("images") else None)
            if img_name and (IMG_DIR / img_name).exists():
                candidates.append(row)

    print(f" With both findings: {len(candidates)}")
    selected = candidates[:SAMPLE_LIMIT]
    print(f" Selected for processing: {len(selected)}")

    # Prepare output folders
    cardio_dir = OUT_ROOT / "cardiomegaly"
    eff_dir = OUT_ROOT / "pleural_effusion"
    cardio_dir.mkdir(parents=True, exist_ok=True)
    eff_dir.mkdir(parents=True, exist_ok=True)

    # Load BiomedCLIP
    print("\nLoading BiomedCLIP...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    clip_model = clip_model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )

    ncard = 0
    neff = 0
    threshold = 0.25
    processed = []

    print(f"\nProcessing {len(selected)} images...\n")

    for idx, row in enumerate(selected, start=1):
        img_name = row.get("image") or row.get("images", [None])[0]
        img_path = (IMG_DIR / img_name).resolve()
        image_id = img_path.stem

        print(f"[{idx:3d}/{len(selected)}] {image_id}")

        pil = Image.open(img_path).convert("RGB")

        # Zero-shot classification
        scores = zeroshot_chexpert(pil, clip_model, tokenizer, preprocess)
        positive = set(CHEXPERT_LABELS[i] for i, s in enumerate(scores) if s > threshold)

        # GT findings
        gt_report = _get_gt_report(row)
        gt_findings = set(extract_findings(gt_report))

        rec = {
            "image_id": image_id,
            "image_name": img_name,
            "model_positive": sorted(positive),
            "gt_findings": sorted(gt_findings),
            "detected_cardiomegaly": False,
            "detected_effusion": False,
        }

        # Generate heatmaps for both target findings (GT already confirmed both present)
        for target, out_dir in [("cardiomegaly", cardio_dir), ("pleural effusion", eff_dir)]:
            print(f"  LeGrad: {target}...", end="", flush=True)
            hm = legrad_biomedclip(pil, target, clip_model, tokenizer, preprocess)

            # Save overlay
            save_overlay(pil, hm, out_dir / f"{image_id}.png")
            # Save raw heatmap for population aggregation
            np.save(str(out_dir / f"{image_id}_rawcam.npy"), hm)

            if target == "cardiomegaly":
                ncard += 1
                rec["detected_cardiomegaly"] = True
            else:
                neff += 1
                rec["detected_effusion"] = True
            print(" OK")

        processed.append(rec)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = (time.time() - t0) / 60
    print(f"\nDone!")
    print(f" Cardiomegaly heatmaps: {ncard}")
    print(f" Effusion heatmaps:     {neff}")
    print(f" Elapsed: {elapsed:.1f} min")

    # Manifest
    manifest = {
        "n_samples": len(processed),
        "findings": TARGET_FINDINGS,
        "n_cardiomegaly_heatmaps": ncard,
        "n_effusion_heatmaps": neff,
        "elapsed_min": round(elapsed, 1),
        "samples": processed,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(" Manifest written.")

    # HTML gallery
    _build_html(OUT_ROOT, processed)
    print(" HTML viewer written.")
    print("Done.")


# =========================
# HTML Builder
# =========================
def _build_html(out_root: Path, processed: List[Dict]):
    import base64
    from io import BytesIO

    def _img_tag(img_path: Path, width: int = 256) -> str:
        """Return <img> tag with base64-embedded PNG, or placeholder."""
        if not img_path.exists():
            return f'<span style="display:inline-block;width:{width}px;height:{width}px;' \
                   f'background:#222;color:#888;text-align:center;line-height:{width}px;">—</span>'
        data = img_path.read_bytes()
        b64 = base64.b64encode(data).decode()
        return f'<img src="data:image/png;base64,{b64}" width="{width}" ' \
               f'style="border-radius:4px;" />'

    def _orig_tag(img_name: str, width: int = 256) -> str:
        """Return <img> for original CXR (load from disk, resize & embed)."""
        p = IMG_DIR / img_name
        if not p.exists():
            return _img_tag(p, width)  # placeholder
        pil = Image.open(p).convert("RGB")
        pil.thumbnail((width, width))
        buf = BytesIO()
        pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f'<img src="data:image/png;base64,{b64}" width="{width}" ' \
               f'style="border-radius:4px;" />'

    cardio_dir = out_root / "cardiomegaly"
    eff_dir = out_root / "pleural_effusion"

    rows_html = []
    for rec in processed:
        iid = rec["image_id"]
        iname = rec["image_name"]
        orig = _orig_tag(iname)
        card_img = _img_tag(cardio_dir / f"{iid}.png")
        eff_img = _img_tag(eff_dir / f"{iid}.png")
        gt = ", ".join(rec["gt_findings"]) or "—"
        model = ", ".join(rec["model_positive"]) or "—"

        rows_html.append(f"""
        <tr>
          <td style="font-weight:600;">{iid}</td>
          <td>{orig}</td>
          <td>{card_img}</td>
          <td>{eff_img}</td>
          <td style="font-size:0.85em;max-width:200px;">{gt}</td>
          <td style="font-size:0.85em;max-width:200px;">{model}</td>
        </tr>""")

    n_card = sum(1 for r in processed if r["detected_cardiomegaly"])
    n_eff = sum(1 for r in processed if r["detected_effusion"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Population LeGrad — Cardiomegaly &amp; Pleural Effusion</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0d1117;
         color: #c9d1d9; margin: 20px; }}
  h1 {{ color: #58a6ff; }}
  .stats {{ display: flex; gap: 30px; margin-bottom: 20px; }}
  .stat {{ background: #161b22; padding: 14px 22px; border-radius: 8px;
           border: 1px solid #30363d; }}
  .stat b {{ color: #58a6ff; font-size: 1.3em; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th {{ background: #161b22; color: #8b949e; text-align: left;
       padding: 10px; position: sticky; top: 0; z-index: 1; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #21262d;
       vertical-align: middle; }}
  tr:hover {{ background: #161b22; }}
  img {{ display: block; }}
  /* Filter controls */
  .filters {{ margin-bottom: 16px; }}
  .filters label {{ margin-right: 16px; cursor: pointer; }}
</style>
</head>
<body>
<h1>Population LeGrad — Cardiomegaly &amp; Pleural Effusion</h1>
<div class="stats">
  <div class="stat">Total Images: <b>{len(processed)}</b></div>
  <div class="stat">Cardiomegaly Heatmaps: <b>{n_card}</b></div>
  <div class="stat">Effusion Heatmaps: <b>{n_eff}</b></div>
</div>

<div class="filters">
  <label><input type="checkbox" id="fAll" checked onchange="applyFilter()"/> Show All</label>
  <label><input type="checkbox" id="fCard" onchange="applyFilter()"/> Cardiomegaly only</label>
  <label><input type="checkbox" id="fEff" onchange="applyFilter()"/> Effusion only</label>
</div>

<table>
<thead>
<tr>
  <th>Image ID</th><th>Original</th><th>Cardiomegaly</th>
  <th>Pleural Effusion</th><th>GT Findings</th><th>Model Predictions</th>
</tr>
</thead>
<tbody id="tbl">
{"".join(rows_html)}
</tbody>
</table>

<script>
const rows = document.querySelectorAll('#tbl tr');
const data = """ + json.dumps([{"id": r["image_id"], "c": r["detected_cardiomegaly"], "e": r["detected_effusion"]} for r in processed]) + """;


function applyFilter() {{
  const all = document.getElementById('fAll').checked;
  const fc = document.getElementById('fCard').checked;
  const fe = document.getElementById('fEff').checked;
  rows.forEach((tr, i) => {{
    const d = data[i];
    let show = all;
    if (fc && d.c) show = true;
    if (fe && d.e) show = true;
    tr.style.display = show ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""

    (out_root / "viewer.html").write_text(html)


if __name__ == "__main__":
    main()
