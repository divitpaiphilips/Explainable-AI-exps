#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Population-level Attention Rollout for Cardiomegaly & Pleural Effusion
----------------------------------------------------------------------
Selects 200 samples from MIMICtest that have BOTH cardiomegaly and pleural
effusion in the ground-truth report. Generates attention rollout heatmaps
for each finding and saves them under:
    populationtest/cardiomegaly/<image_id>.png
    populationtest/pleural_effusion/<image_id>.png

Also generates an HTML contact sheet for quick visual review of all maps.
"""

from __future__ import annotations
import os, json, re, shutil, time
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # Use physical GPU 1 (appears as cuda:0)
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

# =========================
# Paths / Config
# =========================
DATA_ROOT   = Path("local/MIMICtest")
IMG_DIR     = DATA_ROOT / "images"
JSONL       = DATA_ROOT / "test.jsonl"
OUT_ROOT    = Path("local/CXRLLaVAtest/xainewtest/vit/attroll/normal/populationtest")

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

TARGET_FINDINGS = ["cardiomegaly", "pleural effusion"]
SAMPLE_LIMIT    = 200

# Attroll viz knobs
ALPHA_BLEND = 0.5

# Image tokens: ViT with 512px / 16px patch = 32x32 = 1024 patches
NUM_IMAGE_TOKENS = 1024
GRID_SIZE = 32
IMAGE_TOKEN_INDEX = -200

XAI_METHODS = ["attroll"]

# =========================
# Negation / finding detection
# =========================
NEGATION_CUES = [
    "no ", "no evidence of", "without", "negative for", "absence of",
    "not ", "ruled out", "denies", "no acute", "no focal", "no overt",
    "clear of", "free of", "nor ", "neither", "absent",
]

CARDIO_TERMS = [
    "cardiomegaly", "enlarged heart", "cardiac enlargement", "heart enlargement",
    "enlarged cardiac", "heart is enlarged", "heart is prominent",
    "heart size is prominent", "prominent heart",
    "mildly enlarged", "moderately enlarged", "severely enlarged",
]
EFFUSION_TERMS = ["pleural effusion", "effusion", "effusions"]

# =========================
# CheXpert 14 Labels & Variations
# =========================
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]
LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding": ["no finding", "no acute", "unremarkable",
                    "normal", "clear lungs", "no abnormality",
                    "no significant"],
    "enlarged cardiomediastinum": ["enlarged cardiomediastinum",
                                    "mediastinal widening", "widened mediastinum",
                                    "mediastinal enlargement"],
    "cardiomegaly": ["cardiomegaly", "enlarged heart",
                      "cardiac enlargement", "heart enlargement",
                      "enlarged cardiac", "heart is enlarged",
                      "heart is prominent", "heart size is prominent",
                      "prominent heart", "mildly enlarged",
                      "moderately enlarged", "severely enlarged"],
    "lung opacity": ["lung opacity", "opacity", "opacities",
                      "opacification", "airspace opacity",
                      "ground glass"],
    "lung lesion": ["lung lesion", "lesion", "nodule", "nodules",
                     "mass", "tumor"],
    "edema": ["edema", "pulmonary edema",
               "interstitial edema", "vascular congestion",
               "congestion"],
    "consolidation": ["consolidation", "consolidations",
                        "consolidative"],
    "pneumonia": ["pneumonia", "infectious", "infection",
                   "infiltrate"],
    "atelectasis": ["atelectasis", "collapse", "volume loss"],
    "pneumothorax": ["pneumothorax", "pneumothoraces"],
    "pleural effusion": ["pleural effusion", "effusion", "effusions"],
    "pleural other": ["pleural other", "pleural thickening",
                       "pleural abnormality"],
    "fracture": ["fracture", "fractures", "rib fracture",
                  "broken"],
    "support devices": ["support devices", "device", "tube",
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


# =========================
# Finding extraction
# =========================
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
    out, used = [], set()
    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", text, re.I):
            canon = FINDING_TO_LABEL[term.lower()]
            if canon == "no finding" or _is_negated(text, m.start(), m.end()):
                continue
            if canon not in used:
                used.add(canon)
                out.append((canon, m.start(), m.end()))
    if not out:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b",
                  r"\bno significant\b"]:
            if re.search(p, text, re.I):
                out = [("no finding", 0, 0)]
                break
    return sorted(out, key=lambda x: x[1])


def _has_positive_finding(text: str, terms: List[str]) -> bool:
    text_lower = text.lower()
    for term in terms:
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", text_lower):
            start = m.start()
            window = 60
            s = max(0, start - window)
            ctx = text_lower[s:start]
            for d in [". ", ".\n", "; "]:
                i = ctx.rfind(d)
                if i >= 0:
                    ctx = ctx[i + len(d):]
                    break
            if not any(c in ctx for c in NEGATION_CUES):
                return True
    return False


def _get_gt_report(row: Dict) -> str:
    for t in row.get("conversation", []):
        if t.get("from") == "gpt":
            return t.get("value", "")
    return ""


# =========================
# I/O
# =========================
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


# =========================
# LLaMA-2 chat template (needed by CXR-LLaVA-v2)
# =========================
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

# =========================
# Visualisation helpers (from normal.py)
# =========================
def normalize_map(x: np.ndarray) -> np.ndarray:
    """attroll-style normalisation."""
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn + 1e-6)


def save_heatmap_attroll(img: Image.Image, heatmap: np.ndarray,
                         path: Path, alpha: float = ALPHA_BLEND) -> None:
    heatmap = normalize_map(heatmap)
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("jet")
    color = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    color = Image.fromarray(color).resize(img.size, resample=Image.BILINEAR)
    img_np = np.asarray(img).astype(np.float32)
    color_np = np.asarray(color).astype(np.float32)
    blended = (alpha * color_np + (1 - alpha) * img_np).clip(0, 255).astype(np.uint8)
    Image.fromarray(blended).save(path)


# =========================
# Attention Rollout (from normal.py)
# =========================
def compute_vision_attention_heatmap(model, pil_image: Image.Image,
                                     img_size: Tuple[int, int]) -> np.ndarray:
    """
    Compute attention rollout heatmap from vision encoder.
    This shows where the vision encoder focuses, independent of text generation.
    """
    H, W = img_size
    try:
        # Preprocess image
        gray = pil_image.convert('L')
        gray = gray.resize((512, 512), Image.BILINEAR)
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        pixel_values = transform(gray).unsqueeze(0).to(model.device, dtype=model.dtype)
        vt = model.vision_tower
        attentions = []
        with torch.no_grad():
            # Patch embedding
            x = vt.conv1(pixel_values)
            grid_h, grid_w = x.shape[-2], x.shape[-1]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            # CLS token
            if hasattr(vt, 'class_embedding') and vt.class_embedding is not None:
                cls_emb = vt.class_embedding.to(x.dtype)
                if cls_emb.dim() == 1:
                    cls_emb = cls_emb.unsqueeze(0).unsqueeze(0)
                cls_tokens = cls_emb.expand(x.shape[0], -1, -1)
                x = torch.cat([cls_tokens, x], dim=1)
            # Position embedding
            if hasattr(vt, 'positional_embedding') and vt.positional_embedding is not None:
                pos_emb = vt.positional_embedding.to(x.dtype)
                if pos_emb.shape[0] >= x.shape[1]:
                    x = x + pos_emb[:x.shape[1]]
                else:
                    x = x + pos_emb
            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)
            # Through transformer blocks
            for block in vt.transformer.resblocks:
                residual = x
                x_ln = block.ln_1(x)
                attn_out, attn_weights = block.attn(
                    x_ln, x_ln, x_ln,
                    need_weights=True,
                    average_attn_weights=False
                )
                attentions.append(attn_weights)
                x = residual + attn_out
                x = x + block.mlp(block.ln_2(x))
        if not attentions:
            return np.zeros((H, W), dtype=np.float32)
        # Attention rollout - use last 4 layers
        use_layers = attentions[-4:] if len(attentions) >= 4 else attentions
        rollout = None
        for attn in use_layers:
            attn = attn.mean(dim=1).float()
            eye = torch.eye(attn.size(-1), device=attn.device).unsqueeze(0)
            attn = attn + eye
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
            rollout = attn if rollout is None else rollout @ attn
        # CLS attention to patches
        num_patches = grid_h * grid_w
        if hasattr(vt, 'class_embedding') and vt.class_embedding is not None:
            cls_attn = rollout[0, 0, 1:1+num_patches]
        else:
            cls_attn = rollout[0, 0, :num_patches]
        cls_attn = cls_attn.view(grid_h, grid_w)
        heatmap = F.interpolate(
            cls_attn.unsqueeze(0).unsqueeze(0).float(),
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )
        return normalize_map(heatmap[0, 0].cpu().numpy())
    except Exception as e:
        print(f"  Error in vision attention: {e}")
        import traceback
        traceback.print_exc()
        return np.zeros((H, W), dtype=np.float32)


# =========================
# HTML contact sheet
# =========================
def _build_html(out_root: Path, processed: List[Dict]):
    """
    Generates an HTML page with a side-by-side grid showing model report,
    detected findings, and heatmaps only for findings the model detected.
    """
    rows_html = []
    n_cardio = sum(1 for p in processed if p.get("model_detected_cardiomegaly"))
    n_effusion = sum(1 for p in processed if p.get("model_detected_effusion"))
    n_both = sum(1 for p in processed if p.get("model_detected_cardiomegaly") and p.get("model_detected_effusion"))

    for p in processed:
        img_id = p["image_id"]
        det_c = p.get("model_detected_cardiomegaly", False)
        det_e = p.get("model_detected_effusion", False)
        report_short = (p.get("model_report", "")[:200] + "...") if len(p.get("model_report", "")) > 200 else p.get("model_report", "")
        all_findings = ", ".join(p.get("model_findings", [])) or "none"

        c_tag = "detected" if det_c else "not-detected"
        e_tag = "detected" if det_e else "not-detected"
        c_cell = f'<img src="cardiomegaly/{img_id}.png" loading="lazy">' if det_c else '<span class="nd">Not detected</span>'
        e_cell = f'<img src="pleural_effusion/{img_id}.png" loading="lazy">' if det_e else '<span class="nd">Not detected</span>'

        rows_html.append(f"""
        <tr class="{c_tag}-cardio {e_tag}-effusion">
            <td class="img-id">{img_id}</td>
            <td class="report">{report_short}<br><b>Findings:</b> {all_findings}</td>
            <td>{c_cell}</td>
            <td>{e_cell}</td>
        </tr>""")

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Population Attention Rollout — Cardiomegaly &amp; Pleural Effusion (n={len(processed)})</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 20px; background: #1a1a1a; color: #eee; }}
  h1 {{ text-align: center; }}
  .stats {{ text-align: center; margin: 10px 0; color: #aaa; }}
  .filters {{ text-align: center; margin: 15px 0; }}
  .filters button {{ margin: 4px; padding: 6px 14px; border: 1px solid #555; background: #333;
                     color: #eee; cursor: pointer; border-radius: 4px; }}
  .filters button.active {{ background: #0a84ff; border-color: #0a84ff; }}
  table {{ border-collapse: collapse; margin: 0 auto; }}
  th {{ background: #333; padding: 10px 15px; position: sticky; top: 0; z-index: 1; }}
  td {{ padding: 4px; text-align: center; border-bottom: 1px solid #333; vertical-align: middle; }}
  td.img-id {{ font-size: 11px; max-width: 120px; word-break: break-all; }}
  td.report {{ font-size: 11px; max-width: 300px; text-align: left; color: #bbb; }}
  img {{ width: 256px; height: auto; border-radius: 4px; }}
  .nd {{ color: #666; font-style: italic; }}
  tr.hidden {{ display: none; }}
</style>
</head>
<body>
<h1>Population Attention Rollout — Cardiomegaly &amp; Pleural Effusion</h1>
<p class="stats">
  {len(processed)} samples (GT has both findings) &middot;
  Model detected cardiomegaly: <b>{n_cardio}</b> &middot;
  Model detected effusion: <b>{n_effusion}</b> &middot;
  Model detected both: <b>{n_both}</b>
</p>
<div class="filters">
  <button id="btn-all" class="active" onclick="filterRows('all')">Show All ({len(processed)})</button>
  <button id="btn-both" onclick="filterRows('both')">Both Detected ({n_both})</button>
  <button id="btn-cardio" onclick="filterRows('cardio')">Cardiomegaly Only ({n_cardio})</button>
  <button id="btn-effusion" onclick="filterRows('effusion')">Effusion Only ({n_effusion})</button>
</div>
<table id="main-table">
<tr><th>Image ID</th><th>Model Report / Findings</th><th>Cardiomegaly</th><th>Pleural Effusion</th></tr>
{"".join(rows_html)}
</table>
<script>
function filterRows(mode) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  document.getElementById('btn-' + mode).classList.add('active');
  document.querySelectorAll('#main-table tr').forEach((tr, i) => {{
    if (i === 0) return; // header
    let cls = tr.className;
    let show = true;
    if (mode === 'both') show = cls.includes('detected-cardio') && cls.includes('detected-effusion');
    else if (mode === 'cardio') show = cls.includes('detected-cardio');
    else if (mode === 'effusion') show = cls.includes('detected-effusion');
    tr.classList.toggle('hidden', !show);
  }});
}}
</script>
</body>
</html>"""
    (out_root / "overview.html").write_text(html)
    print(f"HTML overview -> {out_root / 'overview.html'}")


# =========================
# Main
# =========================
def main():
    t0 = time.time()
    print("=" * 60)
    print("Population Attention Rollout: Cardiomegaly + Pleural Effusion")
    print("=" * 60)

    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    # 1) Load JSONL and filter for samples with both findings
    print(f"\nReading {JSONL} ...")
    data = read_jsonl(JSONL)
    print(f"  Total samples: {len(data)}")

    candidates = []
    for row in data:
        report = _get_gt_report(row)
        if _has_positive_finding(report, CARDIO_TERMS) and _has_positive_finding(report, EFFUSION_TERMS):
            img_name = row.get("image") or (row.get("images", [None])[0] if row.get("images") else None)
            if img_name and (IMG_DIR / img_name).exists():
                candidates.append(row)
    print(f"  With both cardiomegaly + pleural effusion: {len(candidates)}")

    selected = candidates[:SAMPLE_LIMIT]
    print(f"  Selected for processing: {len(selected)}")

    # 2) Create output dirs
    cardio_dir = OUT_ROOT / "cardiomegaly"
    effusion_dir = OUT_ROOT / "pleural_effusion"
    cardio_dir.mkdir(parents=True, exist_ok=True)
    effusion_dir.mkdir(parents=True, exist_ok=True)

    # 3) Load model
    print(f"\nLoading {MODEL_ID} ...")
    print(f"Device : {DEVICE}")
    print(f"Output : {OUT_ROOT}")
    print(f"Methods: {XAI_METHODS}")
    print()

    # Patch: newer transformers expects `all_tied_weights_keys` on models.
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig_get_total = _mu.get_total_byte_count
        def _patched_get_total(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig_get_total(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched_get_total

    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"": 0} if DEVICE.type == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()

    # Force eager attention on inner LLaMA to avoid SDPA fallback warnings
    if hasattr(model, "llama") and hasattr(model.llama, "config"):
        model.llama.config._attn_implementation = "eager"

    # Set chat template so write_radiologic_report works
    if not getattr(model.tokenizer, 'chat_template', None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE
        print("Set LLaMA-2 chat template on tokenizer")

    print("Model loaded\n")

    # 4) Process each sample:
    #    generate report -> extract findings -> attroll only for detected findings
    print(f"\nProcessing {len(selected)} images ...\n")
    processed = []
    n_cardio_heatmaps = 0
    n_effusion_heatmaps = 0

    for idx, row in enumerate(selected, start=1):
        img_name = row.get("image") or row.get("images", [None])[0]
        img_path = (IMG_DIR / img_name).resolve()
        img_id = img_path.stem

        print(f"[{idx:3d}/{len(selected)}] {img_id}")

        pil = load_image(img_path)
        W_img, H_img = pil.size

        # Step 1: Generate report
        print("  Generating report ...", end="", flush=True)
        model.eval()
        with torch.no_grad():
            try:
                report = model.write_radiologic_report(
                    image=pil, temperature=0.2, top_p=0.9,
                )
            except Exception as e:
                print(f" ERROR: {e}")
                report = ""
        report = report.strip()
        if not report:
            print(" empty report, skipping.")
            processed.append({
                "image_id": img_id, "image_name": img_name,
                "model_report": "", "model_findings": [],
                "model_detected_cardiomegaly": False,
                "model_detected_effusion": False,
            })
            continue
        print(f" done. ({report[:80]}...)")

        # Step 2: Extract findings from model report
        findings = extract_findings(report)
        labels = [f[0] for f in findings]
        print(f"  Model findings: {labels}")

        detected_cardio = "cardiomegaly" in labels
        detected_effusion = "pleural effusion" in labels

        # Step 3: Compute attention rollout heatmap once per image
        #         (attroll is not text-conditioned — same heatmap for all findings)
        base_heatmap = None
        if detected_cardio or detected_effusion:
            print("  [attroll] Computing vision attention rollout ...", end="", flush=True)
            base_heatmap = compute_vision_attention_heatmap(
                model, pil, (H_img, W_img))
            if base_heatmap is None or base_heatmap.max() < 1e-12:
                print(" failed, using uniform fallback")
                base_heatmap = np.ones((H_img, W_img), dtype=np.float32)
            else:
                print(" done.")

        # Step 4: Save heatmap only for target findings the model actually detected
        for finding, out_dir, detected in [
            ("cardiomegaly", cardio_dir, detected_cardio),
            ("pleural effusion", effusion_dir, detected_effusion),
        ]:
            if not detected:
                print(f"  {finding}: not detected by model, skipping heatmap.")
                continue
            out_file = out_dir / f"{img_id}.png"
            if out_file.exists():
                print(f"  {finding}: cached")
            else:
                try:
                    save_heatmap_attroll(pil, base_heatmap, out_file)
                    print(f"  {finding}: saved")
                except Exception as e:
                    print(f"  {finding}: FAIL {e}")
                    continue
            if finding == "cardiomegaly":
                n_cardio_heatmaps += 1
            else:
                n_effusion_heatmaps += 1

        processed.append({
            "image_id": img_id,
            "image_name": img_name,
            "model_report": report,
            "model_findings": labels,
            "model_detected_cardiomegaly": detected_cardio,
            "model_detected_effusion": detected_effusion,
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5) Summary
    elapsed = time.time() - t0
    n_det_cardio = sum(1 for p in processed if p["model_detected_cardiomegaly"])
    n_det_effusion = sum(1 for p in processed if p["model_detected_effusion"])
    n_det_both = sum(1 for p in processed if p["model_detected_cardiomegaly"] and p["model_detected_effusion"])

    print(f"\n{'=' * 60}")
    print(f"Done! {len(processed)}/{len(selected)} images processed")
    print(f"  Model detected cardiomegaly:     {n_det_cardio}/{len(processed)} -> {n_cardio_heatmaps} heatmaps")
    print(f"  Model detected pleural effusion:  {n_det_effusion}/{len(processed)} -> {n_effusion_heatmaps} heatmaps")
    print(f"  Model detected BOTH:              {n_det_both}/{len(processed)}")
    print(f"  Total heatmaps: {n_cardio_heatmaps + n_effusion_heatmaps}")
    print(f"  Elapsed: {elapsed / 60:.1f} min")

    # 6) Write manifest JSON
    manifest = {
        "n_samples": len(processed),
        "findings": TARGET_FINDINGS,
        "xai_method": "attroll",
        "n_model_detected_cardiomegaly": n_det_cardio,
        "n_model_detected_effusion": n_det_effusion,
        "n_model_detected_both": n_det_both,
        "total_heatmaps": n_cardio_heatmaps + n_effusion_heatmaps,
        "samples": processed,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 7) Build HTML contact sheet
    _build_html(OUT_ROOT, processed)
    print(f"\nOpen overview.html to browse all heatmaps side-by-side:")
    print(f"  firefox {OUT_ROOT / 'overview.html'}")


if __name__ == "__main__":
    main()
