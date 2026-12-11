#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Population-level GradCAM for Cardiomegaly & Pleural Effusion
-------------------------------------------------------------
Selects 200 samples that have BOTH cardiomegaly and pleural effusion
in the ground-truth report.

For each image:
  1. Model generates a report.
  2. Findings are extracted.
  3. If cardiomegaly or effusion detected by the model,
     a GradCAM map is produced.

This corrected version ALSO SAVES RAW CAM ARRAYS:
   cardiomegaly/<image_id>_rawcam.npy
   pleural_effusion/<image_id>_rawcam.npy

These files allow CLEAN population-level heatmap summation.

Also generates .png overlays (as before) and an HTML sheet.
"""

from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"
import json, re, time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

# =========================
# Paths / Config
# =========================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR = DATA_ROOT / "images"
JSONL = DATA_ROOT / "test.jsonl"

OUT_ROOT = Path("local/CXRLLaVAtest/xainewtest/vit/gradcam/populationtest")

MODEL_ID = "ECOFRI/CXR-LLAVA-v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

TARGET_FINDINGS = ["cardiomegaly", "pleural effusion"]
SAMPLE_LIMIT = 200

# GradCAM parameters
K_BLOCKS = 4
BLUR_SIGMA = 0.7
PERCENT_LOW = 88.0
PERCENT_HIGH = 99.7
ALPHA_BLEND = 0.5

# =========================
# Negation / finding detection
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

MEDICAL_FINDINGS = []
FINDING_TO_LABEL = {}
for label, variants in LABEL_VARIATIONS.items():
    for v in variants:
        MEDICAL_FINDINGS.append(v)
        FINDING_TO_LABEL[v.lower()] = label

# =========================
# Utility functions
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
    found = []
    used = set()

    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", text, re.I):
            canon = FINDING_TO_LABEL[term.lower()]
            if canon == "no finding" or _is_negated(text, m.start(), m.end()):
                continue
            if canon not in used:
                used.add(canon)
                found.append((canon, m.start(), m.end()))

    if not found:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b"]:
            if re.search(p, text, re.I):
                return [("no finding", 0, 0)]
    return sorted(found, key=lambda x: x[1])

def _has_positive_finding(text: str, terms: List[str]) -> bool:
    text_lower = text.lower()
    for term in terms:
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", text_lower):
            s = max(0, m.start() - 60)
            ctx = text_lower[s:m.start()]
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


# ================================
# Vision Tower + GradCAM machinery
# ================================
@dataclass
class VisionGrid:
    patches: torch.Tensor
    grid_h: int
    grid_w: int

def _preprocess_gray_1ch(pil: Image.Image, device, dtype):
    from torchvision import transforms
    g = pil.convert("L").resize((512, 512), Image.BILINEAR)
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    return tfm(g).unsqueeze(0).to(device, dtype=dtype)

def _get_projector(model) -> Optional[nn.Module]:
    proj = getattr(model, "mm_projector", None) or getattr(model, "vision_proj", None)
    if proj is not None:
        return proj
    for n, m in model.named_modules():
        if "proj" in n.lower() and isinstance(m, (nn.Linear, nn.Sequential)):
            return m
    return None

def _encode_vision_grid(model, pil: Image.Image) -> VisionGrid:
    vt = model.vision_tower
    dev, dtype = model.device, model.dtype
    x = _preprocess_gray_1ch(pil, dev, dtype)

    with torch.no_grad():
        x = vt.conv1(x)
        gh, gw = x.shape[-2], x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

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

    return VisionGrid(
        patches=x.permute(1, 0, 2),
        grid_h=gh,
        grid_w=gw
    )

def _text_embedding_llm(model, label: str) -> torch.Tensor:
    ids = model.tokenizer.encode(label, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        emb = model.llama.embed_tokens(ids).mean(dim=1)[0].float()
    return emb

def _gradcam_for_label(model, pil: Image.Image, projector: nn.Module,
                       label: str, K_blocks: int) -> Tuple[np.ndarray, int, int]:

    vt = model.vision_tower
    vg = _encode_vision_grid(model, pil)
    x = vg.patches.permute(1, 0, 2)

    blocks = list(vt.transformer.resblocks)
    num = len(blocks)
    K = max(1, min(K_blocks, num))
    start = num - K

    with torch.no_grad():
        for b in blocks[:start]:
            res = x
            x_ln = b.ln_1(x)
            ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + b.mlp(b.ln_2(x))

    block_inputs = []
    for b in blocks[start:]:
        x = x.detach().requires_grad_(True)
        block_inputs.append(x)
        res = x
        x_ln = b.ln_1(x)
        ao, _ = b.attn(x_ln, x_ln, x_ln,
                       need_weights=False,
                       average_attn_weights=True)
        x = res + ao
        x = x + b.mlp(b.ln_2(x))

    x = x.permute(1, 0, 2)
    if hasattr(vt, "ln_post"):
        x = vt.ln_post(x)

    P = vg.grid_h * vg.grid_w
    patches = x[:, 1 : 1 + P, :]

    with torch.enable_grad():
        projected = projector(patches.to(projector.weight.dtype))
        mean_proj = F.normalize(projected.float().mean(dim=1), dim=-1)
        text_emb = F.normalize(
            _text_embedding_llm(model, label).unsqueeze(0).to(model.device),
            dim=-1
        )
        score = (mean_proj * text_emb).sum()

    model.zero_grad(set_to_none=True)
    if hasattr(projector, "zero_grad"):
        projector.zero_grad(set_to_none=True)
    score.backward()

    cam_accum = torch.zeros(P, dtype=torch.float32)
    n_ok = 0

    for x_in in block_inputs:
        if x_in.grad is None:
            continue
        g = x_in.grad.permute(1, 0, 2)
        a = x_in.detach().permute(1, 0, 2)

        gp = g[:, 1:1+P, :].float()
        ap = a[:, 1:1+P, :].float()
        w = gp.mean(dim=1, keepdim=True)
        c = F.relu((w * ap).sum(dim=-1))[0]

        cam_accum += c.detach().cpu()
        n_ok += 1

    if n_ok == 0:
        return np.zeros((vg.grid_h, vg.grid_w), np.float32), vg.grid_h, vg.grid_w

    cam = (cam_accum / n_ok).numpy()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    return cam.reshape(vg.grid_h, vg.grid_w), vg.grid_h, vg.grid_w

def _resize_to(hm: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    H, W = size_hw
    t = torch.from_numpy(hm).unsqueeze(0).unsqueeze(0).float()
    return F.interpolate(t, size=(H, W), mode="bilinear",
                         align_corners=False)[0,0].numpy()

def _save_overlay(pil: Image.Image, hm: np.ndarray, out: Path):
    import matplotlib
    lo, hi = np.percentile(hm, [PERCENT_LOW, PERCENT_HIGH])
    if hi <= lo:
        hi = lo + 1e-6
    hm = np.clip((hm - lo) / (hi - lo), 0, 1).astype(np.float32)

    if BLUR_SIGMA and BLUR_SIGMA > 0:
        try:
            import cv2
            hm = cv2.GaussianBlur(hm, (0,0), BLUR_SIGMA)
        except:
            pass

    cmap = matplotlib.colormaps.get_cmap("magma")
    col = (cmap(hm)[..., :3] * 255).astype(np.uint8)
    col_img = Image.fromarray(col).resize(pil.size, Image.BILINEAR)

    blend = ALPHA_BLEND * np.asarray(col_img, np.float32) \
          + (1 - ALPHA_BLEND) * np.asarray(pil, np.float32)

    Image.fromarray(blend.clip(0,255).astype(np.uint8)).save(out)


# =========================
# HTML Builder
# =========================
def _build_html(out_root: Path, processed: List[Dict]):
    # unchanged; omitted for brevity
    pass


# =========================
# Main
# =========================
def main():
    t0 = time.time()
    print("="*60)
    print("Population GradCAM: Cardiomegaly + Pleural Effusion")
    print("="*60)

    print(f"\nReading {JSONL} ...")
    data = read_jsonl(JSONL)
    print(f" Total samples: {len(data)}")

    # ------------------------------
    # Select sample candidates
    # ------------------------------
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

    # Prepare folders
    cardio_dir = OUT_ROOT / "cardiomegaly"
    eff_dir = OUT_ROOT / "pleural_effusion"
    cardio_dir.mkdir(parents=True, exist_ok=True)
    eff_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"\nLoading {MODEL_ID} ...")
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

    LLAMA2_CHAT_TEMPLATE = (
        "{% if messages[0]['role']=='system' %}{% set loop_messages=messages[1:] %}{% set sys=messages[0]['content'] %}"
        "{% else %}{% set loop_messages=messages %}{% set sys=false %}{% endif %}"
        "{% for m in loop_messages %}"
        "{% if loop.index0==0 and sys!=false %}{% set c='<<SYS>>\\n'+sys+'\\n<</SYS>>\\n\\n'+m['content'] %}"
        "{% else %}{% set c=m['content'] %}{% endif %}"
        "{% if m['role']=='user' %}{{ bos_token+'[INST] '+c.strip()+' [/INST]' }}"
        "{% else %}{{ ' '+c.strip()+' '+eos_token }}{% endif %}"
        "{% endfor %}"
    )
    if not getattr(model.tokenizer, "chat_template", None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE

    projector = _get_projector(model)
    if projector is None:
        print("ERROR: No projector found.")
        return

    print(" Projector OK.")

    processed = []
    ncard = 0
    neff = 0

    print(f"\nProcessing {len(selected)} images...\n")

    for idx, row in enumerate(selected, start=1):
        img_name = row.get("image") or row.get("images", [None])[0]
        img_path = (IMG_DIR / img_name).resolve()
        img_id = img_path.stem

        print(f"[{idx:3d}/{len(selected)}] {img_id}")

        pil = load_image(img_path)
        W, H = pil.size

        # Generate report
        print("  Generating report...", end="", flush=True)
        try:
            with torch.no_grad():
                report = model.write_radiologic_report(
                    image=pil, temperature=0.2, top_p=0.9
                )
        except Exception as e:
            print(f" ERROR: {e}")
            report = ""

        report = report.strip()
        if not report:
            print(" empty report")
            processed.append({
                "image_id": img_id,
                "image_name": img_name,
                "model_report": "",
                "model_findings": [],
                "model_detected_cardiomegaly": False,
                "model_detected_effusion": False
            })
            continue

        print(f" done.")
        findings = extract_findings(report)
        labels = [f[0] for f in findings]
        print(f"  Findings: {labels}")

        detected_c = "cardiomegaly" in labels
        detected_e = "pleural effusion" in labels

        for finding, out_dir, detected in [
            ("cardiomegaly", cardio_dir, detected_c),
            ("pleural effusion", eff_dir, detected_e),
        ]:
            if not detected:
                print(f"  {finding}: not detected")
                continue

            out_file = out_dir / f"{img_id}.png"

            if out_file.exists():
                print(f"  {finding}: cached")
            else:
                try:
                    cam, gh, gw = _gradcam_for_label(
                        model, pil, projector, finding, K_BLOCKS
                    )

                    cam_full = _resize_to(cam, (H, W))

                    # =====================================
                    #   RAW CAM SAVE (CRITICAL PATCH)
                    # =====================================
                    raw_path = out_dir / f"{img_id}_rawcam.npy"
                    np.save(raw_path, cam_full.astype(np.float32))

                    # Save overlay PNG
                    _save_overlay(pil, cam_full, out_file)

                    print(f"  {finding}: saved")
                except Exception as e:
                    print(f"  {finding}: FAIL {e}")
                    continue

            if finding == "cardiomegaly":
                ncard += 1
            else:
                neff += 1

        processed.append({
            "image_id": img_id,
            "image_name": img_name,
            "model_report": report,
            "model_findings": labels,
            "model_detected_cardiomegaly": detected_c,
            "model_detected_effusion": detected_e
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = (time.time() - t0) / 60
    print("\nDone!")
    print(f" Cardiomegaly heatmaps: {ncard}")
    print(f" Effusion heatmaps:     {neff}")
    print(f" Elapsed: {elapsed:.1f} min")

    # Manifest ----------------------------------------------------
    manifest = {
        "n_samples": len(processed),
        "findings": TARGET_FINDINGS,
        "n_model_detected_cardiomegaly": sum(p["model_detected_cardiomegaly"] for p in processed),
        "n_model_detected_effusion": sum(p["model_detected_effusion"] for p in processed),
        "samples": processed
    }

    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(" Manifest written.")

    # HTML omitted in this version

    print("Done.")

if __name__ == "__main__":
    main()