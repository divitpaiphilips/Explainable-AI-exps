#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA 4-Method Explainability Pipeline

Combines four XAI methods into a single script.
Each method is run independently for every finding.

Methods:
  1. counterfactual        – Counterfactual (spatial occlusion importance)
                             from 5xai.py
  2. counterfactual_fused  – RISE++ dense masks + per-patch counterfactual
                             + SmoothGrad Grad-CAM + attention rollout, fused
                             from counterfactualfinetune1.py
  3. vit_gradcam           – ViT-Grad-CAM (text-conditioned gradient saliency)
                             from gradcam.py
  4. attroll               – Vision-encoder attention rollout + anatomical mask
                             from 5xai.py

Output:
  <out_root>/<image_id>/
        report.txt
        summary.json
        counterfactual/
            f01_<finding>_counterfactual.png  ...
        counterfactual_fused/
            f01_<finding>_counterfactual_fused.png  ...
        vit_gradcam/
            f01_<finding>_vit_gradcam.png  ...
        attroll/
            finding_01_<finding>.png  ...
"""

import os, re, json, shutil, random
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field

# Select physical GPU BEFORE importing torch.
# When running inside Docker with NVIDIA_VISIBLE_DEVICES already set,
# the GPU is remapped to device 0 inside the container — don't override.
if "NVIDIA_VISIBLE_DEVICES" in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
elif "XAI_GPU" in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ["XAI_GPU"])
else:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path(".")
IMG_DIR   = Path(".")
JSONL     = None
OUT_ROOT  = None

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
LIMIT       = 3

XAI_METHODS = [
    "counterfactual",
    "counterfactual_fused",
    "vit_gradcam",
    "attroll",
]

# Image tokens: ViT with 512px / 16px patch = 32x32 = 1024 patches
NUM_IMAGE_TOKENS = 1024
GRID_SIZE = 32
IMAGE_TOKEN_INDEX = -200

# --- Counterfactual (5xai.py) constants ---
OCCLUSION_GRID  = 8   # 8x8 = 64 occlusion cells
OCCLUSION_BATCH = 4   # encode this many occluded images at once

# --- Counterfactual Fused (counterfactualfinetune1.py) constants ---
RISE_MASKS          = 2000
RISE_LOW_RES        = 14
RISE_PROB           = 0.5
RISE_BATCH          = 4
RISE_SOFT           = False
RISE_CENTER_JITTER  = True
BLEND_PPATCH        = 0.55
GCAM_K_BLOCKS       = 4
SMOOTHGRAD_N        = 30
SMOOTHGRAD_SIGMA    = 0.15
ATTN_DISCARD_RATIO  = 0.1
FUSION_ALPHA        = 0.6
HEATMAP_CMAP_FUSED  = "jet"
HEATMAP_ALPHA_FUSED = 0.6
PERCENTILE_LOW_FUSED  = 82.0
PERCENTILE_HIGH_FUSED = 99.5
GAUSS_SIGMA_FUSED   = 2.5
HEATMAP_GAMMA_FUSED = 2.0

# --- Grad-CAM (gradcam.py) constants ---
K_BLOCKS          = 4
BLUR_SIGMA        = 0.7
PERCENT_LOW       = 88.0
PERCENT_HIGH      = 99.7
ALPHA_BLEND       = 0.5


# ================================================================
# CheXpert 14 Labels  &  Variations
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
    "enlarged cardiomediastinum": ["enlarged cardiomediastinum",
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
# Findings extraction  (shared)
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
# I/O helpers  (shared)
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
# Visualisation helpers
# ================================================================
def _norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = x.min(), x.max()
    return np.full_like(x, 0.5) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def normalize_map(x: np.ndarray) -> np.ndarray:
    """attroll-style normalisation."""
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn + 1e-6)


def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def _to_heatmap(arr: np.ndarray, gh: int, gw: int,
                oh: int, ow: int) -> np.ndarray:
    m = arr.reshape(gh, gw)
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).float()
    return F.interpolate(t, size=(oh, ow), mode="bilinear",
                         align_corners=False)[0, 0].numpy()


# ---------- save_heatmap for counterfactual (5xai.py style) ----------
def save_heatmap_crosscount(img: Image.Image, heatmap: np.ndarray,
                            path: Path, alpha: float = 0.5) -> None:
    heatmap = _norm(heatmap)
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("jet")
    colour = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    blend = alpha * np.asarray(colour, np.float32) \
        + (1 - alpha) * np.asarray(img, np.float32)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(path)


# ---------- save_heatmap for counterfactual_fused (counterfactualfinetune1.py style) ----------
def _apply_cxr_mask(hm: np.ndarray) -> np.ndarray:
    H, W = hm.shape
    mask = np.ones((H, W), dtype=np.float32)
    pad_y = int(0.06 * H)
    pad_x = int(0.06 * W)
    mask[:pad_y, :] = 0.0
    mask[-pad_y:, :] = 0.0
    mask[:, :pad_x] = 0.0
    mask[:, -pad_x:] = 0.0
    return hm * mask


def save_heatmap_counterfactual_fused(img: Image.Image, heatmap: np.ndarray,
                                      path: Path, alpha: float = HEATMAP_ALPHA_FUSED) -> None:
    import matplotlib
    heatmap = _apply_cxr_mask(heatmap)
    lo, hi = np.percentile(heatmap, [PERCENTILE_LOW_FUSED, PERCENTILE_HIGH_FUSED])
    if hi <= lo: hi = lo + 1e-6
    heatmap = np.clip((heatmap - lo) / (hi - lo), 0, 1).astype(np.float32)
    heatmap = np.power(heatmap, HEATMAP_GAMMA_FUSED)
    try:
        import cv2
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=GAUSS_SIGMA_FUSED,
                                   sigmaY=GAUSS_SIGMA_FUSED,
                                   borderType=cv2.BORDER_REPLICATE)
    except Exception:
        pass
    cmap = matplotlib.colormaps.get_cmap(HEATMAP_CMAP_FUSED)
    colour = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    blend = alpha * np.asarray(colour, np.float32) + (1 - alpha) * np.asarray(img, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(path)


# ---------- save_heatmap for gradcam (gradcam.py style) ----------
def save_heatmap_gradcam(pil: Image.Image, hm: np.ndarray, out: Path,
                         alpha: float = ALPHA_BLEND) -> None:
    lo, hi = np.percentile(hm, [PERCENT_LOW, PERCENT_HIGH])
    if hi <= lo: hi = lo + 1e-6
    hm = np.clip((hm - lo) / (hi - lo), 0, 1).astype(np.float32)
    if BLUR_SIGMA and BLUR_SIGMA > 0:
        try:
            import cv2
            hm = cv2.GaussianBlur(hm, (0, 0), BLUR_SIGMA)
        except Exception:
            pass
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("magma")
    col = (cmap(hm)[..., :3] * 255).astype(np.uint8)
    col_img = Image.fromarray(col).resize(pil.size, Image.BILINEAR)
    blend = alpha * np.asarray(col_img, np.float32) + (1 - alpha) * np.asarray(pil, np.float32)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(out)


# ---------- save_heatmap for attroll (5xai.py style) ----------
def save_heatmap_attroll(img: Image.Image, heatmap: np.ndarray,
                         path: Path, alpha: float = 0.5) -> None:
    heatmap = normalize_map(heatmap)
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("jet")
    color = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    color = Image.fromarray(color).resize(img.size, resample=Image.BILINEAR)
    img_np = np.asarray(img).astype(np.float32)
    color_np = np.asarray(color).astype(np.float32)
    blended = (alpha * color_np + (1 - alpha) * img_np).clip(0, 255).astype(np.uint8)
    Image.fromarray(blended).save(path)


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
    """Build the LLaMA-2 chat prompt string (user turn only, ending with [/INST])."""
    return (f"{tokenizer.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n"
            f"{USER_MSG.strip()} [/INST]")


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX,
                          return_tensors=None):
    """Tokenise prompt with <image> token handling."""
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
# Vision encoding helpers  (shared)
# ================================================================
@dataclass
class VisionFeatures:
    """Patch activations from the vision tower (no gradient needed)."""
    activations: torch.Tensor   # (1, P, D_vit)
    grid_h: int = 0
    grid_w: int = 0


def _preprocess_image(pil_image: Image.Image, device, dtype):
    """Convert PIL image to preprocessed tensor (1, 1, 512, 512)."""
    from torchvision import transforms
    gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return tf(gray).unsqueeze(0).to(device, dtype=dtype)


def _encode_image_tensor(model, pix_tensor: torch.Tensor):
    """
    Forward pass through the FULL vision tower (all blocks, no gradient).
    Supports batched input.

    Args:
        pix_tensor: (B, 1, 512, 512) preprocessed image tensor
    Returns:
        patches: (B, P, D_vit) patch feature activations
        grid_h, grid_w: spatial grid dimensions
    """
    vt = model.vision_tower

    with torch.no_grad():
        x = vt.conv1(pix_tensor)
        grid_h, grid_w = x.shape[-2], x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (B, P, D)

        if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
            cls = vt.class_embedding.to(x.dtype)
            if cls.dim() == 1:
                cls = cls.unsqueeze(0).unsqueeze(0)
            x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)

        if hasattr(vt, "positional_embedding") and \
                vt.positional_embedding is not None:
            pe = vt.positional_embedding.to(x.dtype)
            x = x + pe[:x.shape[1]]

        x = vt.ln_pre(x)
        x = x.permute(1, 0, 2)  # (S, B, D)

        for block in vt.transformer.resblocks:
            res = x
            x_ln = block.ln_1(x)
            ao, _ = block.attn(x_ln, x_ln, x_ln,
                               need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + block.mlp(block.ln_2(x))

        x = x.permute(1, 0, 2)  # (B, S, D)

        # Apply post layer-norm if the ViT has one
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)

        P = grid_h * grid_w
        patches = x[:, 1:1 + P, :]   # remove CLS token, keep patch tokens

    return patches, grid_h, grid_w


def compute_vision_features(model, pil_image: Image.Image) -> VisionFeatures:
    """Single-image forward through the vision tower."""
    pix = _preprocess_image(pil_image, model.device, model.dtype)
    patches, grid_h, grid_w = _encode_image_tensor(model, pix)
    return VisionFeatures(activations=patches, grid_h=grid_h, grid_w=grid_w)


# ================================================================
# Projector & embedding helpers  (shared)
# ================================================================
def _get_projector(model) -> Optional[nn.Module]:
    """Return the vision-to-LLM projector module (nn.Linear or nn.Sequential)."""
    proj = getattr(model, "vision_proj", None) or \
        getattr(model, "mm_projector", None)
    if proj is not None:
        return proj
    for name, module in model.named_modules():
        if "proj" in name.lower() and isinstance(module, (nn.Linear, nn.Sequential)):
            return module
    return None


def _get_finding_embedding(model, label: str) -> torch.Tensor:
    """
    Tokenise the finding label and embed it in the LLM embedding space.
    Returns: float32 tensor of shape (D_llm,) on CPU.
    """
    ids = model.tokenizer.encode(label, add_special_tokens=False,
                                 return_tensors="pt").to(model.device)
    with torch.no_grad():
        emb = model.llama.embed_tokens(ids).mean(dim=1)[0].float()
    return emb.cpu().detach()


# ================================================================
# Counterfactual fused: ViT forward from conv1 output helper
# (from counterfactualfinetune1.py)
# ================================================================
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


# ################################################################
#                                                                 #
#  METHOD 1 :  COUNTERFACTUAL  (Spatial Occlusion Importance)     #
#                          from 5xai.py                           #
#                                                                 #
# ################################################################

@dataclass
class CounterfactualCache:
    """Pre-computed features for efficient counterfactual analysis."""
    baseline_mean_proj: torch.Tensor    # (D_llm,) L2-normalised
    occluded_mean_projs: torch.Tensor   # (G*G, D_llm) L2-normalised
    grid_n: int = OCCLUSION_GRID


def precompute_counterfactual(model, pil_image: Image.Image,
                              projector: nn.Module) -> CounterfactualCache:
    """
    Encode the baseline image and all spatially-occluded variants through
    the full vision tower + projector.  Called ONCE per image.
    """
    device = model.device
    dtype  = model.dtype

    base_tensor = _preprocess_image(pil_image, device, dtype)
    _, _, th, tw = base_tensor.shape

    proj_dtype = next(projector.parameters()).dtype
    base_patches, _, _ = _encode_image_tensor(model, base_tensor)
    with torch.no_grad():
        base_proj = projector(base_patches.to(proj_dtype))
        baseline_mean = F.normalize(base_proj.float().mean(dim=1), dim=-1)[0]

    grid_n = OCCLUSION_GRID
    cell_h = th // grid_n
    cell_w = tw // grid_n

    occluded_tensors: List[torch.Tensor] = []
    for gi in range(grid_n):
        for gj in range(grid_n):
            occ = base_tensor.clone()
            y1 = gi * cell_h
            y2 = min((gi + 1) * cell_h, th)
            x1 = gj * cell_w
            x2 = min((gj + 1) * cell_w, tw)
            occ[:, :, y1:y2, x1:x2] = 0.0
            occluded_tensors.append(occ)

    all_mean_projs: List[torch.Tensor] = []
    batch_size = OCCLUSION_BATCH

    for start in range(0, len(occluded_tensors), batch_size):
        batch = torch.cat(occluded_tensors[start:start + batch_size], dim=0)
        with torch.no_grad():
            bp, _, _ = _encode_image_tensor(model, batch)
            bp_proj  = projector(bp.to(proj_dtype))
            bp_mean  = F.normalize(bp_proj.float().mean(dim=1), dim=-1)
            all_mean_projs.append(bp_mean.cpu())
        del batch, bp, bp_proj, bp_mean
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    occluded_mean_projs = torch.cat(all_mean_projs, dim=0)

    del occluded_tensors, all_mean_projs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"    Counterfactual cache: {grid_n}x{grid_n} grid, "
          f"{occluded_mean_projs.shape[0]} occlusion cells encoded")

    return CounterfactualCache(
        baseline_mean_proj=baseline_mean.cpu(),
        occluded_mean_projs=occluded_mean_projs,
        grid_n=grid_n,
    )


def compute_counterfactual(
        cf_cache: CounterfactualCache,
        text_emb_llm: torch.Tensor,
        label: str,
        H: int, W: int) -> Optional[np.ndarray]:
    """
    Counterfactual explanation via systematic spatial occlusion.
    Uses the pre-computed CounterfactualCache.
    """
    try:
        text_norm = F.normalize(
            text_emb_llm.unsqueeze(0), dim=-1
        )

        baseline_score = (
            cf_cache.baseline_mean_proj.unsqueeze(0) * text_norm
        ).sum().item()

        occluded_scores = (
            cf_cache.occluded_mean_projs * text_norm
        ).sum(dim=-1).numpy()

        importance = baseline_score - occluded_scores
        importance = importance.reshape(cf_cache.grid_n, cf_cache.grid_n)
        importance = np.maximum(importance, 0.0)

        n_active = (importance > 0).sum()
        print(f"         [counterfactual] baseline={baseline_score:.4f}, "
              f"active={n_active}/{importance.size}, "
              f"importance=[{importance.min():.6f}, {importance.max():.6f}]")

        t = torch.from_numpy(importance).unsqueeze(0).unsqueeze(0).float()
        heatmap = F.interpolate(
            t, size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].numpy()

        return heatmap

    except Exception as e:
        print(f"         [counterfactual] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ################################################################
#                                                                 #
#  METHOD 2 :  COUNTERFACTUAL FUSED                               #
#  (RISE++ + Per-Patch CF + SmoothGrad Grad-CAM + Attn Rollout)  #
#              from counterfactualfinetune1.py                    #
#                                                                 #
# ################################################################

@dataclass
class CFCacheFused:
    """Pre-computed features for the fused counterfactual method."""
    model: Any
    projector: nn.Module
    pix: torch.Tensor                 # (1,1,512,512)
    base_proj_patches: torch.Tensor   # (1,P,D_llm)
    base_mean_norm: torch.Tensor      # (D_llm,)
    base_conv: torch.Tensor           # (1,D_vit,gh,gw) conv1 output on original
    zero_conv: torch.Tensor           # (1,D_vit,gh,gw) conv1 output on black image
    grid_h: int
    grid_w: int
    H: int
    W: int


def precompute_counterfactual_fused(model, pil_image: Image.Image,
                                    projector: nn.Module) -> CFCacheFused:
    device, dtype = model.device, model.dtype
    pix = _preprocess_image(pil_image, device, dtype)
    vt = model.vision_tower
    expected = vt.conv1.weight.dtype
    pix_cast = pix.to(expected) if pix.dtype != expected else pix
    with torch.no_grad():
        base_conv = vt.conv1(pix_cast)
        zero_conv = vt.conv1(torch.zeros_like(pix_cast))
    patches, gh, gw = _vit_forward_from_conv(model, base_conv)
    proj_dtype = next(projector.parameters()).dtype
    with torch.no_grad():
        base_proj = projector(patches.to(proj_dtype)).float()
        base_mean = F.normalize(base_proj.mean(dim=1), dim=-1)[0]
    _, _, H, W = pix.shape
    print(f"    Cache fused: pix={H}x{W}, patches={gh}x{gw}")
    return CFCacheFused(model=model, projector=projector,
                        pix=pix.detach(),
                        base_proj_patches=base_proj.cpu(),
                        base_mean_norm=base_mean.cpu(),
                        base_conv=base_conv.cpu(),
                        zero_conv=zero_conv.cpu(),
                        grid_h=gh, grid_w=gw, H=H, W=W)


def _generate_rise_masks(H, W, N, low_res=8, prob=0.5, soft=False, jitter=True):
    """
    Generate N random masks on CPU as float32 (N,1,H,W).
    They live on CPU to avoid GPU OOM; batches are moved to GPU on the fly.
    """
    base = torch.bernoulli(torch.full((N, 1, low_res, low_res), prob, dtype=torch.float32))
    masks = F.interpolate(base, size=(H, W), mode="bilinear", align_corners=False)
    if not soft:
        masks = (masks >= 0.5).float()

    if jitter:
        max_dy = max(1, H // low_res)
        max_dx = max(1, W // low_res)
        shifts_y = torch.randint(0, max_dy, (N,))
        shifts_x = torch.randint(0, max_dx, (N,))
        rolled = torch.empty_like(masks)
        for i in range(N):
            rolled[i] = torch.roll(masks[i], shifts=(shifts_y[i].item(), shifts_x[i].item()), dims=(1, 2))
        masks = rolled
    return masks


def compute_counterfactual_fused_signal(cf: CFCacheFused, text_emb_llm: torch.Tensor,
                                        label: str,
                                        H_img: int, W_img: int) -> Optional[np.ndarray]:
    """
    Two-signal counterfactual XAI with embedding-space perturbation:
      1) RISE++ dense masks - global saliency at patch grid resolution
      2) Per-patch counterfactual - native per-patch cosine-sim drop
    """
    try:
        model, projector = cf.model, cf.projector
        device = cf.pix.device
        proj_dtype = next(projector.parameters()).dtype

        text_dir = F.normalize(text_emb_llm.to(device).unsqueeze(0), dim=-1)
        base_mean = cf.base_mean_norm.to(device)
        base_proj = cf.base_proj_patches.to(device)
        gh, gw = cf.grid_h, cf.grid_w
        P = gh * gw

        vt = model.vision_tower
        expected_dtype = vt.conv1.weight.dtype
        base_conv = cf.base_conv.to(device=device, dtype=expected_dtype)
        zero_conv = cf.zero_conv.to(device=device, dtype=expected_dtype)

        base_patch_sims = (F.normalize(base_proj, dim=-1) * text_dir.unsqueeze(1)).sum(dim=-1)

        N = RISE_MASKS
        B = RISE_BATCH
        masks_cpu = _generate_rise_masks(gh, gw, N,
                                         low_res=RISE_LOW_RES, prob=RISE_PROB,
                                         soft=RISE_SOFT, jitter=RISE_CENTER_JITTER)

        base_sim = (base_mean.unsqueeze(0) * text_dir).sum()

        sal_map = torch.zeros(gh, gw, dtype=torch.float32, device=device)
        hit_map = torch.zeros(gh, gw, dtype=torch.float32, device=device)
        ppatch_sal = torch.zeros(P, dtype=torch.float32, device=device)
        ppatch_hit = torch.zeros(P, dtype=torch.float32, device=device)

        with torch.no_grad():
            for start in range(0, N, B):
                m = masks_cpu[start:start+B].to(device=device, dtype=torch.float32)
                b_size = m.shape[0]
                m_bin = (m >= 0.5).to(base_conv.dtype)
                masked_conv = base_conv * m_bin + zero_conv * (1.0 - m_bin)
                occ_patches, _, _ = _vit_forward_from_conv(model, masked_conv)
                occ_proj = projector(occ_patches.to(proj_dtype)).float()

                occ_mean = F.normalize(occ_proj.mean(dim=1), dim=-1)
                sims = (occ_mean * text_dir).sum(dim=-1)
                drops = torch.clamp(base_sim - sims, min=0.0).view(-1, 1, 1)
                m_f = m[:, 0].float()
                inv_m = 1.0 - m_f
                sal_map += (drops * inv_m).sum(dim=0)
                hit_map += inv_m.sum(dim=0)

                occ_patch_sims = (F.normalize(occ_proj, dim=-1)
                                  * text_dir.unsqueeze(1)).sum(dim=-1)
                patch_drops = torch.clamp(
                    base_patch_sims - occ_patch_sims, min=0.0)
                m_patch = m_f.reshape(b_size, -1)
                occluded_frac = 1.0 - m_patch
                ppatch_sal += (patch_drops * occluded_frac).sum(dim=0)
                ppatch_hit += occluded_frac.sum(dim=0)

                del m, m_bin, masked_conv, occ_patches, occ_proj, m_f
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del masks_cpu, base_conv, zero_conv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        hit_map = torch.clamp(hit_map, min=1.0)
        rise_map = sal_map / hit_map

        ppatch_hit = torch.clamp(ppatch_hit, min=1.0)
        ppatch_map = (ppatch_sal / ppatch_hit).reshape(gh, gw)

        rise_weight = 1.0 - BLEND_PPATCH
        heatmap = (BLEND_PPATCH * ppatch_map
                   + rise_weight * rise_map).detach().cpu().numpy()

        heatmap = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float()
        heatmap = F.interpolate(heatmap, size=(H_img, W_img),
                                mode="bilinear", align_corners=False)[0, 0].numpy()
        return heatmap

    except Exception as e:
        print(f"         [counterfactual_fused] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# --- Attention rollout sub-method for fused (from counterfactualfinetune1.py) ---
def compute_attention_rollout_fused(model, pil_image: Image.Image,
                                    H_img: int, W_img: int,
                                    discard_ratio: float = ATTN_DISCARD_RATIO,
                                    cf_cache: Optional['CFCacheFused'] = None) -> Optional[np.ndarray]:
    try:
        vt = model.vision_tower
        device = model.device

        if cf_cache is not None:
            expected = vt.conv1.weight.dtype
            base_conv = cf_cache.base_conv.to(device=device, dtype=expected)
        else:
            pix = _preprocess_image(pil_image, device, model.dtype)
            expected = vt.conv1.weight.dtype
            if pix.dtype != expected:
                pix = pix.to(expected)
            with torch.no_grad():
                base_conv = vt.conv1(pix)

        gh, gw = base_conv.shape[-2], base_conv.shape[-1]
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
            x = x.permute(1, 0, 2)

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

        cam = cls_attn.reshape(gh, gw)
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_full = F.interpolate(cam_t, size=(H_img, W_img),
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
        return cam_full

    except Exception as e:
        print(f"         [attn_rollout_fused] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# --- Batched Grad-CAM sub-method for fused (from counterfactualfinetune1.py) ---
def compute_gradcam_batch_fused(model, pil_image: Image.Image, projector: nn.Module,
                                labels: List[str], H_img: int, W_img: int,
                                K_blocks: int = GCAM_K_BLOCKS,
                                cf_cache: Optional['CFCacheFused'] = None) -> Dict[str, Optional[np.ndarray]]:
    results = {label: None for label in labels}
    if not labels:
        return results

    try:
        vt = model.vision_tower
        device, dtype = model.device, model.dtype

        if cf_cache is not None:
            expected = vt.conv1.weight.dtype
            base_conv = cf_cache.base_conv.to(device=device, dtype=expected)
        else:
            pix = _preprocess_image(pil_image, device, dtype)
            expected = vt.conv1.weight.dtype
            if pix.dtype != expected:
                pix = pix.to(expected)
            with torch.no_grad():
                base_conv = vt.conv1(pix)

        gh, gw = base_conv.shape[-2], base_conv.shape[-1]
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
            x = x.permute(1, 0, 2)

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
            ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + b.mlp(b.ln_2(x))

        x = x.permute(1, 0, 2)
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)

        patches = x[:, 1:1 + P, :]

        proj_dtype = next(projector.parameters()).dtype
        projected = projector(patches.to(proj_dtype))
        mean_proj = F.normalize(projected.float().mean(dim=1), dim=-1)

        for li, label in enumerate(labels):
            text_emb = _get_finding_embedding(model, label).to(device)
            text_dir = F.normalize(text_emb.unsqueeze(0), dim=-1)
            score = (mean_proj * text_dir).sum()

            model.zero_grad(set_to_none=True)
            if hasattr(projector, "zero_grad"):
                projector.zero_grad(set_to_none=True)
            for x_in in block_inputs:
                if x_in.grad is not None:
                    x_in.grad = None

            is_last = (li == len(labels) - 1)
            score.backward(retain_graph=not is_last)

            cam_accum = torch.zeros(P, dtype=torch.float32)
            n_ok = 0
            for x_in in block_inputs:
                if x_in.grad is None:
                    continue
                g = x_in.grad.permute(1, 0, 2)
                a = x_in.detach().permute(1, 0, 2)
                gp = g[:, 1:1 + P, :].float()
                ap = a[:, 1:1 + P, :].float()
                w = gp.mean(dim=1, keepdim=True)
                c = F.relu((w * ap).sum(dim=-1))[0]
                cam_accum += c.detach().cpu()
                n_ok += 1

            if n_ok == 0:
                print(f"         [gradcam_fused] no gradients for '{label}'")
                continue

            cam = (cam_accum / n_ok).numpy()
            cam = cam - cam.min()
            if cam.max() > 0:
                cam = cam / cam.max()
            cam = cam.reshape(gh, gw)

            cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
            cam_full = F.interpolate(cam_t, size=(H_img, W_img),
                                     mode="bilinear", align_corners=False)[0, 0].numpy()
            results[label] = cam_full

    except Exception as e:
        print(f"         [gradcam_batch_fused] FAILED: {e}")
        import traceback; traceback.print_exc()

    return results


# --- SmoothGrad wrapper for fused Grad-CAM ---
def compute_smoothgrad_gradcam_fused(model, pil_image: Image.Image, projector: nn.Module,
                                     labels: List[str], H_img: int, W_img: int,
                                     K_blocks: int = GCAM_K_BLOCKS,
                                     n_samples: int = SMOOTHGRAD_N,
                                     sigma: float = SMOOTHGRAD_SIGMA,
                                     cf_cache: Optional['CFCacheFused'] = None
                                     ) -> Dict[str, Optional[np.ndarray]]:
    from torchvision import transforms

    accum = {label: None for label in labels}
    counts = {label: 0 for label in labels}

    vt = model.vision_tower
    device = model.device

    for si in range(n_samples):
        gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        if si > 0:
            noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
            arr = np.clip(arr + noise, 0.0, 1.0)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        t = (t - 0.5) / 0.5
        t = t.to(device, dtype=model.dtype)

        expected = vt.conv1.weight.dtype
        t_cast = t.to(expected) if t.dtype != expected else t
        with torch.no_grad():
            noisy_conv = vt.conv1(t_cast)

        noisy_cf = CFCacheFused(
            model=model, projector=projector,
            pix=t.detach(),
            base_proj_patches=torch.empty(0),
            base_mean_norm=torch.empty(0),
            base_conv=noisy_conv.cpu(),
            zero_conv=torch.empty(0),
            grid_h=noisy_conv.shape[-2],
            grid_w=noisy_conv.shape[-1],
            H=512, W=512,
        )

        sample_maps = compute_gradcam_batch_fused(
            model, pil_image, projector, labels, H_img, W_img,
            K_blocks=K_blocks, cf_cache=noisy_cf
        )

        for label in labels:
            m = sample_maps.get(label)
            if m is not None:
                if accum[label] is None:
                    accum[label] = np.zeros_like(m, dtype=np.float64)
                accum[label] += m.astype(np.float64)
                counts[label] += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = {}
    for label in labels:
        if accum[label] is not None and counts[label] > 0:
            avg = (accum[label] / counts[label]).astype(np.float32)
            results[label] = avg
        else:
            results[label] = None
    return results


# --- Fusion of all signals (from counterfactualfinetune1.py) ---
def fuse_heatmaps(cf_map: np.ndarray,
                  gcam_map: Optional[np.ndarray],
                  attn_map: Optional[np.ndarray] = None,
                  alpha: float = FUSION_ALPHA) -> np.ndarray:
    maps = []
    norms = []

    cf_n = _norm01(cf_map.astype(np.float32))
    maps.append(cf_n)
    norms.append(cf_n)

    if gcam_map is not None:
        gcam_n = _norm01(gcam_map.astype(np.float32))
        maps.append(gcam_n)
        norms.append(gcam_n)

    if attn_map is not None:
        attn_n = _norm01(attn_map.astype(np.float32))
        maps.append(attn_n)
        norms.append(attn_n)

    if len(maps) == 1:
        return maps[0]

    weights = np.array([np.std(m) + 1e-8 for m in norms], dtype=np.float32)
    weights /= weights.sum()
    additive = np.zeros_like(maps[0])
    for w, m in zip(weights, maps):
        additive += w * m

    product = maps[0].copy()
    for m in maps[1:]:
        product *= m
    product = _norm01(product)

    fused = alpha * additive + (1.0 - alpha) * product
    return _norm01(fused)


# ################################################################
#                                                                 #
#  METHOD 3 :  VIT-GRAD-CAM  (Text-conditioned Gradient Saliency)#
#                          from gradcam.py                        #
#                                                                 #
# ################################################################

@dataclass
class VisionGrid:
    patches: torch.Tensor  # (1,S,D) including CLS
    grid_h: int
    grid_w: int


def _encode_vision_grid(model, pil: Image.Image) -> VisionGrid:
    vt = model.vision_tower
    dev, dtype = model.device, model.dtype
    x = _preprocess_image(pil, dev, dtype)
    with torch.no_grad():
        x = vt.conv1(x)
        gh, gw = x.shape[-2], x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
            cls = vt.class_embedding.to(x.dtype)
            if cls.dim() == 1: cls = cls.unsqueeze(0).unsqueeze(0)
            x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
        if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
            pe = vt.positional_embedding.to(x.dtype)
            x = x + pe[:x.shape[1]]
        x = vt.ln_pre(x)
        x = x.permute(1, 0, 2)
    return VisionGrid(patches=x.permute(1, 0, 2), grid_h=gh, grid_w=gw)


def _text_embedding_llm(model, label: str) -> torch.Tensor:
    ids = model.tokenizer.encode(label, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        emb = model.llama.embed_tokens(ids).mean(dim=1)[0].float()
    return emb


def _gradcam_for_label(model, pil: Image.Image, projector: nn.Module,
                       label: str, K_blocks: int) -> Tuple[np.ndarray, int, int]:
    """
    Returns (heatmap_gh_gw in [0,1], gh, gw)
    """
    vt = model.vision_tower
    dev, dtype = model.device, model.dtype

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
        ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
        x = res + ao
        x = x + b.mlp(b.ln_2(x))

    x = x.permute(1, 0, 2)
    if hasattr(vt, "ln_post"):
        x = vt.ln_post(x)

    P = vg.grid_h * vg.grid_w
    patches = x[:, 1:1 + P, :]

    proj_dtype = next(projector.parameters()).dtype
    with torch.enable_grad():
        projected = projector(patches.to(proj_dtype))
        mean_proj = F.normalize(projected.float().mean(dim=1), dim=-1)
        text_emb = F.normalize(_text_embedding_llm(model, label).unsqueeze(0).to(dev), dim=-1)
        score = (mean_proj * text_emb).sum()

    model.zero_grad(set_to_none=True)
    if hasattr(projector, "zero_grad"): projector.zero_grad(set_to_none=True)
    score.backward()

    cam_accum = torch.zeros(P, dtype=torch.float32)
    n_ok = 0
    for x_in in block_inputs:
        if x_in.grad is None: continue
        g = x_in.grad.permute(1, 0, 2)
        a = x_in.detach().permute(1, 0, 2)
        gp = g[:, 1:1 + P, :].float()
        ap = a[:, 1:1 + P, :].float()
        w = gp.mean(dim=1, keepdim=True)
        c = F.relu((w * ap).sum(dim=-1))[0]
        cam_accum += c.detach().cpu()
        n_ok += 1

    if n_ok == 0:
        return np.zeros((vg.grid_h, vg.grid_w), np.float32), vg.grid_h, vg.grid_w

    cam = (cam_accum / n_ok).numpy()
    cam = cam - cam.min()
    if cam.max() > 0: cam = cam / cam.max()
    cam = cam.reshape(vg.grid_h, vg.grid_w)
    return cam, vg.grid_h, vg.grid_w


def _resize_to(hm: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    H, W = size_hw
    t = torch.from_numpy(hm).unsqueeze(0).unsqueeze(0).float()
    r = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    return r


# ################################################################
#                                                                 #
#  METHOD 4 :  ATTROLL  (Attention Rollout + Anatomical Mask)     #
#                          from 5xai.py                           #
#                                                                 #
# ################################################################

# -------- Vision-encoder attention rollout --------
def compute_vision_attention_heatmap(model, pil_image: Image.Image,
                                     img_size: Tuple[int, int]) -> Optional[np.ndarray]:
    H, W = img_size

    try:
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
            x = vt.conv1(pixel_values)
            grid_h, grid_w = x.shape[-2], x.shape[-1]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

            if hasattr(vt, 'class_embedding') and vt.class_embedding is not None:
                cls_emb = vt.class_embedding.to(x.dtype)
                if cls_emb.dim() == 1:
                    cls_emb = cls_emb.unsqueeze(0).unsqueeze(0)
                cls_tokens = cls_emb.expand(x.shape[0], -1, -1)
                x = torch.cat([cls_tokens, x], dim=1)

            if hasattr(vt, 'positional_embedding') and vt.positional_embedding is not None:
                pos_emb = vt.positional_embedding.to(x.dtype)
                if pos_emb.shape[0] >= x.shape[1]:
                    x = x + pos_emb[:x.shape[1]]
                else:
                    x = x + pos_emb

            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)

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
            return None

        use_layers = attentions[-4:] if len(attentions) >= 4 else attentions

        rollout = None
        for attn in use_layers:
            attn = attn.mean(dim=1).float()
            eye = torch.eye(attn.size(-1), device=attn.device).unsqueeze(0)
            attn = attn + eye
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
            rollout = attn if rollout is None else rollout @ attn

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
        print(f"    Error in vision attention: {e}")
        import traceback
        traceback.print_exc()
        return None


# -------- Anatomical region priors --------
FINDING_ANATOMY = {
    "no finding": (0.5, 0.5, 0.45, 0.45),
    "enlarged cardiomediastinum": (0.5, 0.4, 0.15, 0.35),
    "cardiomegaly": (0.5, 0.55, 0.25, 0.25),
    "lung opacity": (0.5, 0.5, 0.4, 0.4),
    "lung lesion": (0.5, 0.45, 0.35, 0.35),
    "edema": (0.5, 0.45, 0.3, 0.3),
    "consolidation": (0.5, 0.7, 0.35, 0.2),
    "pneumonia": (0.5, 0.7, 0.35, 0.2),
    "atelectasis": (0.5, 0.7, 0.3, 0.2),
    "pneumothorax": (0.35, 0.25, 0.25, 0.3),
    "pleural effusion": (0.5, 0.8, 0.4, 0.15),
    "pleural other": (0.25, 0.5, 0.15, 0.4),
    "fracture": (0.25, 0.5, 0.2, 0.4),
    "support devices": (0.5, 0.35, 0.3, 0.3),
}


def create_anatomical_mask(finding: str, img_size: Tuple[int, int]) -> np.ndarray:
    H, W = img_size
    finding_lower = finding.lower().strip()
    anatomy = FINDING_ANATOMY.get(finding_lower, (0.5, 0.5, 0.35, 0.35))

    x_center, y_center, x_spread, y_spread = anatomy

    y_coords = np.linspace(0, 1, H)
    x_coords = np.linspace(0, 1, W)
    xx, yy = np.meshgrid(x_coords, y_coords)

    gauss_x = np.exp(-((xx - x_center) ** 2) / (2 * x_spread ** 2))
    gauss_y = np.exp(-((yy - y_center) ** 2) / (2 * y_spread ** 2))
    mask = gauss_x * gauss_y

    mask = 0.2 + 0.8 * (mask / (mask.max() + 1e-8))
    return mask


# ================================================================
# Process one image  (all 4 methods)
# ================================================================
def process_image(model, pil_image: Image.Image, img_path: Path,
                  out_dir: Path, gt_report: str = "",
                  projector: Optional[nn.Module] = None,
                  include_negative_heatmaps: bool = False) -> int:

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create method sub-directories
    method_dirs = {}
    for method in XAI_METHODS:
        md = out_dir / method
        md.mkdir(parents=True, exist_ok=True)
        method_dirs[method] = md

    W_img, H_img = pil_image.size

    # 1) Generate report ---------------------------------------------------
    print("    Generating report ...")
    model.eval()
    with torch.no_grad():
        try:
            report = model.write_radiologic_report(
                image=pil_image, temperature=0.2, top_p=0.9,
            )
        except Exception as e:
            print(f"    ERROR report: {e}")
            report = ""

    report = report.strip()
    if not report:
        (out_dir / "error.txt").write_text("Empty report", encoding="utf-8")
        return 0
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print(f"    Report: {report[:120]}...")

    # 2) Extract findings from generated report (14 CheXpert labels) -------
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
        print(f"    GT Findings ({len(gt_list)}): {gt_list}")

    if not findings:
        finding_labels = ["no finding"]
    print(f"    Model Findings ({len(finding_labels)}): {finding_labels}")

    if gt_report:
        matched  = set(finding_labels) & set(gt_list)
        m_only   = set(finding_labels) - set(gt_list)
        gt_only  = set(gt_list) - set(finding_labels)
        print(f"    Matched: {sorted(matched) if matched else '(none)'}")
        if m_only:
            print(f"    Model-only: {sorted(m_only)}")
        if gt_only:
            print(f"    GT-only (missed): {sorted(gt_only)}")

        # Only generate heatmaps for findings that match GT
        findings = [(label, s, e) for label, s, e in findings if label in matched]
        finding_labels = [f[0] for f in findings]
        if not findings:
            print("    No matched findings with GT -> skip heatmaps")
            _write_summary(out_dir, img_path, report, finding_labels,
                           gt_report, gt_list, 0)
            return 0
        print(f"    Generating heatmaps for matched findings only: {finding_labels}")

    if not findings:
        print("    No actionable findings -> skip heatmaps")
        _write_summary(out_dir, img_path, report, finding_labels,
                       gt_report, gt_list, 0)
        return 0

    # ==================================================================
    # Pre-compute shared caches / features  (once per image)
    # ==================================================================

    # ---- [counterfactual] Pre-compute occlusion cache (5xai.py style) ----
    cf_cache = None
    if projector is not None:
        print("    [counterfactual] Pre-computing occlusion cache ...")
        try:
            cf_cache = precompute_counterfactual(model, pil_image, projector)
        except Exception as e:
            print(f"    Counterfactual pre-compute FAILED: {e}")
            import traceback; traceback.print_exc()

    # ---- [counterfactual_fused] Pre-compute fused cache ----
    cf_cache_fused = None
    if projector is not None:
        print("    [counterfactual_fused] Pre-computing fused cache ...")
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cf_cache_fused = precompute_counterfactual_fused(model, pil_image, projector)
        except Exception as e:
            print(f"    Counterfactual fused pre-compute FAILED: {e}")
            import traceback; traceback.print_exc()

    # ---- [counterfactual_fused] SmoothGrad Grad-CAM (all findings at once) ----
    all_labels = [label for label, _, _ in findings]
    gcam_maps_fused = {}
    if projector is not None and cf_cache_fused is not None:
        print(f"    [counterfactual_fused] Computing SmoothGrad Grad-CAM (N={SMOOTHGRAD_N}) ...")
        gcam_maps_fused = compute_smoothgrad_gradcam_fused(
            model, pil_image, projector,
            all_labels, H_img, W_img,
            cf_cache=cf_cache_fused
        )

    # ---- [counterfactual_fused] Attention rollout (class-agnostic, once per image) ----
    attn_map_fused = None
    if cf_cache_fused is not None:
        print("    [counterfactual_fused] Computing ViT attention rollout ...")
        attn_map_fused = compute_attention_rollout_fused(
            model, pil_image, H_img, W_img,
            cf_cache=cf_cache_fused
        )
        if attn_map_fused is not None:
            print("    [counterfactual_fused] attn_rollout OK")
        else:
            print("    [counterfactual_fused] attn_rollout FAILED — will fuse without it")

    # ---- [attroll] Vision encoder attention rollout (base heatmap) ----
    print("    [attroll] Computing vision attention rollout ...")
    base_heatmap_attroll = compute_vision_attention_heatmap(
        model, pil_image, (H_img, W_img))
    if base_heatmap_attroll is None:
        print("    [attroll] Failed, using uniform fallback")
        base_heatmap_attroll = np.ones((H_img, W_img), dtype=np.float32)

    # ==================================================================
    # Generate heatmaps: one per finding per method
    # ==================================================================
    count = 0
    for fi, (label, _, _) in enumerate(findings, start=1):
        safe = label.lower().replace(" ", "_").replace("/", "_")[:25]
        print(f"      {fi}. {label}")

        # Finding text embedding in LLM space (shared by methods 1-3)
        f_emb = _get_finding_embedding(model, label)

        # ---- METHOD 1: counterfactual (5xai.py) ----
        if cf_cache is not None:
            hm = compute_counterfactual(
                cf_cache, f_emb, label, H_img, W_img)
            if hm is not None:
                save_heatmap_crosscount(
                    pil_image, hm,
                    method_dirs["counterfactual"] / f"f{fi:02d}_{safe}_counterfactual.png")
                count += 1
                print(f"         -> saved counterfactual")
            else:
                print(f"         FAIL counterfactual")
        else:
            print(f"         SKIP counterfactual (no projector/cache)")

        # ---- METHOD 2: counterfactual_fused (counterfactualfinetune1.py) ----
        if cf_cache_fused is not None:
            cf_hm = compute_counterfactual_fused_signal(
                cf_cache_fused, f_emb, label, H_img, W_img)
            gcam_hm = gcam_maps_fused.get(label)

            if cf_hm is not None:
                hm = fuse_heatmaps(cf_hm, gcam_hm, attn_map_fused)
                save_heatmap_counterfactual_fused(
                    pil_image, hm,
                    method_dirs["counterfactual_fused"] / f"f{fi:02d}_{safe}_counterfactual_fused.png")
                count += 1
                tags = []
                if gcam_hm is not None: tags.append("smoothgrad")
                if attn_map_fused is not None: tags.append("attn_rollout")
                fused_tag = "+" + "+".join(tags) if tags else ""
                print(f"         -> saved counterfactual_fused{fused_tag}")
            elif gcam_hm is not None:
                hm = gcam_hm
                if attn_map_fused is not None:
                    hm = fuse_heatmaps(gcam_hm, None, attn_map_fused)
                save_heatmap_counterfactual_fused(
                    pil_image, hm,
                    method_dirs["counterfactual_fused"] / f"f{fi:02d}_{safe}_counterfactual_fused.png")
                count += 1
                print(f"         -> saved counterfactual_fused (gradcam-only fallback)")
            else:
                print(f"         FAIL counterfactual_fused: no heatmap signals available")
        else:
            print(f"         SKIP counterfactual_fused (no projector/cache)")

        # ---- METHOD 3: vit_gradcam (gradcam.py) ----
        if projector is not None:
            try:
                cam_gg, gh, gw = _gradcam_for_label(model, pil_image, projector, label, K_BLOCKS)
                cam_full = _resize_to(cam_gg, (H_img, W_img))
                save_heatmap_gradcam(
                    pil_image, cam_full,
                    method_dirs["vit_gradcam"] / f"f{fi:02d}_{safe}_vit_gradcam.png")
                count += 1
                print(f"         -> saved vit_gradcam")
            except Exception as e:
                print(f"         FAIL vit_gradcam: {e}")
        else:
            print(f"         SKIP vit_gradcam (no projector)")

        # ---- METHOD 4: attroll (5xai.py) ----
        anatomical_mask = create_anatomical_mask(label, (H_img, W_img))
        finding_heatmap = base_heatmap_attroll * anatomical_mask
        finding_heatmap = normalize_map(finding_heatmap)
        out_path = method_dirs["attroll"] / f"finding_{fi:02d}_{safe}.png"
        save_heatmap_attroll(pil_image, finding_heatmap, out_path)
        count += 1
        print(f"         -> saved attroll")

        # Clear intermediate grad state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Clean up
    _write_summary(out_dir, img_path, report, finding_labels,
                   gt_report, gt_list, count)

    del cf_cache, cf_cache_fused
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return count


def _write_summary(out_dir, img_path, report, finding_labels,
                   gt_report, gt_list, count):
    m_set, gt_set = set(finding_labels), set(gt_list)
    summary = {
        "image": img_path.name,
        "report": report,
        "findings": finding_labels,
        "gt_report": gt_report or None,
        "gt_findings": gt_list or None,
        "matched": sorted(m_set & gt_set) if gt_report else None,
        "model_only": sorted(m_set - gt_set) if gt_report else None,
        "gt_only": sorted(gt_set - m_set) if gt_report else None,
        "xai_methods": XAI_METHODS,
        "num_heatmaps": count,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


# ================================================================
# Model caching
# ================================================================
_model_cache = None

def load_model_once():
    """
    Load CXR-LLaVA model only once,
    reuse for multiple images.
    """
    global _model_cache
    if _model_cache:
        return _model_cache
    print("Loading CXR-LLaVA model once...")
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig = _mu.get_total_byte_count
        def patched(model, device_map, quant):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig(model, device_map, quant)
        _mu.get_total_byte_count = patched

    # Patch LlamaTokenizer.from_pretrained to strip 'add_special_tokens' kwarg
    # which conflicts with the inherited method of the same name.
    from transformers import LlamaTokenizer as _LT
    _orig_from_pt = _LT.from_pretrained.__func__
    @classmethod
    def _safe_from_pretrained(cls, *args, **kwargs):
        kwargs.pop("add_special_tokens", None)
        return _orig_from_pt(cls, *args, **kwargs)
    _LT.from_pretrained = _safe_from_pretrained

    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"":0} if DEVICE.type == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager"
    )
    model.eval()
    if not getattr(model.tokenizer, "chat_template", None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE
    projector = _get_projector(model)
    _model_cache = (model, projector)
    return _model_cache


# ================================================================
# CLI wrapper
# ================================================================
def run_pipeline_cli(input_path: str, out_root: Path):
    p = Path(input_path)
    # Case 1: Single image (PNG/JPG)
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
        print("[CLI] Single image mode")
        pil = load_image(p)
        sid = p.stem
        sample_dir = out_root / sid
        sample_dir.mkdir(parents=True, exist_ok=True)
        # Model loading
        model, projector = load_model_once()
        # No GT report in single-image mode
        process_image(model, pil, p, sample_dir,
                      gt_report="", projector=projector)
        return
    # Case 2: JSONL file (like original MIMIC layout)
    elif p.suffix.lower() == ".jsonl":
        print("[CLI] JSONL dataset mode")
        # adjust global paths
        global JSONL, IMG_DIR, DATA_ROOT
        JSONL = p
        DATA_ROOT = p.parent
        IMG_DIR = DATA_ROOT / "images"
        model, projector = load_model_once()
        data = read_jsonl(JSONL)
        for row in data[:LIMIT]:
            img_name = row.get("image")
            img_path = IMG_DIR / img_name
            pil = load_image(img_path)
            sid = img_path.stem
            sample_dir = out_root / sid
            gt = _extract_gt_report(row)
            process_image(model, pil, img_path, sample_dir,
                          gt_report=gt, projector=projector)
        return
    # Case 3: Folder containing images
    elif p.is_dir():
        print("[CLI] Folder mode")
        model, projector = load_model_once()
        for img_file in p.iterdir():
            if img_file.suffix.lower() in [".png",".jpg",".jpeg"]:
                pil = load_image(img_file)
                sid = img_file.stem
                sample_dir = out_root / sid
                sample_dir.mkdir(exist_ok=True, parents=True)
                process_image(model, pil, img_file, sample_dir,
                              gt_report="", projector=projector)
        return
    else:
        raise ValueError(f"Unsupported input: {input_path}")


# ================================================================
# main
# ================================================================
def main():
    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device : {DEVICE}")
    print(f"Output : {OUT_ROOT}")
    print(f"Methods: {XAI_METHODS}")
    print()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Patch: newer transformers expects `all_tied_weights_keys` on models.
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig_get_total = _mu.get_total_byte_count
        def _patched_get_total(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig_get_total(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched_get_total

    # Patch LlamaTokenizer.from_pretrained to strip 'add_special_tokens' kwarg
    from transformers import LlamaTokenizer as _LT2
    _orig_from_pt2 = _LT2.from_pretrained.__func__
    @classmethod
    def _safe_from_pretrained2(cls, *args, **kwargs):
        kwargs.pop("add_special_tokens", None)
        return _orig_from_pt2(cls, *args, **kwargs)
    _LT2.from_pretrained = _safe_from_pretrained2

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

    # Get the vision-to-LLM projector (needed for methods 1,2,3)
    projector = _get_projector(model)
    if projector is not None:
        try:
            for layer in (projector.modules() if hasattr(projector, 'modules')
                          else [projector]):
                if isinstance(layer, nn.Linear):
                    print(f"Projector: {layer.in_features} -> "
                          f"{layer.out_features}")
                    break
        except Exception:
            print(f"Projector found: {type(projector).__name__}")
        print()
    else:
        print("WARNING: no vision projector found — "
              "methods counterfactual, counterfactual_fused, vit_gradcam "
              "require it and will be skipped\n")

    data = read_jsonl(JSONL)[:LIMIT]
    total = 0

    for idx, row in enumerate(data, start=1):
        img_name = row.get("image") or (
            row.get("images", [None])[0] if row.get("images") else None)
        if not img_name:
            continue
        img_path = (IMG_DIR / img_name).resolve()
        if not img_path.exists():
            print(f"[{idx}] SKIP: {img_path}")
            continue

        pil = load_image(img_path)
        sid = get_image_id(img_path)
        sample_dir = OUT_ROOT / sid
        gt_report = _extract_gt_report(row)

        print(f"[{idx}] {img_path.name} -> {sample_dir}")
        n = process_image(model, pil, img_path, sample_dir,
                          gt_report=gt_report, projector=projector)
        total += n
        print(f"    -> {n} heatmaps\n")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done -- {total} heatmaps in {OUT_ROOT}")


if __name__ == "__main__":
    import argparse, uuid
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,
        help="Path to single image, JSONL, or folder")
    parser.add_argument("--out", default=None,
        help="Optional output folder")
    args = parser.parse_args()
    # Compute a unique output folder if not given
    run_id = uuid.uuid4().hex[:8]
    out_root = Path(args.out) if args.out else Path(f"workspace/outputs/{run_id}")
    out_root.mkdir(parents=True, exist_ok=True)
    # Run wrapper
    run_pipeline_cli(args.input, out_root)
