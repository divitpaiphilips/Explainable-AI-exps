#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Counterfactual + Grad-CAM + Attention Rollout XAI Pipeline
=====================================================================
Five attribution signals fused into a single heatmap per finding:

  1. RISE++ dense randomized masks     – pixel-level global saliency
  2. Per-patch counterfactual           – native 32×32 per-patch cosine-sim drop
  3. SmoothGrad Grad-CAM               – noise-averaged gradient attribution
  4. ViT attention rollout              – multi-layer "where the model looked"

Signals 1–2 answer "what happens if this region is removed?" (perturbation).
Signal 3 answers "how sensitive is the score to each patch?" (gradient).
Signal 4 answers "where did the vision encoder attend?" (attention).

Fusion uses an additive + multiplicative ensemble:
  fused = α*(weighted_add) + (1-α)*(element-wise product)
This ensures only regions agreed upon by multiple signals survive.

Output:
  <OUT_ROOT>/<image_id>/
      report.txt
      summary.json
      counterfactual/
          f01_<finding>_counterfactual.png  ...
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import re, json, shutil, random
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from PIL import Image
from transformers import AutoModel


# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_ROOT  = Path("local/xainewtest/localization/output")

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
TARGET_INDICES = [2, 26, 57]   # 1-based JSONL line numbers

XAI_METHODS = ["counterfactual", "smoothgrad_gradcam", "attention_rollout"]

# ViT geometry: 512px input / 16px patch -> 32x32 patch grid
NUM_IMAGE_TOKENS = 1024
GRID_SIZE = 32
IMAGE_TOKEN_INDEX = -200


# ================================================================
# Counterfactual hyperparameters (speed/quality trade-offs)
# ================================================================
# --- RISE++ (dense random masks) ---
RISE_MASKS          = 2000    # total random masks (higher for convergence)
RISE_LOW_RES        = 14      # low-res Bernoulli grid (higher → finer)
RISE_PROB           = 0.5     # Bernoulli prob for 1s
RISE_BATCH          = 4       # batch size for mask evaluation (fits 16GB GPU)
RISE_SOFT           = False   # True -> soft (0..1), False -> hard (0/1)
RISE_CENTER_JITTER  = True    # random roll to avoid lattice artifacts

# --- Per-Patch Counterfactual ---
# Uses same RISE masks but scores per-patch cosine sim for native 32×32 map.

# --- Heatmap blending (within counterfactual) ---
BLEND_PPATCH        = 0.55    # per-patch counterfactual weight
# RISE pixel-level map gets 1 - BLEND_PPATCH = 0.45

# --- Grad-CAM ---
GCAM_K_BLOCKS       = 4       # last K ViT transformer blocks for Grad-CAM

# --- SmoothGrad ---
SMOOTHGRAD_N        = 30      # number of noisy samples to average
SMOOTHGRAD_SIGMA    = 0.15    # noise std (relative to pixel range)

# --- Attention Rollout ---
ATTN_DISCARD_RATIO  = 0.1     # fraction of lowest-attention to zero out

# --- Final fusion ---
FUSION_ALPHA        = 0.6     # additive vs multiplicative balance (higher = more additive)

# --- Heatmap rendering ---
HEATMAP_CMAP        = "jet"
HEATMAP_ALPHA       = 0.6
PERCENTILE_LOW      = 82.0
PERCENTILE_HIGH     = 99.5
GAUSS_SIGMA         = 2.5
HEATMAP_GAMMA       = 2.0     # power-law sharpening: suppress low values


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
# Visualisation helpers
# ================================================================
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

def save_heatmap_counterfactual(img: Image.Image, heatmap: np.ndarray,
                                path: Path, alpha: float = HEATMAP_ALPHA) -> None:
    import matplotlib
    heatmap = _apply_cxr_mask(heatmap)
    lo, hi = np.percentile(heatmap, [PERCENTILE_LOW, PERCENTILE_HIGH])
    if hi <= lo: hi = lo + 1e-6
    heatmap = np.clip((heatmap - lo) / (hi - lo), 0, 1).astype(np.float32)
    # Power-law sharpening: push low-activation pixels toward 0
    heatmap = np.power(heatmap, HEATMAP_GAMMA)
    try:
        import cv2
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=GAUSS_SIGMA, sigmaY=GAUSS_SIGMA,
                                   borderType=cv2.BORDER_REPLICATE)
    except Exception:
        pass
    cmap = matplotlib.colormaps.get_cmap(HEATMAP_CMAP)
    colour = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    blend = alpha * np.asarray(colour, np.float32) + (1 - alpha) * np.asarray(img, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(path)


def _save_heatmap_with_bbox(img: Image.Image, heatmap: np.ndarray,
                            bbox: List[int], finding: str, region: str,
                            confidence: float, path: Path,
                            alpha: float = HEATMAP_ALPHA) -> None:
    """Save heatmap overlay with bounding box, label text, and confidence."""
    import matplotlib
    heatmap = _apply_cxr_mask(heatmap.copy())
    lo, hi = np.percentile(heatmap, [PERCENTILE_LOW, PERCENTILE_HIGH])
    if hi <= lo: hi = lo + 1e-6
    heatmap = np.clip((heatmap - lo) / (hi - lo), 0, 1).astype(np.float32)
    heatmap = np.power(heatmap, HEATMAP_GAMMA)
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=GAUSS_SIGMA,
                               sigmaY=GAUSS_SIGMA,
                               borderType=cv2.BORDER_REPLICATE)
    cmap = matplotlib.colormaps.get_cmap(HEATMAP_CMAP)
    colour = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    blend = alpha * np.asarray(colour, np.float32) + (1 - alpha) * np.asarray(img, np.float32)
    canvas = blend.clip(0, 255).astype(np.uint8)

    # Draw bounding box
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Label text: "finding  conf"
    label_text = f"{finding}  {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(canvas.shape[1], canvas.shape[0]) / 800)
    thickness = max(1, int(font_scale * 2))
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

    # Background rectangle for text
    txt_y = max(y1 - 8, th + 6)
    cv2.rectangle(canvas, (x1, txt_y - th - 4), (x1 + tw + 6, txt_y + 4),
                  (0, 0, 0), cv2.FILLED)
    cv2.putText(canvas, label_text, (x1 + 3, txt_y),
                font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)

    # Region label (smaller, below bbox)
    region_text = region.replace("_", " ")
    r_scale = font_scale * 0.65
    r_thick = max(1, int(r_scale * 2))
    cv2.putText(canvas, region_text, (x1 + 3, y2 + int(th * 0.8) + 6),
                font, r_scale, (255, 255, 255), r_thick, cv2.LINE_AA)

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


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
    # Keep TORCH_DTYPE for storage; we’ll cast right before vt.conv1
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


def _encode_image_tensor(model, pix_tensor: torch.Tensor):
    """Full ViT encoding from pixel tensor (no gradient)."""
    vt = model.vision_tower
    expected = vt.conv1.weight.dtype
    if pix_tensor.dtype != expected:
        pix_tensor = pix_tensor.to(expected)
    with torch.no_grad():
        conv_out = vt.conv1(pix_tensor)
    return _vit_forward_from_conv(model, conv_out)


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
# Counterfactual (RISE++ + Patch-IG)
# ================================================================
@dataclass
class CFCache:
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

def precompute_counterfactual(model, pil_image: Image.Image, projector: nn.Module) -> CFCache:
    device, dtype = model.device, model.dtype
    pix = _preprocess_image(pil_image, device, dtype)                        # (1,1,512,512)
    vt = model.vision_tower
    expected = vt.conv1.weight.dtype
    pix_cast = pix.to(expected) if pix.dtype != expected else pix
    with torch.no_grad():
        base_conv = vt.conv1(pix_cast)                                       # (1,D,gh,gw)
        zero_conv = vt.conv1(torch.zeros_like(pix_cast))                     # (1,D,gh,gw)
    patches, gh, gw = _vit_forward_from_conv(model, base_conv)               # (1,P,D_vit)
    proj_dtype = next(projector.parameters()).dtype
    with torch.no_grad():
        base_proj = projector(patches.to(proj_dtype)).float()                # (1,P,D_llm)
        base_mean = F.normalize(base_proj.mean(dim=1), dim=-1)[0]            # (D,)
    _, _, H, W = pix.shape
    print(f"    Cache: pix={H}x{W}, patches={gh}x{gw}")
    return CFCache(model=model, projector=projector,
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
    return masks  # (N,1,H,W) on CPU, float32

def compute_counterfactual(cf: CFCache, text_emb_llm: torch.Tensor, label: str,
                           H_img: int, W_img: int) -> Optional[np.ndarray]:
    """
    Two-signal counterfactual XAI with embedding-space perturbation:
      1) RISE++ dense masks – global saliency at patch grid resolution
      2) Per-patch counterfactual – native per-patch cosine-sim drop
    Perturbation is applied in embedding space (post-conv1) to skip redundant
    convolution, giving a significant speedup.
    """
    try:
        model, projector = cf.model, cf.projector
        device = cf.pix.device
        proj_dtype = next(projector.parameters()).dtype

        text_dir = F.normalize(text_emb_llm.to(device).unsqueeze(0), dim=-1)  # (1,D)
        base_mean = cf.base_mean_norm.to(device)                               # (D,)
        base_proj = cf.base_proj_patches.to(device)                            # (1,P,D)
        gh, gw = cf.grid_h, cf.grid_w
        P = gh * gw

        # Move cached conv outputs to GPU for embedding-space perturbation
        vt = model.vision_tower
        expected_dtype = vt.conv1.weight.dtype
        base_conv = cf.base_conv.to(device=device, dtype=expected_dtype)       # (1,D,gh,gw)
        zero_conv = cf.zero_conv.to(device=device, dtype=expected_dtype)       # (1,D,gh,gw)

        # Baseline per-patch cosine similarity  (1,P)
        base_patch_sims = (F.normalize(base_proj, dim=-1) * text_dir.unsqueeze(1)).sum(dim=-1)

        # --- 1) RISE++ dense masks + 2) Per-patch counterfactual ---
        N = RISE_MASKS
        B = RISE_BATCH
        # Generate masks at patch-grid resolution (not pixel resolution)
        masks_cpu = _generate_rise_masks(gh, gw, N,
                                         low_res=RISE_LOW_RES, prob=RISE_PROB,
                                         soft=RISE_SOFT, jitter=RISE_CENTER_JITTER)

        # Base global similarity
        base_sim = (base_mean.unsqueeze(0) * text_dir).sum()  # scalar

        # Accumulators at patch-grid resolution
        sal_map = torch.zeros(gh, gw, dtype=torch.float32, device=device)
        hit_map = torch.zeros(gh, gw, dtype=torch.float32, device=device)
        ppatch_sal = torch.zeros(P, dtype=torch.float32, device=device)
        ppatch_hit = torch.zeros(P, dtype=torch.float32, device=device)

        with torch.no_grad():
            for start in range(0, N, B):
                m = masks_cpu[start:start+B].to(device=device, dtype=torch.float32)
                b_size = m.shape[0]
                # Embedding-space perturbation: skip conv1 entirely
                m_bin = (m >= 0.5).to(base_conv.dtype)
                masked_conv = base_conv * m_bin + zero_conv * (1.0 - m_bin)
                occ_patches, _, _ = _vit_forward_from_conv(model, masked_conv)
                occ_proj = projector(occ_patches.to(proj_dtype)).float()       # (b,P,D)

                # -- RISE: global mean similarity drop --
                occ_mean = F.normalize(occ_proj.mean(dim=1), dim=-1)           # (b,D)
                sims = (occ_mean * text_dir).sum(dim=-1)                       # (b,)
                drops = torch.clamp(base_sim - sims, min=0.0).view(-1, 1, 1)
                m_f = m[:, 0].float()                                          # (b,gh,gw)
                inv_m = 1.0 - m_f
                sal_map += (drops * inv_m).sum(dim=0)
                hit_map += inv_m.sum(dim=0)

                # -- Per-patch counterfactual: per-patch cosine sim drop --
                occ_patch_sims = (F.normalize(occ_proj, dim=-1)
                                  * text_dir.unsqueeze(1)).sum(dim=-1)         # (b,P)
                patch_drops = torch.clamp(
                    base_patch_sims - occ_patch_sims, min=0.0)                # (b,P)
                m_patch = m_f.reshape(b_size, -1)                              # (b,P)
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
        rise_map = sal_map / hit_map                                           # (gh,gw)

        ppatch_hit = torch.clamp(ppatch_hit, min=1.0)
        ppatch_map = (ppatch_sal / ppatch_hit).reshape(gh, gw)                # (gh,gw)

        # --- Blend two signals & resize to output ---
        rise_weight = 1.0 - BLEND_PPATCH
        heatmap = (BLEND_PPATCH * ppatch_map
                   + rise_weight * rise_map).detach().cpu().numpy()

        heatmap = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float()
        heatmap = F.interpolate(heatmap, size=(H_img, W_img),
                                mode="bilinear", align_corners=False)[0, 0].numpy()
        return heatmap

    except Exception as e:
        print(f"         [counterfactual] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ================================================================
# ViT Attention Rollout
# ================================================================
def compute_attention_rollout(model, pil_image: Image.Image,
                              H_img: int, W_img: int,
                              discard_ratio: float = ATTN_DISCARD_RATIO,
                              cf_cache: Optional['CFCache'] = None) -> Optional[np.ndarray]:
    """
    Attention rollout: multiply attention matrices across all ViT layers
    to get a single map of where the model looked.  Class-agnostic but
    excellent as a spatial sharpening mask.
    """
    try:
        vt = model.vision_tower
        device = model.device

        # Get conv1 output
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

        # Build pre-transformer state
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

        S = x.shape[0]  # sequence length (1 + P)

        # Forward through all blocks, collecting attention weights
        attn_weights_list = []
        with torch.no_grad():
            for block in vt.transformer.resblocks:
                res = x
                x_ln = block.ln_1(x)
                ao, aw = block.attn(
                    x_ln, x_ln, x_ln,
                    need_weights=True, average_attn_weights=True
                )  # aw: (1, S, S)
                x = res + ao
                x = x + block.mlp(block.ln_2(x))
                attn_weights_list.append(aw.detach().float())

        # Rollout: iteratively multiply attention matrices
        rollout = torch.eye(S, dtype=torch.float32, device=device).unsqueeze(0)  # (1, S, S)
        for aw in attn_weights_list:
            # Optionally discard lowest attention values
            if discard_ratio > 0:
                flat = aw.view(-1)
                k = max(1, int(flat.numel() * discard_ratio))
                threshold = flat.kthvalue(k).values.item()
                aw = aw.clone()
                aw[aw < threshold] = 0.0
            # Re-normalize rows
            aw = aw / (aw.sum(dim=-1, keepdim=True) + 1e-12)
            # Add identity (residual connection) and re-normalize
            aw = 0.5 * aw + 0.5 * torch.eye(S, device=device).unsqueeze(0)
            rollout = torch.bmm(aw, rollout)

        # Extract CLS→patch attention (row 0, columns 1..P)
        cls_attn = rollout[0, 0, 1:1 + P].cpu().numpy()  # (P,)

        # Normalize to [0, 1]
        cls_attn = cls_attn - cls_attn.min()
        if cls_attn.max() > 0:
            cls_attn = cls_attn / cls_attn.max()

        cam = cls_attn.reshape(gh, gw)
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_full = F.interpolate(cam_t, size=(H_img, W_img),
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
        return cam_full

    except Exception as e:
        print(f"         [attn_rollout] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ================================================================
# Batched Grad-CAM (vision tower)
# ================================================================
def compute_gradcam_batch(model, pil_image: Image.Image, projector: nn.Module,
                          labels: List[str], H_img: int, W_img: int,
                          K_blocks: int = GCAM_K_BLOCKS,
                          cf_cache: Optional['CFCache'] = None) -> Dict[str, Optional[np.ndarray]]:
    """
    Text-conditioned Grad-CAM for multiple findings in one forward pass.
    Uses channel-wise averaged gradient weighting (standard Grad-CAM).
    Reuses cached conv1 output from CFCache when available.
    Returns dict mapping label -> heatmap (or None).
    """
    results = {label: None for label in labels}
    if not labels:
        return results

    try:
        vt = model.vision_tower
        device, dtype = model.device, model.dtype

        # Reuse cached conv output if available, otherwise compute from scratch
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

        # Build pre-transformer state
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

        blocks = list(vt.transformer.resblocks)
        num = len(blocks)
        K = max(1, min(K_blocks, num))
        start = num - K

        # Earlier blocks without grad
        with torch.no_grad():
            for b in blocks[:start]:
                res = x
                x_ln = b.ln_1(x)
                ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
                x = res + ao
                x = x + b.mlp(b.ln_2(x))

        # Last K blocks with grad
        block_inputs = []
        for b in blocks[start:]:
            x = x.detach().requires_grad_(True)
            block_inputs.append(x)
            res = x
            x_ln = b.ln_1(x)
            ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + b.mlp(b.ln_2(x))

        x = x.permute(1, 0, 2)   # (1,S,D)
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)

        patches = x[:, 1:1 + P, :]   # (1,P,D_vit)

        # Project to LLM space (shared across all findings)
        proj_dtype = next(projector.parameters()).dtype
        projected = projector(patches.to(proj_dtype))              # (1,P,D_llm)
        mean_proj = F.normalize(projected.float().mean(dim=1), dim=-1)  # (1,D)

        # For each finding: compute score, backward, extract Grad-CAM
        for li, label in enumerate(labels):
            text_emb = _get_finding_embedding(model, label).to(device)
            text_dir = F.normalize(text_emb.unsqueeze(0), dim=-1)     # (1,D)
            score = (mean_proj * text_dir).sum()

            # Zero all gradients before backward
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
                g = x_in.grad.permute(1, 0, 2)        # (1,S,D)
                a = x_in.detach().permute(1, 0, 2)
                gp = g[:, 1:1 + P, :].float()
                ap = a[:, 1:1 + P, :].float()
                # Grad-CAM: channel-wise avg gradient as weights
                w = gp.mean(dim=1, keepdim=True)          # (1,1,D)
                c = F.relu((w * ap).sum(dim=-1))[0]       # (P,)
                cam_accum += c.detach().cpu()
                n_ok += 1

            if n_ok == 0:
                print(f"         [gradcam] no gradients for '{label}'")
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
        print(f"         [gradcam_batch] FAILED: {e}")
        import traceback; traceback.print_exc()

    return results


# ================================================================
# SmoothGrad wrapper for Grad-CAM
# ================================================================
def compute_smoothgrad_gradcam(model, pil_image: Image.Image, projector: nn.Module,
                               labels: List[str], H_img: int, W_img: int,
                               K_blocks: int = GCAM_K_BLOCKS,
                               n_samples: int = SMOOTHGRAD_N,
                               sigma: float = SMOOTHGRAD_SIGMA,
                               cf_cache: Optional['CFCache'] = None
                               ) -> Dict[str, Optional[np.ndarray]]:
    """
    SmoothGrad-averaged Grad-CAM: run Grad-CAM n_samples times with
    small Gaussian noise on the input, average the resulting CAMs.
    Dramatically reduces gradient noise for smoother, more stable maps.
    """
    from torchvision import transforms

    accum = {label: None for label in labels}
    counts = {label: 0 for label in labels}

    vt = model.vision_tower
    device = model.device

    for si in range(n_samples):
        # Add Gaussian noise to the raw grayscale image
        gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        if si > 0:  # first sample is clean (no noise)
            noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
            arr = np.clip(arr + noise, 0.0, 1.0)
        # Convert to tensor with same normalization as _preprocess_image
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,512,512)
        t = (t - 0.5) / 0.5  # Normalize to [-1, 1]
        t = t.to(device, dtype=model.dtype)

        # Build a temporary CFCache-like object with the noisy conv output
        expected = vt.conv1.weight.dtype
        t_cast = t.to(expected) if t.dtype != expected else t
        with torch.no_grad():
            noisy_conv = vt.conv1(t_cast)

        # Create a minimal cache substitute for compute_gradcam_batch
        noisy_cf = CFCache(
            model=model, projector=projector,
            pix=t.detach(),
            base_proj_patches=torch.empty(0),  # unused by gradcam_batch
            base_mean_norm=torch.empty(0),     # unused by gradcam_batch
            base_conv=noisy_conv.cpu(),
            zero_conv=torch.empty(0),          # unused by gradcam_batch
            grid_h=noisy_conv.shape[-2],
            grid_w=noisy_conv.shape[-1],
            H=512, W=512,
        )

        sample_maps = compute_gradcam_batch(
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


# ================================================================
# Fuse all signals: counterfactual + Grad-CAM + attention rollout
# ================================================================
def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def fuse_heatmaps(cf_map: np.ndarray,
                  gcam_map: Optional[np.ndarray],
                  attn_map: Optional[np.ndarray] = None,
                  alpha: float = FUSION_ALPHA) -> np.ndarray:
    """
    Fuse attribution signals using additive + multiplicative ensemble:
      fused = alpha * (std-weighted additive) + (1-alpha) * (element-wise product)

    The multiplicative term acts as an intersection — only regions agreed
    upon by multiple signals survive.  The additive term preserves recall.
    Attention rollout is used as a spatial sharpening mask on the product.
    """
    maps = []
    norms = []

    # Always include counterfactual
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

    # --- Additive component: std-weighted average ---
    weights = np.array([np.std(m) + 1e-8 for m in norms], dtype=np.float32)
    weights /= weights.sum()
    additive = np.zeros_like(maps[0])
    for w, m in zip(weights, maps):
        additive += w * m

    # --- Multiplicative component: element-wise product ---
    product = maps[0].copy()
    for m in maps[1:]:
        product *= m
    # Renormalize product to [0,1]
    product = _norm01(product)

    # --- Blend additive + multiplicative ---
    fused = alpha * additive + (1.0 - alpha) * product
    return _norm01(fused)


# ================================================================
# Localization & Structured Explanation Artifacts
# ================================================================

# CXR anatomical region grid (radiological convention)
ANATOMICAL_REGIONS = {
    # Lung zones (PA CXR: patient's right = image left)
    "right_upper_lobe":        ((0.05, 0.42), (0.05, 0.30)),
    "left_upper_lobe":         ((0.58, 0.95), (0.05, 0.30)),
    "right_mid_lung":          ((0.05, 0.42), (0.30, 0.55)),
    "left_mid_lung":           ((0.58, 0.95), (0.30, 0.55)),
    "right_lower_lobe":        ((0.05, 0.42), (0.55, 0.85)),
    "left_lower_lobe":         ((0.58, 0.95), (0.55, 0.85)),
    # Apices
    "right_apex":              ((0.12, 0.38), (0.02, 0.12)),
    "left_apex":               ((0.62, 0.88), (0.02, 0.12)),
    # Cardiac & mediastinal
    "cardiac_silhouette":      ((0.32, 0.70), (0.40, 0.80)),
    "left_cardiac_border":     ((0.55, 0.72), (0.42, 0.78)),
    "right_cardiac_border":    ((0.32, 0.48), (0.42, 0.78)),
    "mediastinum":             ((0.38, 0.62), (0.05, 0.40)),
    # Hilar regions (left & right)
    "right_hilum":             ((0.30, 0.48), (0.30, 0.52)),
    "left_hilum":              ((0.52, 0.70), (0.30, 0.52)),
    "hilar_region":            ((0.30, 0.70), (0.30, 0.52)),
    # Costophrenic angles
    "right_costophrenic":      ((0.05, 0.30), (0.78, 0.95)),
    "left_costophrenic":       ((0.70, 0.95), (0.78, 0.95)),
    # Retrocardiac
    "retrocardiac":            ((0.35, 0.65), (0.55, 0.82)),
}

FINDING_ANATOMICAL_PRIORS = {
    "cardiomegaly":               ["cardiac_silhouette", "left_cardiac_border",
                                   "right_cardiac_border"],
    "enlarged cardiomediastinum":  ["mediastinum", "cardiac_silhouette"],
    "edema":                      ["right_mid_lung", "left_mid_lung",
                                   "right_lower_lobe", "left_lower_lobe",
                                   "right_hilum", "left_hilum", "hilar_region",
                                   "cardiac_silhouette", "retrocardiac"],
    "consolidation":              ["right_upper_lobe", "left_upper_lobe",
                                   "right_mid_lung", "left_mid_lung",
                                   "right_lower_lobe", "left_lower_lobe",
                                   "retrocardiac"],
    "pneumonia":                  ["right_upper_lobe", "left_upper_lobe",
                                   "right_mid_lung", "left_mid_lung",
                                   "right_lower_lobe", "left_lower_lobe",
                                   "retrocardiac"],
    "atelectasis":                ["right_lower_lobe", "left_lower_lobe",
                                   "right_mid_lung", "left_mid_lung",
                                   "retrocardiac"],
    "pneumothorax":               ["right_apex", "left_apex",
                                   "right_upper_lobe", "left_upper_lobe"],
    "pleural effusion":           ["right_costophrenic", "left_costophrenic",
                                   "right_lower_lobe", "left_lower_lobe"],
    "pleural other":              ["right_costophrenic", "left_costophrenic",
                                   "right_lower_lobe", "left_lower_lobe"],
    "lung opacity":               ["right_upper_lobe", "left_upper_lobe",
                                   "right_mid_lung", "left_mid_lung",
                                   "right_lower_lobe", "left_lower_lobe",
                                   "retrocardiac"],
    "lung lesion":                ["right_upper_lobe", "left_upper_lobe",
                                   "right_mid_lung", "left_mid_lung",
                                   "right_lower_lobe", "left_lower_lobe"],
    "fracture":                   ["right_upper_lobe", "left_upper_lobe",
                                   "right_mid_lung", "left_mid_lung",
                                   "right_lower_lobe", "left_lower_lobe"],
    "support devices":            ["mediastinum", "cardiac_silhouette",
                                   "right_upper_lobe", "left_upper_lobe"],
    "no finding":                 [],
}

# Empirical reliability weights per XAI method
METHOD_WEIGHTS = {
    "counterfactual":     0.35,
    "smoothgrad_gradcam": 0.35,
    "attention_rollout":  0.15,
}


def extract_bbox_from_heatmap(heatmap: np.ndarray,
                               threshold_percentile: float = 90.0
                               ) -> Tuple[List[int], Tuple[float, float], int]:
    """
    Threshold heatmap → connected components → largest cluster bbox.
    Returns (bbox [x1,y1,x2,y2], centroid_frac (cx,cy), area_pixels).
    """
    h, w = heatmap.shape
    thresh_val = np.percentile(heatmap, threshold_percentile)
    binary = (heatmap > thresh_val).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)

    if num_labels <= 1:
        # Fallback: region around peak activation
        peak_y, peak_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        size = max(h, w) // 6
        x1, y1 = max(0, peak_x - size), max(0, peak_y - size)
        x2, y2 = min(w, peak_x + size), min(h, peak_y + size)
        area = int((x2 - x1) * (y2 - y1))
        return [int(x1), int(y1), int(x2), int(y2)], (peak_x / w, peak_y / h), area

    largest_idx = max(range(1, num_labels),
                      key=lambda i: stats[i, cv2.CC_STAT_AREA])
    x  = stats[largest_idx, cv2.CC_STAT_LEFT]
    y  = stats[largest_idx, cv2.CC_STAT_TOP]
    bw = stats[largest_idx, cv2.CC_STAT_WIDTH]
    bh = stats[largest_idx, cv2.CC_STAT_HEIGHT]
    area = int(stats[largest_idx, cv2.CC_STAT_AREA])
    cx, cy = centroids[largest_idx]
    return [int(x), int(y), int(x + bw), int(y + bh)], (cx / w, cy / h), area


def map_centroid_to_region(cx_frac: float, cy_frac: float) -> str:
    """Map normalised centroid (0–1, 0–1) to the best-matching anatomical region."""
    best, best_d = "unspecified", float("inf")
    # First pass: centroid inside a region
    for region, ((x1, x2), (y1, y2)) in ANATOMICAL_REGIONS.items():
        if x1 <= cx_frac <= x2 and y1 <= cy_frac <= y2:
            rcx, rcy = (x1 + x2) / 2, (y1 + y2) / 2
            d = (cx_frac - rcx) ** 2 + (cy_frac - rcy) ** 2
            if d < best_d:
                best_d, best = d, region
    if best != "unspecified":
        return best
    # Second pass: nearest region centre
    for region, ((x1, x2), (y1, y2)) in ANATOMICAL_REGIONS.items():
        rcx, rcy = (x1 + x2) / 2, (y1 + y2) / 2
        d = (cx_frac - rcx) ** 2 + (cy_frac - rcy) ** 2
        if d < best_d:
            best_d, best = d, region
    return best


def validate_anatomical_consistency(region: str, finding: str) -> str:
    """Check if detected region matches anatomical priors for the finding."""
    priors = FINDING_ANATOMICAL_PRIORS.get(finding.lower(), [])
    if not priors:
        return "UNKNOWN"
    if region in priors:
        return "CONSISTENT"
    for p in priors:
        if p in region or region in p:
            return "PARTIALLY_CONSISTENT"
    return "INCONSISTENT"


def classify_spatial_distribution(heatmap: np.ndarray) -> str:
    """Classify activation spread as focal / moderate / diffuse."""
    peak = heatmap.max()
    if peak <= 0:
        return "none"
    active_pct = (heatmap > 0.5 * peak).sum() / max(heatmap.size, 1) * 100
    if active_pct < 5:
        return "focal"
    elif active_pct < 20:
        return "moderate"
    return "diffuse"


def _score_in_bbox(heatmap: Optional[np.ndarray], bbox: List[int],
                   agg: str = "mean") -> Optional[float]:
    """Compute mean or max of a heatmap inside a bbox."""
    if heatmap is None:
        return None
    x1, y1, x2, y2 = bbox
    roi = heatmap[max(0, y1):y2, max(0, x1):x2]
    if roi.size == 0:
        return None
    val = float(roi.mean()) if agg == "mean" else float(roi.max())
    return round(val, 2)


def count_methods_agreeing(method_heatmaps: Dict[str, Optional[np.ndarray]],
                           bbox: List[int],
                           threshold: float = 0.3) -> int:
    """Count methods with significant mean activation inside bbox."""
    n = 0
    x1, y1, x2, y2 = bbox
    for hm in method_heatmaps.values():
        if hm is None:
            continue
        roi = hm[max(0, y1):y2, max(0, x1):x2]
        if roi.size > 0 and float(roi.mean()) > threshold:
            n += 1
    return n


def compute_finding_confidence(method_scores: Dict[str, Optional[float]],
                               methods_agreeing: int,
                               total_methods: int) -> float:
    """Weighted-mean confidence with agreement bonus."""
    valid = [(METHOD_WEIGHTS.get(m, 0.15), s)
             for m, s in method_scores.items() if s is not None]
    if not valid:
        return 0.0
    w_sum = sum(w for w, _ in valid)
    if w_sum < 1e-8:
        return 0.0
    weighted_mean = sum(w * s for w, s in valid) / w_sum
    agreement_ratio = methods_agreeing / max(total_methods, 1)
    return round(float(np.clip(0.55 * weighted_mean + 0.45 * agreement_ratio,
                               0.0, 1.0)), 2)


def build_finding_artifact(finding: str,
                           fused_hm: np.ndarray,
                           method_hms: Dict[str, Optional[np.ndarray]],
                           H_img: int, W_img: int) -> Dict[str, Any]:
    """Build a regulatory-friendly structured explanation artifact."""
    # Bounding box from fused heatmap (uses default 90th percentile threshold)
    bbox, (cx, cy), area_px = extract_bbox_from_heatmap(fused_hm)

    # Anatomical region
    region = map_centroid_to_region(cx, cy)

    # Normalise individual method heatmaps to [0,1] for scoring
    norm_hms = {m: _norm01(h) if h is not None else None
                for m, h in method_hms.items()}

    # Per-method attention scores (mean activation inside bbox)
    attention_scores: Dict[str, float] = {}
    for m, hm in norm_hms.items():
        s = _score_in_bbox(hm, bbox, "mean")
        if s is not None:
            attention_scores[m] = s

    # Peak attention across all methods
    peaks = [_score_in_bbox(hm, bbox, "max")
             for hm in norm_hms.values() if hm is not None]
    peaks = [p for p in peaks if p is not None]
    peak_attention = round(max(peaks), 2) if peaks else 0.0

    # Agreement & confidence
    n_agree = count_methods_agreeing(norm_hms, bbox, threshold=0.3)
    total_m = sum(1 for v in method_hms.values() if v is not None)
    confidence = compute_finding_confidence(attention_scores, n_agree, total_m)

    # Spatial distribution
    spatial = classify_spatial_distribution(fused_hm)

    # Measurements
    x1, y1, x2, y2 = bbox
    bbox_w, bbox_h = x2 - x1, y2 - y1
    act_area_pct = round(area_px / max(H_img * W_img, 1) * 100, 1)

    # Anatomical validation
    validation = validate_anatomical_consistency(region, finding)

    # Human-readable explanation
    method_list = ", ".join(sorted(attention_scores.keys()))
    explanation = (
        f"{spatial.capitalize()} activation over {region.replace('_', ' ')}; "
        f"{n_agree}/{total_m} XAI methods agree on localization. "
        f"Peak attention {peak_attention:.2f} in bbox "
        f"[{x1},{y1},{x2},{y2}] covering {act_area_pct}% of image."
    )
    if validation == "CONSISTENT":
        explanation += (f" Activation region consistent with "
                        f"{finding} anatomical prior.")
    elif validation == "INCONSISTENT":
        explanation += (f" NOTE: activation region may be inconsistent "
                        f"with typical {finding} location.")

    return {
        "finding": finding,
        "evidence": [{
            "region": region,
            "bbox": bbox,
            "methods_agreeing": n_agree,
            "attention_scores": attention_scores,
            "peak_attention_score": peak_attention,
        }],
        "measurements": {
            "activation_area_percent": act_area_pct,
            "activation_area_pixels": area_px,
            "bbox_width_px": bbox_w,
            "bbox_height_px": bbox_h,
            "bbox_width_mm": None,    # requires DICOM PixelSpacing
            "bbox_height_mm": None,   # requires DICOM PixelSpacing
        },
        "confidence": confidence,
        "confidence_method": f"calibrated_{total_m}method_weighted_mean",
        "spatial_distribution": spatial,
        "explanation": explanation,
        "anatomical_validation": validation,
    }


# ================================================================
# Process one image
# ================================================================
def process_image(model, pil_image: Image.Image, img_path: Path,
                  out_dir: Path, gt_report: str = "",
                  projector: Optional[nn.Module] = None) -> int:

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W_img, H_img = pil_image.size

    # 1) Generate report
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
    print(f"    Report: {report[:120]}...")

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
        print(f"    GT Findings ({len(gt_list)}): {gt_list}")

    if not findings:
        finding_labels = ["no finding"]
    print(f"    Model Findings ({len(finding_labels)}): {finding_labels}")

    if gt_report:
        matched  = set(finding_labels) & set(gt_list)
        m_only   = set(finding_labels) - set(gt_list)
        gt_only  = set(gt_list) - set(finding_labels)
        print(f"    Matched: {sorted(matched) if matched else '(none)'}")
        if m_only: print(f"    Model-only: {sorted(m_only)}")
        if gt_only: print(f"    GT-only (missed): {sorted(gt_only)}")

    if not findings:
        print("    No actionable findings -> skip heatmaps")
        return 0

    # Filter findings to only those that match GT labels
    if gt_list:
        gt_set_lower = {g.lower() for g in gt_list}
        findings = [(l, s, e) for l, s, e in findings if l.lower() in gt_set_lower]
        print(f"    Findings after GT filter ({len(findings)}): {[f[0] for f in findings]}")
        if not findings:
            print("    No predicted findings match GT -> skip heatmaps")
            return 0
    else:
        print("    WARNING: no GT labels available, skipping heatmaps")
        return 0

    # 3) Pre-compute CF cache (once per image)
    if projector is None:
        print("    SKIP counterfactual (no projector)")
        return 0

    print("    [counterfactual] Precomputing ...")
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    cf_cache = precompute_counterfactual(model, pil_image, projector)

    # 4) SmoothGrad Grad-CAM: noise-averaged gradient maps
    all_labels = [label for label, _, _ in findings]
    print(f"    [smoothgrad] Computing SmoothGrad Grad-CAM (N={SMOOTHGRAD_N}) ...")
    gcam_maps = compute_smoothgrad_gradcam(
        model, pil_image, projector,
        all_labels, H_img, W_img,
        cf_cache=cf_cache
    )

    # 5) Attention rollout: once per image (class-agnostic)
    print("    [attn_rollout] Computing ViT attention rollout ...")
    attn_map = compute_attention_rollout(
        model, pil_image, H_img, W_img,
        cf_cache=cf_cache
    )
    if attn_map is not None:
        print("    [attn_rollout] OK")
    else:
        print("    [attn_rollout] FAILED — will fuse without it")

    count = 0
    finding_artifacts = []

    for fi, (label, _, _) in enumerate(findings, start=1):
        safe = label.lower().replace(" ", "_").replace("/", "_")[:25]
        print(f"      {fi}. {label}")

        f_emb = _get_finding_embedding(model, label)

        # Counterfactual heatmap (RISE++ / per-patch blend, embedding-space)
        cf_hm = compute_counterfactual(cf_cache, f_emb, label, H_img, W_img)

        # SmoothGrad Grad-CAM heatmap
        gcam_hm = gcam_maps.get(label)

        # Keep individual method heatmaps for structured analysis
        method_heatmaps = {
            "counterfactual":     cf_hm,
            "smoothgrad_gradcam": gcam_hm,
            "attention_rollout":  attn_map,
        }

        # Fuse all available signals
        hm = None
        if cf_hm is not None:
            hm = fuse_heatmaps(cf_hm, gcam_hm, attn_map)
            count += 1
            tags = []
            if gcam_hm is not None: tags.append("smoothgrad")
            if attn_map is not None: tags.append("attn_rollout")
            fused_tag = "+" + "+".join(tags) if tags else ""
            print(f"         -> fused counterfactual{fused_tag}")
        elif gcam_hm is not None:
            hm = gcam_hm
            if attn_map is not None:
                hm = fuse_heatmaps(gcam_hm, None, attn_map)
            count += 1
            print(f"         -> gradcam-only (counterfactual failed)")
        else:
            print(f"         FAIL: no heatmap signals available")

        # Build structured explanation artifact & save localized heatmap
        if hm is not None:
            artifact = build_finding_artifact(label, hm, method_heatmaps,
                                              H_img, W_img)
            finding_artifacts.append(artifact)

            # Save single heatmap with bbox overlay (only visual output)
            bbox = artifact["evidence"][0]["bbox"]
            region = artifact["evidence"][0]["region"]
            conf = artifact["confidence"]
            _save_heatmap_with_bbox(
                pil_image, hm, bbox, label, region, conf,
                out_dir / f"f{fi:02d}_{safe}.png")

            print(f"         -> confidence={conf}, "
                  f"region={region}, "
                  f"validation={artifact['anatomical_validation']}")

        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Write single clean JSON with all findings
    if finding_artifacts:
        detail = _build_clean_json(img_path, report, gt_report, gt_list,
                                   finding_labels, finding_artifacts)
        (out_dir / "findings_detail.json").write_text(
            json.dumps(detail, indent=2), encoding="utf-8")
        print(f"    -> findings_detail.json ({len(finding_artifacts)} findings)")

    return count


# ================================================================
# Clean JSON builder
# ================================================================
def _build_clean_json(img_path, report, gt_report, gt_list,
                      finding_labels, artifacts):
    """Build a simplified, easy-to-read JSON output."""
    m_set, gt_set = set(finding_labels), set(gt_list)
    findings_out = []
    for a in artifacts:
        ev = a["evidence"][0]
        findings_out.append({
            "finding": a["finding"],
            "region": ev["region"].replace("_", " "),
            "bbox": ev["bbox"],
            "confidence": a["confidence"],
            "methods_agreeing": f"{ev['methods_agreeing']}/{len(ev['attention_scores'])}",
            "spatial_distribution": a["spatial_distribution"],
            "anatomical_validation": a["anatomical_validation"],
        })
    return {
        "image_id": img_path.stem,
        "model_report": report,
        "gt_report": gt_report or None,
        "model_findings": sorted(finding_labels),
        "gt_findings": sorted(gt_list) if gt_list else None,
        "matched_findings": sorted(m_set & gt_set) if gt_list else None,
        "findings": findings_out,
    }


# ================================================================
# main
# ================================================================
def main():
    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device : {DEVICE}")
    print(f"Output : {OUT_ROOT}")
    print(f"Methods: {XAI_METHODS}\n")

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

    projector = _get_projector(model)
    if projector is not None:
        try:
            for layer in (projector.modules() if hasattr(projector, 'modules') else [projector]):
                if isinstance(layer, nn.Linear):
                    print(f"Projector: {layer.in_features} -> {layer.out_features}")
                    break
        except Exception:
            print(f"Projector found: {type(projector).__name__}")
        print()
    else:
        print("WARNING: no vision projector found — counterfactual will be skipped\n")

    all_data = read_jsonl(JSONL)
    data = [(i, all_data[i - 1]) for i in TARGET_INDICES if i <= len(all_data)]
    total = 0

    for idx, row in data:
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

        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"Done -- {total} heatmaps in {OUT_ROOT}")


if __name__ == "__main__":
    main()