#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA 5-Method Explainability Pipeline

Combines all five XAI methods from attroll.py, crosscount.py, and gradtoken.py
into a single script.  Each method is run independently for every finding.

Methods:
  1. attroll           – Vision-encoder attention rollout + anatomical mask
  2. crossmodal_attr   – Cross-modal attribution (patch–text cosine similarity)
  3. counterfactual    – Counterfactual (spatial occlusion importance)
  4. token_region_attn – Token-to-region cross-attention (LLM decoder attention)
  5. vit_gradcam       – ViT-Grad-CAM (gradient saliency)

Output:
  5xaiop/<image_id>/
        report.txt
        summary.json
        attroll/
            finding_01_<finding>.png  ...
        crossmodal_attr/
            f01_<finding>_crossmodal_attr.png  ...
        counterfactual/
            f01_<finding>_counterfactual.png  ...
        token_region_attn/
            f01_<finding>_token_region_attn.png  ...
        vit_gradcam/
            f01_<finding>_vit_gradcam.png  ...
"""

import os, re, json, shutil
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path("local/DATASET_NEED_TO_BE_INFERENCE/MIMIC_TEST")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_ROOT  = Path("local/CXRLLaVAtest/5xaiop")

MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
LIMIT       = 3

XAI_METHODS = [
    "attroll",
    "crossmodal_attr",
    "counterfactual",
    "token_region_attn",
    "vit_gradcam",
]

# Image tokens: ViT with 512px / 16px patch = 32x32 = 1024 patches
NUM_IMAGE_TOKENS = 1024
GRID_SIZE = 32
IMAGE_TOKEN_INDEX = -200

# --- Attroll constants ---
# (none beyond grid/image token sizes)

# --- Cross-Modal / Counterfactual constants ---
OCCLUSION_GRID  = 8   # 8x8 = 64 occlusion cells
OCCLUSION_BATCH = 4   # encode this many occluded images at once

# --- Token-to-Region attention constants ---
ATTN_GAMMA    = 1.8       # power-law sharpening
ATTN_CONTRAST = True      # subtract non-image mean to remove global bias

# --- ViT-Grad-CAM constants ---
VIT_K_BLOCKS = 4          # accumulate last K ViT blocks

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


def _to_heatmap(arr: np.ndarray, gh: int, gw: int,
                oh: int, ow: int) -> np.ndarray:
    m = arr.reshape(gh, gw)
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).float()
    return F.interpolate(t, size=(oh, ow), mode="bilinear",
                         align_corners=False)[0, 0].numpy()


# ---------- attroll save_heatmap ----------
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


# ---------- crosscount save_heatmap ----------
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


# ---------- gradtoken save_heatmap ----------
def _apply_cxr_mask(hm: np.ndarray) -> np.ndarray:
    """Zero out top/bottom margins and side labels so text/markers
    don't steal attribution in CXR images."""
    H, W = hm.shape
    mask = np.ones((H, W), dtype=np.float32)
    pad_y = int(0.06 * H)
    pad_x = int(0.06 * W)
    mask[:pad_y, :] = 0.0
    mask[-pad_y:, :] = 0.0
    mask[:, :pad_x] = 0.0
    mask[:, -pad_x:] = 0.0
    return hm * mask


def save_heatmap_gradtoken(img: Image.Image, heatmap: np.ndarray,
                           path: Path, alpha: float = 0.5) -> None:
    # Apply CXR mask to suppress corner/label artifacts
    heatmap = _apply_cxr_mask(heatmap)
    # Percentile normalization (much cleaner than min-max)
    lo, hi = np.percentile(heatmap, [60, 99.5])
    if hi <= lo:
        hi = lo + 1e-6
    heatmap = np.clip((heatmap - lo) / (hi - lo), 0, 1).astype(np.float32)
    # Mild Gaussian blur to reduce speckle / checkerboard
    try:
        import cv2
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=0.8, sigmaY=0.8,
                                   borderType=cv2.BORDER_REPLICATE)
    except Exception:
        pass
    # Colorize and blend (magma is radiology-friendly)
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("magma")
    colour = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    blend = alpha * np.asarray(colour, np.float32) \
        + (1 - alpha) * np.asarray(img, np.float32)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(path)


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
# Vision encoding helpers  (shared by crosscount & gradtoken)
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
# Projector & embedding helpers  (shared by crosscount & gradtoken)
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


# ################################################################
#                                                                 #
#  METHOD 1 :  ATTROLL  (Attention Rollout + Anatomical Mask)     #
#                          from attroll.py                        #
#                                                                 #
# ################################################################

# -------- Vision-encoder attention rollout --------
def compute_vision_attention_heatmap(model, pil_image: Image.Image,
                                     img_size: Tuple[int, int]) -> Optional[np.ndarray]:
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
            return None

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
    """Create a Gaussian mask centered on the anatomical region for a CheXpert label."""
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


# ################################################################
#                                                                 #
#  METHOD 2 :  CROSS-MODAL ATTRIBUTION  (Image–Text Grounding)   #
#                          from crosscount.py                     #
#                                                                 #
# ################################################################

def compute_crossmodal_attribution(
        feat: VisionFeatures,
        projector: nn.Module,
        text_emb_llm: torch.Tensor,
        label: str,
        H: int, W: int) -> Optional[np.ndarray]:
    """
    Cross-modal attribution via direct embedding similarity.

    Each ViT patch is projected through the vision-language projector
    into the shared LLM embedding space.  The per-patch cosine similarity
    with the finding text embedding yields a spatial attribution map.
    """
    try:
        device = feat.activations.device

        proj_dtype = next(projector.parameters()).dtype
        with torch.no_grad():
            proj_patches = projector(feat.activations.to(proj_dtype))

            proj_norm = F.normalize(proj_patches[0].float(), dim=-1)
            text_norm = F.normalize(
                text_emb_llm.unsqueeze(0).to(device), dim=-1
            )

            sim = (proj_norm * text_norm).sum(dim=-1)
            cam = F.relu(sim).cpu().numpy()

        n_active = (cam > 0).sum()
        print(f"         [crossmodal_attr] "
              f"sim=[{sim.min().item():.4f}, {sim.max().item():.4f}], "
              f"active={n_active}/{len(cam)}, "
              f"cam=[{cam.min():.6f}, {cam.max():.6f}]")

        return _to_heatmap(cam, feat.grid_h, feat.grid_w, H, W)

    except Exception as e:
        print(f"         [crossmodal_attr] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ################################################################
#                                                                 #
#  METHOD 3 :  COUNTERFACTUAL MULTIMODAL EXPLANATION              #
#                          from crosscount.py                     #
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
#  METHOD 4 :  TOKEN-TO-REGION CROSS-ATTENTION                    #
#                          from gradtoken.py                      #
#                                                                 #
# ################################################################

@dataclass
class TokenRegionCache:
    """
    Cached results from a teacher-forcing forward pass.
    """
    report: str
    per_layer_img_attn: List[torch.Tensor]
    num_image_tokens: int
    grid_h: int
    grid_w: int
    report_start: int
    report_token_ids: List[int]


def capture_attention_forward(model, pil_image: Image.Image,
                              report_text: str) -> Optional[TokenRegionCache]:
    """
    Run a teacher-forcing forward pass over (prompt + image + report)
    and capture the LLM decoder's self-attention weights from every layer,
    specifically the columns corresponding to image-patch positions.
    """
    try:
        device = model.device
        dtype  = model.dtype

        # ---- Prepare image ----
        gray = pil_image.convert("L")
        img_array = np.array(gray)
        if img_array.ndim == 2:
            img_array = np.expand_dims(img_array, axis=-1)
        images = model.vision_tower.image_processor(
            img_array, return_tensors="pt"
        )["pixel_values"].to(device, dtype=dtype)

        # ---- Build full sequence: prompt + report ----
        prompt = _build_prompt(model.tokenizer)
        full_text = (prompt + " " + report_text.strip() + " "
                     + model.tokenizer.eos_token)

        input_ids = tokenizer_image_token(
            full_text, model.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(device)

        # ---- Locate image placeholder and compute expanded positions ----
        ids_list = input_ids[0].tolist()
        img_placeholder_pos = ids_list.index(IMAGE_TOKEN_INDEX)

        img_start = img_placeholder_pos
        num_img = NUM_IMAGE_TOKENS
        img_end  = img_start + num_img

        prompt_ids = tokenizer_image_token(
            prompt, model.tokenizer, IMAGE_TOKEN_INDEX
        )
        prompt_expanded_len = len(prompt_ids) - 1 + num_img
        report_start = prompt_expanded_len

        report_token_ids = ids_list[len(prompt_ids):]

        print(f"    Attention capture: {len(ids_list)} orig tokens, "
              f"img@{img_start}, report@{report_start} "
              f"({len(report_token_ids)} report tokens)")

        # ---- Register hooks to capture image-column attention ----
        N_ATTN_CAPTURE = 4
        n_layers = len(model.llama.layers)
        capture_start = max(0, n_layers - N_ATTN_CAPTURE)

        captured = {}
        hooks = []
        original_layer_forwards = {}

        def make_hook(layer_idx):
            def hook_fn(module, inp, output):
                if isinstance(output, tuple) and len(output) >= 2:
                    attn_w = output[1]
                    if attn_w is not None and attn_w.shape[-1] >= img_end:
                        img_slice = attn_w[0, :, :, img_start:img_end]
                        captured[layer_idx] = (
                            img_slice.mean(dim=0).detach().cpu().float()
                        )
            return hook_fn

        for i in range(capture_start):
            layer = model.llama.layers[i]
            original_layer_forwards[i] = layer.forward
            orig_fwd = layer.forward
            def _make_wrapper(fwd):
                def wrapper(*args, **kwargs):
                    kwargs['output_attentions'] = False
                    result = fwd(*args, **kwargs)
                    if isinstance(result, tuple) and len(result) < 2:
                        result = result + (None,)
                    return result
                return wrapper
            layer.forward = _make_wrapper(orig_fwd)

        for i in range(capture_start, n_layers):
            h = model.llama.layers[i].self_attn.register_forward_hook(make_hook(i))
            hooks.append(h)

        # ---- Forward pass ----
        try:
            with torch.no_grad():
                _ = model.forward(
                    input_ids=input_ids,
                    images=images,
                    output_attentions=True,
                    return_dict=True,
                    use_cache=False,
                )
        finally:
            for h in hooks:
                h.remove()
            for i, orig in original_layer_forwards.items():
                model.llama.layers[i].forward = orig

        # ---- Build cache ----
        n_layers = len(model.llama.layers)
        per_layer_attn = []
        for i in range(n_layers):
            if i in captured:
                per_layer_attn.append(captured[i])

        if not per_layer_attn:
            print("    WARNING: no attention weights captured "
                  "(output_attentions may not be supported)")
            return None

        print(f"    Attention captured: {len(per_layer_attn)}/{n_layers} layers, "
              f"shape={per_layer_attn[0].shape}")

        return TokenRegionCache(
            report=report_text,
            per_layer_img_attn=per_layer_attn,
            num_image_tokens=num_img,
            grid_h=GRID_SIZE,
            grid_w=GRID_SIZE,
            report_start=report_start,
            report_token_ids=report_token_ids,
        )

    except Exception as e:
        print(f"    Attention capture FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


def _find_finding_token_positions(model, cache: TokenRegionCache,
                                  label: str) -> List[int]:
    """
    Find which positions in the *expanded* sequence correspond to the
    finding label.
    """
    report_ids = cache.report_token_ids
    report_start = cache.report_start

    def _subseq_search(needle_ids):
        positions = []
        n = len(needle_ids)
        for i in range(len(report_ids) - n + 1):
            if report_ids[i:i + n] == needle_ids:
                positions.extend(range(i, i + n))
        return positions

    label_ids = model.tokenizer.encode(label, add_special_tokens=False)
    matched = _subseq_search(label_ids)

    if not matched:
        for var in LABEL_VARIATIONS.get(label, []):
            if var.lower() in cache.report.lower():
                var_ids = model.tokenizer.encode(var, add_special_tokens=False)
                matched = _subseq_search(var_ids)
                if matched:
                    break

    if not matched:
        label_words = set(label.lower().split())
        for i, tid in enumerate(report_ids):
            tok_text = model.tokenizer.decode([tid]).strip().lower()
            tok_clean = re.sub(r"[^a-z]", "", tok_text)
            for w in label_words:
                if len(w) >= 3 and w in tok_clean:
                    matched.append(i)
                    break

    if not matched:
        return []

    expanded_positions = sorted(set(report_start + i for i in matched))
    return expanded_positions


def compute_token_region_attention(
        model,
        cache: TokenRegionCache,
        label: str,
        H: int, W: int) -> Optional[np.ndarray]:
    """
    Token-to-Region Cross-Attention heatmap.
    """
    try:
        positions = _find_finding_token_positions(model, cache, label)
        if not positions:
            print(f"         [token_region_attn] skip – no matched "
                  f"tokens for '{label}'")
            return None
        n_tok = len(positions)

        n_layers = len(cache.per_layer_img_attn)
        use_layers = cache.per_layer_img_attn[n_layers // 2:]
        if not use_layers:
            use_layers = cache.per_layer_img_attn

        aggregated = torch.zeros(cache.num_image_tokens, dtype=torch.float32)
        count = 0

        for layer_attn in use_layers:
            if ATTN_CONTRAST:
                non_img_mean = layer_attn.mean(dim=1, keepdim=True)
                layer_attn = (layer_attn - non_img_mean).clamp_min_(0)
            layer_attn = (layer_attn.clamp_min(0) ** ATTN_GAMMA)

            S = layer_attn.shape[0]
            for pos in positions:
                if pos < S:
                    aggregated += layer_attn[pos]
                    count += 1

        if count == 0:
            print(f"         [token_region_attn] no valid positions "
                  f"for '{label}'")
            return None

        aggregated /= count
        cam = aggregated.numpy()
        cam[cam < 0] = 0.0

        n_active = (cam > 0).sum()
        print(f"         [token_region_attn] matched_tokens={n_tok}, "
              f"layers_used={len(use_layers)}, "
              f"active={n_active}/{len(cam)}, "
              f"cam=[{cam.min():.6f}, {cam.max():.6f}]")

        return _to_heatmap(cam, cache.grid_h, cache.grid_w, H, W)

    except Exception as e:
        print(f"         [token_region_attn] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ################################################################
#                                                                 #
#  METHOD 5 :  VIT-GRAD-CAM  (Gradient-based Saliency)           #
#                          from gradtoken.py                      #
#                                                                 #
# ################################################################

def compute_vit_gradcam(
        model,
        pil_image: Image.Image,
        projector: nn.Module,
        text_emb_llm: torch.Tensor,
        label: str,
        H: int, W: int) -> Optional[np.ndarray]:
    """
    ViT-Grad-CAM (Transformer-CAM variant).
    """
    try:
        device = model.device
        dtype  = model.dtype
        vt = model.vision_tower

        pix = _preprocess_image(pil_image, device, dtype)

        x = vt.conv1(pix)
        grid_h, grid_w = x.shape[-2], x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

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
        x = x.permute(1, 0, 2)  # (S, 1, D)

        blocks = list(vt.transformer.resblocks)
        num_blocks = len(blocks)
        K = min(VIT_K_BLOCKS, num_blocks)
        k_start = max(0, num_blocks - K)

        with torch.no_grad():
            for b in blocks[:k_start]:
                res = x
                x_ln = b.ln_1(x)
                ao, _ = b.attn(x_ln, x_ln, x_ln,
                               need_weights=False,
                               average_attn_weights=True)
                x = res + ao
                x = x + b.mlp(b.ln_2(x))

        P = grid_h * grid_w
        block_inputs = []

        for bi, b in enumerate(blocks[k_start:]):
            x = x.detach().requires_grad_(True)
            block_inputs.append(x)
            res = x
            x_ln = b.ln_1(x)
            ao, _ = b.attn(x_ln, x_ln, x_ln,
                           need_weights=False,
                           average_attn_weights=True)
            x = res + ao
            x = x + b.mlp(b.ln_2(x))

        x = x.permute(1, 0, 2)  # (1, S, D)
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)

        patches = x[:, 1:1 + P, :]

        proj_dtype = next(projector.parameters()).dtype
        projected = projector(patches.to(proj_dtype))

        mean_proj = F.normalize(projected.float().mean(dim=1), dim=-1)
        text_norm = F.normalize(
            text_emb_llm.unsqueeze(0).to(device).float(), dim=-1
        )
        similarity = (mean_proj * text_norm).sum()

        model.zero_grad(set_to_none=True)
        projector.zero_grad(set_to_none=True)
        similarity.backward()

        cam_accum = torch.zeros(P, dtype=torch.float32)
        n_blocks_with_grad = 0
        for x_in in block_inputs:
            if x_in.grad is not None:
                g = x_in.grad.permute(1, 0, 2)
                a = x_in.detach().permute(1, 0, 2)
                gp = g[:, 1:1 + P, :].float()
                ap = a[:, 1:1 + P, :].float()
                w = gp.mean(dim=1, keepdim=True)
                c = F.relu((w * ap).sum(dim=-1))[0]
                cam_accum += c.detach().cpu()
                n_blocks_with_grad += 1
                x_in.grad = None

        if n_blocks_with_grad == 0:
            print(f"         [vit_gradcam] No gradients captured")
            return None

        cam = (cam_accum / n_blocks_with_grad).numpy()

        n_active = (cam > 0).sum()
        print(f"         [vit_gradcam] sim={similarity.item():.4f}, "
              f"K_blocks={n_blocks_with_grad}/{K}, "
              f"active={n_active}/{len(cam)}, "
              f"cam=[{cam.min():.6f}, {cam.max():.6f}]")

        return _to_heatmap(cam, grid_h, grid_w, H, W)

    except Exception as e:
        print(f"         [vit_gradcam] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ================================================================
# Process one image  (all 5 methods)
# ================================================================
def process_image(model, pil_image: Image.Image, img_path: Path,
                  out_dir: Path, gt_report: str = "",
                  projector: Optional[nn.Module] = None) -> int:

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

    if not findings:
        print("    No actionable findings -> skip heatmaps")
        _write_summary(out_dir, img_path, report, finding_labels,
                       gt_report, gt_list, 0)
        return 0

    # ==================================================================
    # Pre-compute shared caches / features  (once per image)
    # ==================================================================

    # ---- [attroll] Vision encoder attention rollout (base heatmap) ----
    print("    [attroll] Computing vision attention rollout ...")
    base_heatmap_attroll = compute_vision_attention_heatmap(
        model, pil_image, (H_img, W_img))
    if base_heatmap_attroll is None:
        print("    [attroll] Failed, using uniform fallback")
        base_heatmap_attroll = np.ones((H_img, W_img), dtype=np.float32)

    # ---- [crossmodal_attr / counterfactual / vit_gradcam] Vision features ----
    print("    Computing vision features (shared) ...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    feat = None
    try:
        feat = compute_vision_features(model, pil_image)
    except Exception as e:
        print(f"    Vision forward FAILED: {e}")
        import traceback; traceback.print_exc()

    # ---- [counterfactual] Pre-compute occlusion cache ----
    cf_cache = None
    if projector is not None:
        print("    [counterfactual] Pre-computing occlusion cache ...")
        try:
            cf_cache = precompute_counterfactual(model, pil_image, projector)
        except Exception as e:
            print(f"    Counterfactual pre-compute FAILED: {e}")
            import traceback; traceback.print_exc()

    # ---- [token_region_attn] Teacher-forcing attention capture ----
    print("    [token_region_attn] Capturing LLM attention ...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tr_cache = capture_attention_forward(model, pil_image, report)

    # ==================================================================
    # Generate heatmaps: one per finding per method
    # ==================================================================
    count = 0
    for fi, (label, _, _) in enumerate(findings, start=1):
        safe = label.lower().replace(" ", "_").replace("/", "_")[:25]
        print(f"      {fi}. {label}")

        # Finding text embedding in LLM space (shared by methods 2-5)
        f_emb = _get_finding_embedding(model, label)

        # ---- METHOD 1: attroll ----
        anatomical_mask = create_anatomical_mask(label, (H_img, W_img))
        finding_heatmap = base_heatmap_attroll * anatomical_mask
        finding_heatmap = normalize_map(finding_heatmap)
        out_path = method_dirs["attroll"] / f"finding_{fi:02d}_{safe}.png"
        save_heatmap_attroll(pil_image, finding_heatmap, out_path)
        count += 1
        print(f"         -> saved attroll")

        # ---- METHOD 2: crossmodal_attr ----
        if projector is not None and feat is not None:
            hm = compute_crossmodal_attribution(
                feat, projector, f_emb, label, H_img, W_img)
            if hm is not None:
                save_heatmap_crosscount(
                    pil_image, hm,
                    method_dirs["crossmodal_attr"] / f"f{fi:02d}_{safe}_crossmodal_attr.png")
                count += 1
                print(f"         -> saved crossmodal_attr")
            else:
                print(f"         FAIL crossmodal_attr")
        else:
            print(f"         SKIP crossmodal_attr (no projector/features)")

        # ---- METHOD 3: counterfactual ----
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

        # ---- METHOD 4: token_region_attn ----
        if tr_cache is not None and tr_cache.per_layer_img_attn:
            hm = compute_token_region_attention(
                model, tr_cache, label, H_img, W_img)
            if hm is not None:
                save_heatmap_gradtoken(
                    pil_image, hm,
                    method_dirs["token_region_attn"] / f"f{fi:02d}_{safe}_token_region_attn.png")
                count += 1
                print(f"         -> saved token_region_attn")
            else:
                print(f"         FAIL token_region_attn")
        else:
            print(f"         SKIP token_region_attn (no attention cache)")

        # ---- METHOD 5: vit_gradcam ----
        if projector is not None:
            hm = compute_vit_gradcam(
                model, pil_image, projector, f_emb, label, H_img, W_img)
            if hm is not None:
                save_heatmap_gradtoken(
                    pil_image, hm,
                    method_dirs["vit_gradcam"] / f"f{fi:02d}_{safe}_vit_gradcam.png")
                count += 1
                print(f"         -> saved vit_gradcam")
            else:
                print(f"         FAIL vit_gradcam")
        else:
            print(f"         SKIP vit_gradcam (no projector)")

        # Clear intermediate grad state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Clean up
    _write_summary(out_dir, img_path, report, finding_labels,
                   gt_report, gt_list, count)

    del feat, cf_cache, tr_cache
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

    # Get the vision-to-LLM projector (needed for methods 2,3,5)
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
              "methods crossmodal_attr, counterfactual, vit_gradcam "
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
    main()
