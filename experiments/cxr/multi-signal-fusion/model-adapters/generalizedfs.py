#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalized Fused-Signal XAI Pipeline
======================================
Model-agnostic fused XAI for chest X-ray VLMs. Four attribution signals
fused into a single heatmap per finding:

  1. RISE++ dense randomized masks     – pixel-level global saliency
  2. Per-patch counterfactual           – per-patch cosine-sim drop
  3. SmoothGrad Grad-CAM               – noise-averaged gradient attribution
  4. ViT attention rollout              – multi-layer "where the model looked"

Fusion uses an additive + multiplicative ensemble:
  fused = alpha*(weighted_add) + (1-alpha)*(element-wise product)

Supported models (via adapters in adapters/):
  - CXR-LLaVA-v2          (ECOFRI/CXR-LLAVA-v2)
  - BLIP-MIMIC-CXR         (adibvafa/BLIP-MIMIC-CXR)
  - LLaVA-Med v1.5         (microsoft/llava-med-v1.5-mistral-7b)
  - MedGemma 4B-IT         (google/medgemma-4b-it)

Usage:
  python generalizedfs.py --model cxr-llava
  python generalizedfs.py --model blip
  python generalizedfs.py --model llava-med
  python generalizedfs.py --model medgemma
"""

import os, sys, re, json, shutil, gc, argparse, abc, math
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field

# Prevent dual-module issue: when run as __main__, adapters that do
# 'from generalizedfs import register_adapter' would create a second copy.
# By registering this module under its canonical name, adapters always get
# the same ADAPTER_REGISTRY dict.
sys.modules.setdefault("generalizedfs", sys.modules[__name__])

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
OUT_ROOT  = Path("local/xainewtest/generalized/outputs")

LIMIT = 3

XAI_METHODS = ["counterfactual", "smoothgrad_gradcam", "attention_rollout"]


# ================================================================
# Hyperparameters (shared defaults — adapters can override)
# ================================================================
DEFAULT_HPARAMS = {
    "rise_masks":          2000,
    "rise_low_res":        14,
    "rise_prob":           0.5,
    "rise_batch":          4,
    "rise_soft":           False,
    "rise_center_jitter":  True,
    "blend_ppatch":        0.55,
    "gcam_k_blocks":       4,
    "smoothgrad_n":        30,
    "smoothgrad_sigma":    0.15,
    "attn_discard_ratio":  0.1,
    "attn_rollout_layers": None,   # None = all layers
    "fusion_alpha":        0.6,
    "heatmap_cmap":        "jet",
    "heatmap_alpha":       0.6,
    "percentile_low":      82.0,
    "percentile_high":     99.5,
    "gauss_sigma":         2.5,
    "heatmap_gamma":       2.0,
}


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

def save_heatmap(img: Image.Image, heatmap: np.ndarray, path: Path, hp: dict) -> None:
    import matplotlib
    heatmap = _apply_cxr_mask(heatmap)
    lo, hi = np.percentile(heatmap, [hp["percentile_low"], hp["percentile_high"]])
    if hi <= lo: hi = lo + 1e-6
    heatmap = np.clip((heatmap - lo) / (hi - lo), 0, 1).astype(np.float32)
    heatmap = np.power(heatmap, hp["heatmap_gamma"])
    try:
        import cv2
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=hp["gauss_sigma"],
                                   sigmaY=hp["gauss_sigma"],
                                   borderType=cv2.BORDER_REPLICATE)
    except Exception:
        pass
    cmap = matplotlib.colormaps.get_cmap(hp["heatmap_cmap"])
    colour = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    alpha = hp["heatmap_alpha"]
    blend = alpha * np.asarray(colour, np.float32) + (1 - alpha) * np.asarray(img, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(path)


# ================================================================
# Abstract VLM Adapter
# ================================================================
class VLMAdapter(abc.ABC):
    """
    Abstract adapter that every model must implement.
    The fused-signal pipeline calls ONLY these methods — never touches
    model internals directly.
    """

    def __init__(self):
        self.model = None
        self.hparams: dict = dict(DEFAULT_HPARAMS)

    # --- Loading ---
    @abc.abstractmethod
    def load_model(self, device: str = "cuda:0") -> None:
        """Load model, tokenizer, processor. Store on self.model etc."""

    # --- Properties ---
    @property
    @abc.abstractmethod
    def device(self) -> torch.device:
        """Primary device of the model."""

    @property
    @abc.abstractmethod
    def has_cls_token(self) -> bool:
        """Whether the ViT prepends a CLS token to the patch sequence."""

    @property
    @abc.abstractmethod
    def grid_size(self) -> Tuple[int, int]:
        """Patch grid (gh, gw) for the ViT at native image resolution."""

    @property
    def has_projector(self) -> bool:
        """Whether the model has a vision-to-LLM projector. Default True."""
        return True

    @property
    def proj_grid_size(self) -> Optional[Tuple[int, int]]:
        """If projector spatially downsamples (e.g. MedGemma AvgPool 64->16),
        return the projected grid size. Otherwise None (same as grid_size)."""
        return None

    # --- Image preprocessing ---
    @abc.abstractmethod
    def preprocess_image(self, pil_image: Image.Image) -> torch.Tensor:
        """Return pixel tensor ready for the patch embedding conv.
        Shape: (1, C, H, W) on the correct device and dtype."""

    # --- Patch embedding ---
    @abc.abstractmethod
    def get_patch_embedding_conv(self) -> nn.Module:
        """Return the Conv2d that converts pixels to patch embeddings."""

    # --- ViT forward from conv output ---
    @abc.abstractmethod
    def vit_forward_from_conv(self, conv_out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Forward through the ViT transformer from post-conv feature map.
        conv_out: (B, D, gh, gw).
        Returns: (patches, grid_h, grid_w) where patches is (B, P, D)
        with CLS already stripped if present. No gradient."""

    # --- Project patches to scoring space ---
    @abc.abstractmethod
    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Project ViT patch embeddings to the scoring space (LLM / ViT).
        Input:  (B, P_vit, D_vit)
        Output: (B, P_proj, D_score) — may spatially downsample."""

    # --- Finding direction vectors ---
    @abc.abstractmethod
    def get_finding_direction(self, finding: str, cf_cache: Any = None) -> torch.Tensor:
        """Return a direction vector in scoring space for cosine-sim scoring.
        Shape: (D_score,) on CPU."""

    # --- Report generation ---
    @abc.abstractmethod
    def generate_report(self, pil_image: Image.Image) -> str:
        """Generate a free-text radiology report from the image."""

    # --- Attention weight extraction ---
    @abc.abstractmethod
    def get_attention_weights(self, conv_out: torch.Tensor) -> List[torch.Tensor]:
        """Forward through the ViT from conv_out, collecting attention weights.
        Returns list of (1, S, S) tensors (head-averaged) per layer.
        S = (1+P) if has_cls_token else P."""

    # --- Grad-CAM forward with gradients on last K blocks ---
    @abc.abstractmethod
    def gradcam_forward(self, conv_out: torch.Tensor, K_blocks: int
                        ) -> Tuple[torch.Tensor, List[torch.Tensor], int, int]:
        """Forward through ViT with gradients enabled on last K blocks.
        Returns:
          projected: (1, P_proj, D_score) — projected patch features (WITH grad graph)
          block_inputs: list of leaf tensors with requires_grad_(True)
          grid_h, grid_w: patch grid dimensions
        """

    # --- SmoothGrad: produce noisy conv output ---
    def smoothgrad_noisy_conv(self, pil_image: Image.Image,
                              sigma: float) -> torch.Tensor:
        """Produce a noisy version of the patch-embedding conv output.
        Default: add Gaussian noise to preprocessed pixels, run through conv."""
        pix = self.preprocess_image(pil_image)
        arr = pix.cpu().float().numpy()
        noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
        noisy = np.clip(arr + noise, arr.min(), arr.max())
        noisy_t = torch.from_numpy(noisy).to(pix.device, dtype=pix.dtype)
        conv = self.get_patch_embedding_conv()
        with torch.no_grad():
            return conv(noisy_t)


# ================================================================
# CFCache — shared across all adapters
# ================================================================
@dataclass
class CFCache:
    adapter: Any                       # VLMAdapter
    pix: torch.Tensor                  # (1, C, H, W)
    base_proj_patches: torch.Tensor    # (1, P_proj, D_score)
    base_mean_norm: torch.Tensor       # (D_score,)
    base_conv: torch.Tensor            # (1, D_vit, gh, gw)
    zero_conv: torch.Tensor            # (1, D_vit, gh, gw)
    grid_h: int
    grid_w: int
    H: int
    W: int
    finding_dirs: Dict[str, torch.Tensor] = field(default_factory=dict)


# ================================================================
# Precompute cache (model-agnostic)
# ================================================================
def precompute_cache(adapter: VLMAdapter, pil_image: Image.Image) -> CFCache:
    pix = adapter.preprocess_image(pil_image)
    conv = adapter.get_patch_embedding_conv()
    expected = conv.weight.dtype
    pix_cast = pix.to(expected) if pix.dtype != expected else pix
    with torch.no_grad():
        base_conv = conv(pix_cast)
        zero_conv = conv(torch.zeros_like(pix_cast))
    patches, gh, gw = adapter.vit_forward_from_conv(base_conv)
    with torch.no_grad():
        base_proj = adapter.project_patches(patches).float()
        base_mean = F.normalize(base_proj.mean(dim=1), dim=-1)[0]
    _, _, H, W = pix.shape
    print(f"    Cache: pix={H}x{W}, grid={gh}x{gw}, proj_tokens={base_proj.shape[1]}")
    return CFCache(
        adapter=adapter, pix=pix.detach(),
        base_proj_patches=base_proj.cpu(),
        base_mean_norm=base_mean.cpu(),
        base_conv=base_conv.cpu(),
        zero_conv=zero_conv.cpu(),
        grid_h=gh, grid_w=gw, H=H, W=W,
    )


# ================================================================
# RISE mask generator (shared)
# ================================================================
def _generate_rise_masks(H, W, N, low_res=8, prob=0.5, soft=False, jitter=True):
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


# ================================================================
# Signal 1+2: Counterfactual (RISE++ + Per-Patch)
# ================================================================
def compute_counterfactual(cf: CFCache, text_emb: torch.Tensor, label: str,
                           H_img: int, W_img: int) -> Optional[np.ndarray]:
    try:
        adapter = cf.adapter
        hp = adapter.hparams
        device = adapter.device

        text_dir = F.normalize(text_emb.to(device).unsqueeze(0), dim=-1)
        base_mean = cf.base_mean_norm.to(device)
        base_proj = cf.base_proj_patches.to(device)
        gh, gw = cf.grid_h, cf.grid_w

        conv_layer = adapter.get_patch_embedding_conv()
        expected_dtype = conv_layer.weight.dtype
        base_conv = cf.base_conv.to(device=device, dtype=expected_dtype)
        zero_conv = cf.zero_conv.to(device=device, dtype=expected_dtype)

        # Per-patch cosine sim at projected resolution
        base_patch_sims = (F.normalize(base_proj, dim=-1) * text_dir.unsqueeze(1)).sum(dim=-1)
        P_proj = base_proj.shape[1]
        P_vit = gh * gw

        N = hp["rise_masks"]
        B = hp["rise_batch"]
        masks_cpu = _generate_rise_masks(gh, gw, N,
                                         low_res=hp["rise_low_res"], prob=hp["rise_prob"],
                                         soft=hp["rise_soft"], jitter=hp["rise_center_jitter"])

        base_sim = (base_mean.unsqueeze(0) * text_dir).sum()

        # RISE accumulator at ViT grid resolution
        sal_map = torch.zeros(gh, gw, dtype=torch.float32, device=device)
        hit_map = torch.zeros(gh, gw, dtype=torch.float32, device=device)
        # Per-patch accumulator at projected resolution
        ppatch_sal = torch.zeros(P_proj, dtype=torch.float32, device=device)
        ppatch_hit = torch.zeros(P_proj, dtype=torch.float32, device=device)

        proj_grid = adapter.proj_grid_size

        with torch.no_grad():
            for start in range(0, N, B):
                m = masks_cpu[start:start+B].to(device=device, dtype=torch.float32)
                b_size = m.shape[0]
                m_bin = (m >= 0.5).to(base_conv.dtype)
                masked_conv = base_conv * m_bin + zero_conv * (1.0 - m_bin)
                occ_patches, _, _ = adapter.vit_forward_from_conv(masked_conv)
                occ_proj = adapter.project_patches(occ_patches).float()

                # RISE: global mean similarity drop
                occ_mean = F.normalize(occ_proj.mean(dim=1), dim=-1)
                sims = (occ_mean * text_dir).sum(dim=-1)
                drops = torch.clamp(base_sim - sims, min=0.0).view(-1, 1, 1)
                m_f = m[:, 0].float()
                inv_m = 1.0 - m_f
                sal_map += (drops * inv_m).sum(dim=0)
                hit_map += inv_m.sum(dim=0)

                # Per-patch counterfactual at projected resolution
                occ_patch_sims = (F.normalize(occ_proj, dim=-1)
                                  * text_dir.unsqueeze(1)).sum(dim=-1)
                patch_drops = torch.clamp(base_patch_sims - occ_patch_sims, min=0.0)

                if proj_grid is not None and P_proj != P_vit:
                    pg_h, pg_w = proj_grid
                    pool_k = gh // pg_h
                    m_pooled = F.avg_pool2d(m_f.unsqueeze(1), kernel_size=pool_k, stride=pool_k)
                    m_pooled_bin = (m_pooled >= 0.5).float()
                    m_patch = m_pooled_bin.reshape(b_size, -1)
                else:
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
        if proj_grid is not None and P_proj != P_vit:
            pg_h, pg_w = proj_grid
            ppatch_map = (ppatch_sal / ppatch_hit).reshape(pg_h, pg_w)
            ppatch_map = F.interpolate(
                ppatch_map.unsqueeze(0).unsqueeze(0).float(),
                size=(gh, gw), mode="bilinear", align_corners=False
            )[0, 0].to(device)
        else:
            ppatch_map = (ppatch_sal / ppatch_hit).reshape(gh, gw)

        blend_w = hp["blend_ppatch"]
        heatmap = (blend_w * ppatch_map + (1.0 - blend_w) * rise_map).detach().cpu().numpy()

        heatmap = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float()
        heatmap = F.interpolate(heatmap, size=(H_img, W_img),
                                mode="bilinear", align_corners=False)[0, 0].numpy()
        return heatmap

    except Exception as e:
        print(f"         [counterfactual] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ================================================================
# Signal 4: Attention Rollout (model-agnostic)
# ================================================================
def compute_attention_rollout(adapter: VLMAdapter, H_img: int, W_img: int,
                              cf_cache: Optional[CFCache] = None) -> Optional[np.ndarray]:
    try:
        hp = adapter.hparams
        device = adapter.device
        conv_layer = adapter.get_patch_embedding_conv()

        if cf_cache is None:
            raise ValueError("cf_cache required for attention rollout")

        expected = conv_layer.weight.dtype
        base_conv = cf_cache.base_conv.to(device=device, dtype=expected)
        gh, gw = cf_cache.grid_h, cf_cache.grid_w
        P = gh * gw
        has_cls = adapter.has_cls_token
        S = (1 + P) if has_cls else P

        attn_weights_list = adapter.get_attention_weights(base_conv)

        if not attn_weights_list:
            print("         [attn_rollout] No attention weights captured")
            return None

        # For very large grids (4096+), compute on CPU to save VRAM
        compute_device = device if P <= 2048 else torch.device("cpu")
        discard_ratio = hp["attn_discard_ratio"]

        rollout = torch.eye(S, dtype=torch.float32, device=compute_device).unsqueeze(0)
        for aw in attn_weights_list:
            aw = aw.to(compute_device).float()
            if discard_ratio > 0:
                flat = aw.view(-1)
                k = max(1, int(flat.numel() * discard_ratio))
                threshold = flat.kthvalue(k).values.item()
                aw = aw.clone()
                aw[aw < threshold] = 0.0
            aw = aw / (aw.sum(dim=-1, keepdim=True) + 1e-12)
            aw = 0.5 * aw + 0.5 * torch.eye(S, device=compute_device).unsqueeze(0)
            rollout = torch.bmm(aw, rollout)

        if has_cls:
            attn_map = rollout[0, 0, 1:1 + P].cpu().numpy()
        else:
            attn_map = rollout[0].mean(dim=0).cpu().numpy()

        attn_map = attn_map - attn_map.min()
        if attn_map.max() > 0:
            attn_map = attn_map / attn_map.max()

        cam = attn_map.reshape(gh, gw)
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_full = F.interpolate(cam_t, size=(H_img, W_img),
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
        return cam_full

    except Exception as e:
        print(f"         [attn_rollout] FAILED: {e}")
        import traceback; traceback.print_exc()
        return None


# ================================================================
# Signal 3: Batched Grad-CAM (model-agnostic)
# ================================================================
def compute_gradcam_batch(adapter: VLMAdapter, labels: List[str],
                          H_img: int, W_img: int,
                          cf_cache: Optional[CFCache] = None
                          ) -> Dict[str, Optional[np.ndarray]]:
    results = {label: None for label in labels}
    if not labels:
        return results

    try:
        hp = adapter.hparams
        device = adapter.device
        conv_layer = adapter.get_patch_embedding_conv()
        has_cls = adapter.has_cls_token

        if cf_cache is None:
            raise ValueError("cf_cache required for gradcam")

        expected = conv_layer.weight.dtype
        base_conv = cf_cache.base_conv.to(device=device, dtype=expected)
        gh, gw = cf_cache.grid_h, cf_cache.grid_w
        P = gh * gw

        projected, block_inputs, gh2, gw2 = adapter.gradcam_forward(
            base_conv, hp["gcam_k_blocks"]
        )
        mean_proj = F.normalize(projected.float().mean(dim=1), dim=-1)

        for li, label in enumerate(labels):
            if cf_cache.finding_dirs and label in cf_cache.finding_dirs:
                text_emb = cf_cache.finding_dirs[label].to(device)
            else:
                text_emb = adapter.get_finding_direction(label, cf_cache).to(device)
            text_dir = F.normalize(text_emb.unsqueeze(0), dim=-1)
            score = (mean_proj * text_dir).sum()

            adapter.model.zero_grad(set_to_none=True)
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
                g = x_in.grad.float()
                a = x_in.detach().float()

                # Handle seq-first (S, B, D) vs batch-first (B, S, D)
                if g.shape[0] != 1 and g.shape[1] == 1:
                    g = g.permute(1, 0, 2)
                    a = a.permute(1, 0, 2)

                if has_cls:
                    gp = g[:, 1:1 + P, :]
                    ap = a[:, 1:1 + P, :]
                else:
                    gp = g[:, :P, :]
                    ap = a[:, :P, :]

                w = gp.mean(dim=1, keepdim=True)
                c = F.relu((w * ap).sum(dim=-1))[0]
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
def compute_smoothgrad_gradcam(adapter: VLMAdapter, pil_image: Image.Image,
                               labels: List[str], H_img: int, W_img: int,
                               cf_cache: Optional[CFCache] = None
                               ) -> Dict[str, Optional[np.ndarray]]:
    hp = adapter.hparams
    n_samples = hp["smoothgrad_n"]
    sigma = hp["smoothgrad_sigma"]

    accum = {label: None for label in labels}
    counts = {label: 0 for label in labels}

    for si in range(n_samples):
        if si == 0:
            sample_maps = compute_gradcam_batch(
                adapter, labels, H_img, W_img, cf_cache=cf_cache
            )
        else:
            noisy_conv = adapter.smoothgrad_noisy_conv(pil_image, sigma)
            noisy_cf = CFCache(
                adapter=adapter, pix=torch.empty(0),
                base_proj_patches=torch.empty(0),
                base_mean_norm=torch.empty(0),
                base_conv=noisy_conv.cpu(),
                zero_conv=torch.empty(0),
                grid_h=noisy_conv.shape[-2],
                grid_w=noisy_conv.shape[-1],
                H=cf_cache.H, W=cf_cache.W,
                finding_dirs=cf_cache.finding_dirs,
            )
            sample_maps = compute_gradcam_batch(
                adapter, labels, H_img, W_img, cf_cache=noisy_cf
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
            results[label] = (accum[label] / counts[label]).astype(np.float32)
        else:
            results[label] = None
    return results


# ================================================================
# Fusion: counterfactual + Grad-CAM + attention rollout
# ================================================================
def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return ((x - lo) / (hi - lo)).astype(np.float32)

def fuse_heatmaps(cf_map: np.ndarray,
                  gcam_map: Optional[np.ndarray],
                  attn_map: Optional[np.ndarray] = None,
                  alpha: float = 0.6) -> np.ndarray:
    maps, norms = [], []
    cf_n = _norm01(cf_map.astype(np.float32))
    maps.append(cf_n); norms.append(cf_n)
    if gcam_map is not None:
        gcam_n = _norm01(gcam_map.astype(np.float32))
        maps.append(gcam_n); norms.append(gcam_n)
    if attn_map is not None:
        attn_n = _norm01(attn_map.astype(np.float32))
        maps.append(attn_n); norms.append(attn_n)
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


# ================================================================
# Process one image (model-agnostic)
# ================================================================
def process_image(adapter: VLMAdapter, pil_image: Image.Image, img_path: Path,
                  out_dir: Path, gt_report: str = "") -> int:
    hp = adapter.hparams

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W_img, H_img = pil_image.size

    # 1) Generate report
    print("    Generating report ...")
    report = adapter.generate_report(pil_image).strip()
    if not report:
        (out_dir / "error.txt").write_text("Empty report", encoding="utf-8")
        return 0
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print(f"    Report: {report[:120]}...")

    # 2) Extract findings
    findings = extract_findings(report)
    finding_labels = [f[0] for f in findings]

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
        _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, 0)
        return 0

    if gt_list:
        gt_set_lower = {g.lower() for g in gt_list}
        findings = [(l, s, e) for l, s, e in findings if l.lower() in gt_set_lower]
        print(f"    Findings after GT filter ({len(findings)}): {[f[0] for f in findings]}")
        if not findings:
            print("    No predicted findings match GT -> skip heatmaps")
            _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, 0)
            return 0
    else:
        print("    WARNING: no GT labels available, skipping heatmaps")
        _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, 0)
        return 0

    if not adapter.has_projector:
        print("    SKIP: model has no projector")
        _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, 0)
        return 0

    # 3) Pre-compute cache
    print("    [cache] Precomputing ...")
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    cf_cache = precompute_cache(adapter, pil_image)

    # 3b) Compute finding directions
    all_labels = [label for label, _, _ in findings]
    print(f"    [find_dirs] Computing finding directions for {len(all_labels)} findings ...")
    for label in all_labels:
        cf_cache.finding_dirs[label] = adapter.get_finding_direction(label, cf_cache)
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 4) SmoothGrad Grad-CAM
    print(f"    [smoothgrad] Computing SmoothGrad Grad-CAM (N={hp['smoothgrad_n']}) ...")
    gcam_maps = compute_smoothgrad_gradcam(
        adapter, pil_image, all_labels, H_img, W_img, cf_cache=cf_cache
    )

    # 5) Attention rollout
    print("    [attn_rollout] Computing ViT attention rollout ...")
    attn_map = compute_attention_rollout(adapter, H_img, W_img, cf_cache=cf_cache)
    if attn_map is not None:
        print("    [attn_rollout] OK")
    else:
        print("    [attn_rollout] FAILED — will fuse without it")

    count = 0
    for fi, (label, _, _) in enumerate(findings, start=1):
        safe = label.lower().replace(" ", "_").replace("/", "_")[:25]
        print(f"      {fi}. {label}")

        f_emb = cf_cache.finding_dirs.get(label)
        if f_emb is None:
            f_emb = adapter.get_finding_direction(label, cf_cache)

        cf_hm = compute_counterfactual(cf_cache, f_emb, label, H_img, W_img)
        gcam_hm = gcam_maps.get(label)

        if cf_hm is not None:
            hm = fuse_heatmaps(cf_hm, gcam_hm, attn_map, alpha=hp["fusion_alpha"])
            save_heatmap(pil_image, hm,
                         out_dir / f"f{fi:02d}_{safe}_counterfactual.png", hp)
            count += 1
            tags = []
            if gcam_hm is not None: tags.append("smoothgrad")
            if attn_map is not None: tags.append("attn_rollout")
            fused_tag = "+" + "+".join(tags) if tags else ""
            print(f"         -> saved counterfactual{fused_tag}")
        elif gcam_hm is not None:
            hm = gcam_hm
            if attn_map is not None:
                hm = fuse_heatmaps(gcam_hm, None, attn_map, alpha=hp["fusion_alpha"])
            save_heatmap(pil_image, hm,
                         out_dir / f"f{fi:02d}_{safe}_counterfactual.png", hp)
            count += 1
            print(f"         -> saved gradcam-only (counterfactual failed)")
        else:
            print(f"         FAIL: no heatmap signals available")

        if torch.cuda.is_available(): torch.cuda.empty_cache()

    _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, count)
    return count


# ================================================================
# Summary writer
# ================================================================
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
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ================================================================
# Adapter registry
# ================================================================
ADAPTER_REGISTRY: Dict[str, type] = {}

def register_adapter(name: str):
    def decorator(cls):
        ADAPTER_REGISTRY[name] = cls
        return cls
    return decorator

def get_adapter(name: str) -> VLMAdapter:
    if name not in ADAPTER_REGISTRY:
        try:
            __import__(f"adapters.{name.replace('-', '_')}", fromlist=["_"])
        except ImportError:
            pass
    if name not in ADAPTER_REGISTRY:
        raise ValueError(f"Unknown adapter '{name}'. Available: {list(ADAPTER_REGISTRY.keys())}")
    return ADAPTER_REGISTRY[name]()


# ================================================================
# Import all adapters
# ================================================================
def _import_adapters():
    adapters_dir = Path(__file__).parent / "adapters"
    if adapters_dir.is_dir():
        sys.path.insert(0, str(Path(__file__).parent))
        for f in adapters_dir.glob("*.py"):
            if f.name.startswith("_"):
                continue
            try:
                __import__(f"adapters.{f.stem}", fromlist=["_"])
            except Exception as e:
                print(f"WARNING: failed to import adapter {f.name}: {e}")


# ================================================================
# main
# ================================================================
def main():
    parser = argparse.ArgumentParser(description="Generalized Fused-Signal XAI")
    parser.add_argument("--model", type=str, required=True,
                        help="Model adapter name: cxr-llava, blip, llava-med, medgemma")
    parser.add_argument("--limit", type=int, default=LIMIT,
                        help="Max images to process")
    parser.add_argument("--device", type=str, default="cuda:2",
                        help="Device to load model on")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: outputs/<model>)")
    args = parser.parse_args()

    _import_adapters()

    adapter = get_adapter(args.model)
    out_root = Path(args.output) if args.output else OUT_ROOT / args.model

    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    print(f"Model  : {args.model}")
    print(f"Device : {args.device}")
    print(f"Output : {out_root}")
    print(f"Methods: {XAI_METHODS}\n")

    out_root.mkdir(parents=True, exist_ok=True)

    print("Loading model ...")
    adapter.load_model(device=args.device)
    print("Model loaded\n")

    data = read_jsonl(JSONL)[:args.limit]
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
        sample_dir = out_root / sid
        gt_report = _extract_gt_report(row)

        print(f"[{idx}] {img_path.name} -> {sample_dir}")
        n = process_image(adapter, pil, img_path, sample_dir, gt_report=gt_report)
        total += n
        print(f"    -> {n} heatmaps\n")

        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"Done -- {total} heatmaps in {out_root}")


if __name__ == "__main__":
    main()
