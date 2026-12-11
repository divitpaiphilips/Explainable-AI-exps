"""
M3D-LaMed-Phi-3-4B Explainability Suite (5 methods in one pipeline)
====================================================================

For each (volume, finding) pair from ReXGroundingCT we run five different
attribution methods and evaluate each one against the ground-truth segmentation
mask. Each method produces a 3D heatmap of the same shape as the resampled
input (32, 256, 256). We do NOT touch the model weights -- everything is purely
inference-time interpretability.

Methods
-------
  M1 LLM cross-attention (raw)
        Mean over heads & layers of the attention from the target tokens
        (teacher-forced finding text) onto the 256 visual positions.
  M2 LLM attention rollout (Abnar & Zuidema, 2020)
        Rollout = product over layers of (0.5 * A_bar + 0.5 * I), where
        A_bar is the head-averaged attention. Same target slice as M1.
  M3 Integrated Gradients on the 256 projected visual tokens
        Riemann path-integral of d log p(target) / d v_i from a zero
        baseline to the real visual tokens. Sundararajan et al. 2017.
  M4 3D Grad-CAM on the last ViT block
        Hook the last block's output (1, 2048, 768), reshape to
        (1, 768, 8, 16, 16), gradient w.r.t. log p(target), apply the
        ViT-style Grad-CAM formulation.
  M5 Visual-token ablation (faithful, model-agnostic)
        For each of the 256 visual tokens, zero it out and measure
        delta log p(target). 256-d importance map -> (4, 8, 8).

Evaluation against the ReXGroundingCT mask for each finding
-----------------------------------------------------------
  - IoU at the heatmap's optimal threshold (0.05 .. 0.95 sweep).
  - Pointing-game accuracy (does the argmax voxel fall inside the mask?).
  - Deletion AUC (Petsiuk et al., 2018, RISE) computed by progressively
    removing the highest-scored 8x32x32 voxel blocks and measuring how fast
    the target log-prob drops -- lower AUC means more faithful.

Outputs
-------
  local/3dxai/3dvlm/xai_results/<split>/
      heatmaps/<volume>__f<idx>__<method>.nii.gz   (resampled grid)
      metrics.json                                 (per-(vol,finding,method))
      summary.json                                 (aggregate per-method)
"""

# ---------------------------------------------------------------------------
# Imports & module reuse
# ---------------------------------------------------------------------------
import os
import json
import math
import argparse
import importlib.util
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

# Re-use the already-tested wrapper, preprocessing and IO from m3dlamed.py
_THIS_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("threedvlm", str(_THIS_DIR / "m3dlamed.py"))
threedvlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(threedvlm)

M3DLaMed                    = threedvlm.M3DLaMed
preprocess_ct_volume_for_m3d = threedvlm.preprocess_ct_volume_for_m3d
load_ct_volume              = threedvlm.load_ct_volume
load_ground_truth_reports   = threedvlm.load_ground_truth_reports
get_report_key              = threedvlm.get_report_key
DATASET_DIR                 = threedvlm.DATASET_DIR
DATASET_JSON                = threedvlm.DATASET_JSON
TARGET_DEPTH                = threedvlm.TARGET_DEPTH
TARGET_HW                   = threedvlm.TARGET_HW

OUTPUT_ROOT  = _THIS_DIR / "xai_results"
SEG_DIR      = DATASET_DIR / "segmentations"

# ---------------------------------------------------------------------------
# Geometry of the model
# ---------------------------------------------------------------------------
# Vision-tower 3D ViT:   patch size (4, 16, 16) on input (1, 1, 32, 256, 256)
#   -> patch grid (D=8, H=16, W=16) = 2048 tokens
VIT_GRID = (8, 16, 16)
# mm_projector spatial-pool with kernel=2 collapses to (4, 8, 8) = 256 tokens
PROJ_GRID = (4, 8, 8)
N_VISUAL = PROJ_GRID[0] * PROJ_GRID[1] * PROJ_GRID[2]   # 256

# After prepare_inputs_for_multimodal the visual tokens occupy positions 1..256
# in the LLM input embedding sequence (position 0 is BOS).
VIS_POS_START = 1
VIS_POS_END   = 1 + N_VISUAL  # exclusive

PROMPT_QUESTION = (
    "Can you provide a detailed radiology report describing the findings "
    "in this chest CT volume?"
)


def _force_eager_attention(model: "M3DLaMed"):
    """SDPA / FlashAttention silently drop output_attentions. Force eager so
    M1/M2 work. Safe: weights are unchanged, only the attention impl flag.
    """
    base = model.model.model
    base.config._attn_implementation = "eager"
    for layer in base.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.config._attn_implementation = "eager"
            # Older transformers used dedicated *SdpaAttention classes; rebind
            # to the eager Phi3Attention class if present.
            try:
                from transformers.models.phi3 import modeling_phi3 as _mp
                if hasattr(_mp, "Phi3Attention") and \
                   layer.self_attn.__class__ is not _mp.Phi3Attention:
                    layer.self_attn.__class__ = _mp.Phi3Attention
            except Exception:
                pass


def _freeze_and_checkpoint(model: "M3DLaMed"):
    """Disable parameter grads and turn on gradient checkpointing on the LLM
    so backward through the 4B Phi-3 fits in a 16 GB GPU (Grad-CAM, IG)."""
    for p in model.model.parameters():
        p.requires_grad_(False)
    base = model.model.model
    if hasattr(base, "gradient_checkpointing_enable"):
        # use_reentrant=False is required when inputs don't require grad
        try:
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            base.gradient_checkpointing_enable()

# ---------------------------------------------------------------------------
# Helpers: build inputs_embeds with custom visual tokens, and a target slice
# ---------------------------------------------------------------------------
def _build_inputs_embeds(
    model: M3DLaMed,
    visual_tokens: torch.Tensor,        # (1, 256, llm_dim)
    target_text: str,
):
    """
    Construct the LLM input by splicing `visual_tokens` into the prompt and
    appending the target text. Returns (inputs_embeds, attention_mask,
    target_slice) where target_slice is the [start, end) range of positions in
    the full sequence that correspond to the target tokens (used for loss /
    attribution).
    """
    tok = model.tokenizer
    img_ph = model.image_token * N_VISUAL
    # The Phi-3 SP tokenizer auto-prepends BOS.
    prompt_ids = tok(img_ph + PROMPT_QUESTION + " ", return_tensors="pt").input_ids
    target_ids = tok(target_text, return_tensors="pt", add_special_tokens=False).input_ids
    full_ids = torch.cat([prompt_ids, target_ids], dim=1).to(model.device)

    embed = model.model.get_model().embed_tokens
    text_emb = embed(full_ids)                                  # (1, T, D)

    # Layout produced by prepare_inputs_for_multimodal:
    #   [BOS_emb, vis_0..vis_255, prompt_after_placeholder..., target...]
    # text_emb already includes 1 BOS + 256 placeholders + question + target,
    # so just splice visual_tokens over positions 1..257.
    inputs_embeds = torch.cat(
        [text_emb[:, :1, :],
         visual_tokens.to(text_emb.dtype),
         text_emb[:, 1 + N_VISUAL:, :]],
        dim=1,
    )
    seq_len = inputs_embeds.shape[1]
    target_len = target_ids.shape[1]
    target_slice = (seq_len - target_len, seq_len)
    attn_mask = torch.ones(1, seq_len, device=model.device, dtype=torch.long)
    return inputs_embeds, attn_mask, target_slice, target_ids.to(model.device)


def _target_logprob(
    model: M3DLaMed,
    visual_tokens: torch.Tensor,
    target_text: str,
    output_attentions: bool = False,
    create_graph: bool = False,
) -> Tuple[torch.Tensor, Dict]:
    """
    Forward the LLM with custom visual tokens, return the *summed* log-prob of
    the target tokens (a scalar tensor) and aux info (attentions, slice).
    """
    inputs_embeds, attn_mask, t_slice, target_ids = _build_inputs_embeds(
        model, visual_tokens, target_text,
    )
    # Bypass the multimodal prep entirely (images=None means the wrapped
    # `forward` skips prepare_inputs_for_multimodal because input_ids is None
    # too) by going through the underlying Phi3 forward.
    base = model.model.model            # LamedPhi3Model -> Phi3Model
    lm_head = model.model.lm_head

    # We have to call the *Phi3* forward to get hidden states. We can't use the
    # custom Lamed forward because it doesn't accept inputs_embeds without
    # image triggers. Calling base directly gives hidden states.
    # NOTE: SDPA does not support output_attentions; eager attention is
    # forced by `_force_eager_attention(model)` once at startup.
    out = base(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        output_attentions=output_attentions,
        return_dict=True,
    )
    logits = lm_head(out.last_hidden_state)             # (1, T, V)

    # Compute log p(target_t | context_<t) for each target position
    s, e = t_slice
    # Logits at position p predict token at position p+1. For target tokens at
    # positions [s, e), the predictive logits live at [s-1, e-1).
    pred_logits = logits[:, s - 1 : e - 1, :]
    log_probs = F.log_softmax(pred_logits.float(), dim=-1)
    gold = target_ids[:, : e - s]                       # (1, n_target)
    tgt_logp = log_probs.gather(-1, gold.unsqueeze(-1)).squeeze(-1)  # (1, n_target)
    scalar = tgt_logp.sum()
    info = dict(target_slice=t_slice,
                attentions=out.attentions if output_attentions else None,
                target_token_logp=tgt_logp.detach().float().cpu())
    return scalar, info


# ---------------------------------------------------------------------------
# M1, M2: LLM attention-based methods
# ---------------------------------------------------------------------------
@torch.no_grad()
def attn_target_to_visual(
    model: M3DLaMed,
    visual_tokens: torch.Tensor,
    target_text: str,
    rollout: bool,
) -> np.ndarray:
    """
    Returns a (4, 8, 8) heatmap.
      rollout=False -> raw mean over layers and heads (M1)
      rollout=True  -> Abnar-Zuidema rollout (M2)
    """
    _, info = _target_logprob(
        model, visual_tokens, target_text, output_attentions=True,
    )
    attns: Tuple[torch.Tensor] = info["attentions"]      # tuple of (1,H,T,T)
    s, e = info["target_slice"]

    if not rollout:
        # M1: mean over layers, mean over heads, slice rows=target, cols=visual
        per_layer = []
        for A in attns:
            A_bar = A.float().mean(dim=1)                # (1, T, T)
            per_layer.append(A_bar[:, s:e, VIS_POS_START:VIS_POS_END])
        stack = torch.stack(per_layer, dim=0)            # (L, 1, n_t, 256)
        scores = stack.mean(dim=0)[0].mean(dim=0)        # (256,)
    else:
        # M2: rollout. Add residual identity, normalise rows, multiply.
        T = attns[0].shape[-1]
        eye = torch.eye(T, device=attns[0].device).unsqueeze(0)
        roll = eye.clone().float()
        for A in attns:
            A_bar = A.float().mean(dim=1)                # (1, T, T)
            A_aug = 0.5 * A_bar + 0.5 * eye
            A_aug = A_aug / A_aug.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            roll = A_aug @ roll
        # Use the row corresponding to each target position, mean across them
        scores = roll[0, s:e, VIS_POS_START:VIS_POS_END].mean(dim=0)  # (256,)

    return scores.float().cpu().numpy().reshape(PROJ_GRID)


# ---------------------------------------------------------------------------
# M3: Integrated Gradients on the 256 visual tokens
# ---------------------------------------------------------------------------
def integrated_gradients_visual(
    model: M3DLaMed,
    visual_tokens: torch.Tensor,         # (1, 256, D)
    target_text: str,
    n_steps: int = 24,
) -> np.ndarray:
    """
    IG with a zero baseline on the 256 projected visual tokens.
    Returns (4, 8, 8) importance heatmap (sum over hidden dim of |attribution|).
    """
    baseline = torch.zeros_like(visual_tokens)
    grads_accum = torch.zeros_like(visual_tokens, dtype=torch.float32)

    for k in range(1, n_steps + 1):
        alpha = k / n_steps
        v = (baseline + alpha * (visual_tokens - baseline)).detach().requires_grad_(True)
        scalar, _ = _target_logprob(model, v, target_text)
        grad = torch.autograd.grad(scalar, v, retain_graph=False, create_graph=False)[0]
        grads_accum += grad.float().detach()
        del v, grad, scalar
    avg_grad = grads_accum / n_steps
    attribution = (visual_tokens.float() - baseline.float()) * avg_grad
    # Reduce hidden dimension by L1 norm, reshape to grid
    importance = attribution.abs().sum(dim=-1).squeeze(0)        # (256,)
    return importance.cpu().numpy().reshape(PROJ_GRID)


# ---------------------------------------------------------------------------
# M4: 3D Grad-CAM on the last ViT block
# ---------------------------------------------------------------------------
def gradcam_vit_last_block(
    model: M3DLaMed,
    volume_pt: torch.Tensor,             # (1, 1, 32, 256, 256)
    target_text: str,
) -> np.ndarray:
    """
    ViT-style Grad-CAM on the patch features after the last transformer block.
    Returns an (8, 16, 16) heatmap (the ViT patch grid; coarser methods
    produce (4, 8, 8) but this lives one stage upstream).
    """
    vit = model.model.get_model().vision_tower.vision_tower    # myViT
    last_block = vit.blocks[-1]

    feats: Dict[str, torch.Tensor] = {}

    def fwd_hook(_, __, output):
        # Detach + re-enable grad so backward stops cleanly here even when all
        # model params are frozen (otherwise no_grad-style optimisation skips
        # graph construction). Returning the new tensor makes downstream
        # blocks consume it.
        out = output.detach().clone().requires_grad_(True)
        feats["act"] = out
        return out

    h = last_block.register_forward_hook(fwd_hook)

    # Need gradients flowing through encode_images
    volume_pt = volume_pt.detach().requires_grad_(False)
    visual_tokens = model.model.encode_images(volume_pt)        # (1, 256, llm_dim)
    h.remove()

    act = feats["act"]                                          # (1, T, 768)
    # IMPORTANT: take gradient w.r.t. `act` (the actual hook return that lives
    # in the autograd graph), THEN slice. If we slice first and then call
    # autograd.grad on the slice, the slice node is downstream of `act` but
    # `scalar` depends on `act` directly -- autograd.grad returns None.
    scalar, _ = _target_logprob(model, visual_tokens, target_text)
    grads_full = torch.autograd.grad(scalar, act, retain_graph=False,
                                     allow_unused=True)[0]
    if grads_full is None:
        grads_full = torch.zeros_like(act)

    if act.shape[1] == VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2] + 1:
        act_patches = act[:, 1:, :]                              # drop CLS
        grads = grads_full[:, 1:, :]
    else:
        act_patches = act
        grads = grads_full

    # ViT-style Grad-CAM: weight each channel by mean grad over patches,
    # then ReLU sum.  cam_p = ReLU( sum_c alpha_c * F_{p,c} ),
    #   alpha_c = mean_p(grad_{p,c})
    with torch.no_grad():
        feat = act_patches.detach()
        g = grads.detach()
        alpha = g.mean(dim=1, keepdim=True)                  # (1, 1, 768)
        cam = (alpha * feat).sum(dim=-1).squeeze(0)          # (P,)
        cam = torch.relu(cam).float().cpu().numpy().reshape(VIT_GRID)
    return cam


# ---------------------------------------------------------------------------
# M5: Visual-token ablation (faithful)
# ---------------------------------------------------------------------------
@torch.no_grad()
def ablation_visual_tokens(
    model: M3DLaMed,
    visual_tokens: torch.Tensor,
    target_text: str,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Zero each visual token in turn, measure delta log p(target).
    256 forward passes per finding (batched). Returns (4, 8, 8) heatmap.
    """
    # Reference log-prob (no ablation)
    ref_scalar, _ = _target_logprob(model, visual_tokens, target_text)
    ref_lp = float(ref_scalar.item())

    deltas = np.zeros(N_VISUAL, dtype=np.float32)
    for start in range(0, N_VISUAL, batch_size):
        end = min(start + batch_size, N_VISUAL)
        # Build a batch of B different ablated visual_tokens
        B = end - start
        v_batch = visual_tokens.repeat(B, 1, 1).clone()          # (B, 256, D)
        for j, tok_idx in enumerate(range(start, end)):
            v_batch[j, tok_idx, :] = 0.0
        # Compute log-prob per batch element by running them one at a time
        # (the helper assumes batch=1; running them sequentially is fine since
        # each forward is short and we already won 16x by avoiding model
        # reload).  If you want speed, vectorise _target_logprob over batch.
        for j in range(B):
            sc, _ = _target_logprob(model, v_batch[j:j + 1], target_text)
            deltas[start + j] = ref_lp - float(sc.item())  # higher = more important
    return deltas.reshape(PROJ_GRID)


# ---------------------------------------------------------------------------
# Heatmap upsampling and metrics
# ---------------------------------------------------------------------------
def upsample_to_input_grid(grid: np.ndarray) -> np.ndarray:
    """(d, h, w) -> (32, 256, 256) trilinear, then min-max normalise to [0, 1]."""
    t = torch.from_numpy(grid.astype(np.float32))[None, None]
    t = F.interpolate(t, size=(TARGET_DEPTH, TARGET_HW, TARGET_HW),
                      mode="trilinear", align_corners=False).squeeze().numpy()
    mn, mx = float(t.min()), float(t.max())
    return (t - mn) / (mx - mn + 1e-8)


def resize_mask(mask_3d: np.ndarray) -> np.ndarray:
    """Resize a binary mask in original (H, W, D) to (32, 256, 256)."""
    # nibabel order is (H, W, D); model space is (D, H, W)
    m = np.transpose(mask_3d, (2, 0, 1)).astype(np.float32)
    t = torch.from_numpy(m)[None, None]
    t = F.interpolate(t, size=(TARGET_DEPTH, TARGET_HW, TARGET_HW),
                      mode="nearest").squeeze().numpy()
    return (t > 0.5).astype(np.uint8)


def iou_at_best_threshold(heatmap: np.ndarray, mask: np.ndarray,
                          thresholds=np.linspace(0.05, 0.95, 19)):
    if mask.sum() == 0:
        return float("nan"), float("nan")
    best_iou, best_t = 0.0, 0.0
    for t in thresholds:
        pred = (heatmap >= t).astype(np.uint8)
        inter = float((pred & mask).sum())
        union = float((pred | mask).sum())
        if union == 0:
            continue
        iou = inter / union
        if iou > best_iou:
            best_iou, best_t = iou, float(t)
    return best_iou, best_t


def pointing_game(heatmap: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    flat = heatmap.argmax()
    coords = np.unravel_index(flat, heatmap.shape)
    return float(mask[coords] > 0)


def mass_in_mask_ratio(heatmap: np.ndarray, mask: np.ndarray) -> float:
    """Concentration ratio: fraction of heatmap mass inside the mask divided
    by the volume fraction occupied by the mask. =1 means heatmap is uniform
    (no localisation). >1 means heatmap is preferentially inside the mask.
    A perfectly-grounded heatmap on a 0.06%-volume lesion would give ~1500.
    """
    if mask.sum() == 0:
        return float("nan")
    total = float(heatmap.sum())
    if total <= 0:
        return float("nan")
    inside = float(heatmap[mask > 0].sum())
    frac_in = inside / total
    vol_frac = float(mask.sum()) / float(mask.size)
    if vol_frac <= 0:
        return float("nan")
    return frac_in / vol_frac


def coarse_iou_and_pointing(
    grid: np.ndarray,
    mask_full: np.ndarray,
    thresholds=np.linspace(0.05, 0.95, 19),
):
    """Evaluate the heatmap on its NATIVE grid (4x8x8 for projector tokens or
    8x16x16 for the ViT) by max-pooling the GT mask down to the same shape.
    This avoids penalising methods for the architectural resolution ceiling.
    Returns (best_iou, best_threshold, pointing_game).
    """
    if mask_full.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    target = grid.shape
    m = torch.from_numpy(mask_full.astype(np.float32))[None, None]
    # Any voxel hit -> block hit.
    m_grid = F.adaptive_max_pool3d(m, target).squeeze().numpy()
    m_grid = (m_grid > 0.5).astype(np.uint8)
    if m_grid.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    # Min-max normalise grid for comparable thresholds.
    g = grid.astype(np.float32)
    mn, mx = float(g.min()), float(g.max())
    g = (g - mn) / (mx - mn + 1e-8)
    best_iou, best_t = 0.0, 0.0
    for t in thresholds:
        pred = (g >= t).astype(np.uint8)
        inter = float((pred & m_grid).sum())
        union = float((pred | m_grid).sum())
        if union == 0:
            continue
        iou = inter / union
        if iou > best_iou:
            best_iou, best_t = iou, float(t)
    am = np.unravel_index(g.argmax(), g.shape)
    pg = float(m_grid[am] > 0)
    return best_iou, best_t, pg


@torch.no_grad()
def deletion_auc(
    model: M3DLaMed,
    visual_tokens: torch.Tensor,
    target_text: str,
    grid_heatmap: np.ndarray,            # (4, 8, 8) before upsampling
    n_steps: int = 16,
) -> float:
    """
    RISE-style deletion: progressively zero visual tokens in *decreasing* order
    of grid_heatmap. Track target log-prob vs fraction deleted, return AUC
    (lower = more faithful).
    """
    flat = grid_heatmap.flatten()
    order = np.argsort(-flat)                            # most important first
    chunk = max(1, N_VISUAL // n_steps)
    fractions = []
    logps = []
    v = visual_tokens.clone()
    # Initial log prob
    sc0, _ = _target_logprob(model, v, target_text)
    logps.append(float(sc0.item()))
    fractions.append(0.0)
    deleted = 0
    for step in range(n_steps):
        idx = order[step * chunk : (step + 1) * chunk]
        for k in idx:
            v[0, int(k), :] = 0.0
        deleted += len(idx)
        sc, _ = _target_logprob(model, v, target_text)
        logps.append(float(sc.item()))
        fractions.append(deleted / N_VISUAL)
    # Normalise log-probs to [0, 1] (bigger = better) for AUC integration.
    arr = np.array(logps)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(arr, fractions))


# ---------------------------------------------------------------------------
# Per-finding driver
# ---------------------------------------------------------------------------
def save_heatmap_nii(arr: np.ndarray, path: Path):
    """Save (D, H, W) heatmap as NIfTI with identity affine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.Nifti1Image(np.transpose(arr, (1, 2, 0)).astype(np.float32),
                          affine=np.eye(4))
    nib.save(nii, str(path))


def run_one_volume(
    model: M3DLaMed,
    sample: Dict,
    split: str,
    methods: List[str],
    out_dir: Path,
    ct_volumes_dir: Optional[str],
    ig_steps: int,
    ablation_batch: int,
    deletion_steps: int,
):
    volume_name = sample["name"]
    findings: Dict[str, str] = sample["findings"]
    print(f"\n{'=' * 60}\n[{volume_name}] findings={len(findings)}")

    # 1. Volume
    try:
        vol_hu = load_ct_volume(volume_name, ct_volumes_dir)
    except Exception as e:
        print(f"  ERROR loading volume: {e}")
        return []
    vol_in = preprocess_ct_volume_for_m3d(vol_hu)
    volume_pt = (
        torch.from_numpy(vol_in).unsqueeze(0)
        .to(device=model.device, dtype=model.dtype)
    )
    print(f"  preprocessed -> {vol_in.shape}")

    # 2. Compute visual tokens once
    with torch.no_grad():
        visual_tokens = model.model.encode_images(volume_pt).detach()
    print(f"  visual tokens: {tuple(visual_tokens.shape)}")

    # 3. Load segmentation mask (F, H, W, D) if available
    seg_path = SEG_DIR / volume_name
    seg_arr = None
    if seg_path.exists():
        seg_arr = nib.load(str(seg_path)).get_fdata()
        print(f"  segmentation mask: {seg_arr.shape}")
    else:
        print(f"  WARNING no seg mask at {seg_path}")

    results = []
    for f_idx, f_text in findings.items():
        print(f"\n  -- finding {f_idx}: {f_text[:70]}...")
        finding_metrics: Dict[str, Dict] = {"finding_text": f_text}

        gt_mask_resampled = None
        if seg_arr is not None and int(f_idx) < seg_arr.shape[0]:
            gt_mask_resampled = resize_mask(seg_arr[int(f_idx)])
            finding_metrics["gt_voxels_resampled"] = int(gt_mask_resampled.sum())

        for method in methods:
            print(f"     [{method}] ", end="", flush=True)
            try:
                if method == "attn_raw":
                    grid = attn_target_to_visual(model, visual_tokens, f_text, rollout=False)
                elif method == "attn_rollout":
                    grid = attn_target_to_visual(model, visual_tokens, f_text, rollout=True)
                elif method == "ig":
                    grid = integrated_gradients_visual(model, visual_tokens, f_text, n_steps=ig_steps)
                elif method == "gradcam_vit":
                    grid = gradcam_vit_last_block(model, volume_pt, f_text)
                elif method == "ablation":
                    grid = ablation_visual_tokens(model, visual_tokens, f_text, batch_size=ablation_batch)
                else:
                    print(f"unknown method {method}")
                    continue

                heatmap = upsample_to_input_grid(grid)

                tag = f"{volume_name.replace('.nii.gz', '')}__f{f_idx}__{method}"
                save_heatmap_nii(heatmap, out_dir / "heatmaps" / f"{tag}.nii.gz")

                m = {"grid_shape": list(grid.shape)}
                if gt_mask_resampled is not None:
                    # Voxel-grid metrics (penalised by 65k-voxel-per-token ceiling).
                    iou, best_t = iou_at_best_threshold(heatmap, gt_mask_resampled)
                    m["iou_best"] = iou
                    m["iou_best_threshold"] = best_t
                    m["pointing_game"] = pointing_game(heatmap, gt_mask_resampled)
                    m["mass_in_mask_ratio"] = mass_in_mask_ratio(heatmap, gt_mask_resampled)
                    # Native-grid metrics (mask max-pooled to grid, fair to architecture).
                    c_iou, c_thr, c_pg = coarse_iou_and_pointing(grid, gt_mask_resampled)
                    m["coarse_iou_best"] = c_iou
                    m["coarse_iou_best_threshold"] = c_thr
                    m["coarse_pointing_game"] = c_pg
                # Faithfulness deletion AUC for cell-grained methods (not gradcam_vit
                # which lives on a different grid)
                if method != "gradcam_vit":
                    m["deletion_auc"] = deletion_auc(
                        model, visual_tokens, f_text, grid, n_steps=deletion_steps,
                    )
                finding_metrics[method] = m

                if "iou_best" in m:
                    print(
                        f"IoU={m['iou_best']:.3f} pt={m['pointing_game']:.0f} "
                        f"cIoU={m['coarse_iou_best']:.3f} cPt={m['coarse_pointing_game']:.0f} "
                        f"mratio={m['mass_in_mask_ratio']:.2f}",
                        end="",
                    )
                if "deletion_auc" in m:
                    print(f" delAUC={m['deletion_auc']:.3f}", end="")
                print()
            except Exception as e:
                import traceback; traceback.print_exc()
                finding_metrics[method] = {"error": str(e)}
                print(f"ERROR: {e}")

        results.append({
            "volume": volume_name,
            "finding_idx": f_idx,
            **finding_metrics,
        })
        torch.cuda.empty_cache()

    return results


def aggregate(per_sample: List[Dict], methods: List[str]) -> Dict:
    keys = ("iou_best", "pointing_game", "mass_in_mask_ratio",
            "coarse_iou_best", "coarse_pointing_game", "deletion_auc")
    summary: Dict[str, Dict] = {}
    for method in methods:
        buckets = {k: [] for k in keys}
        for r in per_sample:
            mm = r.get(method)
            if not isinstance(mm, dict):
                continue
            for k in keys:
                v = mm.get(k)
                if isinstance(v, float) and not math.isnan(v):
                    buckets[k].append(v)

        def stat(xs):
            if not xs:
                return None
            xs = np.array(xs, dtype=np.float64)
            return {
                "n": int(len(xs)),
                "mean": float(xs.mean()),
                "std": float(xs.std(ddof=1)) if len(xs) > 1 else 0.0,
                "median": float(np.median(xs)),
            }

        summary[method] = {k: stat(buckets[k]) for k in keys}
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--max_samples", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ct_volumes_dir", default=None)
    p.add_argument("--methods", nargs="+",
                   default=["attn_raw", "attn_rollout", "ig", "gradcam_vit", "ablation"])
    p.add_argument("--ig_steps", type=int, default=24)
    p.add_argument("--ablation_batch", type=int, default=16,
                   help="Visual-token ablation batch size hint (sequential inside).")
    p.add_argument("--deletion_steps", type=int, default=16)
    args = p.parse_args()

    print("=" * 70)
    print("M3D-LaMed-Phi-3-4B Explainability Suite")
    print("=" * 70)
    print(f"methods = {args.methods}")

    out_dir = OUTPUT_ROOT / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    samples = dataset[args.split][: args.max_samples]
    print(f"processing {len(samples)} samples from '{args.split}'")

    model = M3DLaMed(device=args.device)
    _force_eager_attention(model)
    _freeze_and_checkpoint(model)

    all_records: List[Dict] = []
    for s in samples:
        rs = run_one_volume(
            model, s, args.split, args.methods, out_dir,
            ct_volumes_dir=args.ct_volumes_dir,
            ig_steps=args.ig_steps,
            ablation_batch=args.ablation_batch,
            deletion_steps=args.deletion_steps,
        )
        all_records.extend(rs)

        # Persist incrementally
        with open(out_dir / "metrics.json", "w") as f:
            json.dump({"per_finding": all_records,
                       "summary": aggregate(all_records, args.methods)},
                      f, indent=2)

    summary = aggregate(all_records, args.methods)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"config": vars(args), "summary": summary}, f, indent=2)

    print(f"\nDone. Per-finding: {out_dir / 'metrics.json'}")
    print(f"Summary:        {out_dir / 'summary.json'}\n")
    for method, s in summary.items():
        line = [method]
        for k in ("iou_best", "pointing_game", "mass_in_mask_ratio",
                  "coarse_iou_best", "coarse_pointing_game", "deletion_auc"):
            v = s.get(k)
            if v:
                line.append(f"{k}={v['mean']:.3f}±{v['std']:.3f}(n={v['n']})")
        print("  " + "  ".join(line))


if __name__ == "__main__":
    main()
