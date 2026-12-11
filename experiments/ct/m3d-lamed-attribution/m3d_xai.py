"""
M3D-LaMed XAI pipeline — single-file consolidation.

Five explanation methods. Four share the SAME faithful target — the LLM's
generation log-probability of the finding text:
    score(image) = sum_t log p( finding_t | image, report_prompt )
the fifth (attention rollout) reads the decoder's attention onto the visual
tokens.

Rationale (arXiv:2404.00578): M3D-LaMed's 3D ViT is CLIP-pretrained only at the
GLOBAL [CLS] level and is then unlocked/fine-tuned, so input-space per-patch
cosine vs a text embedding is NOT a faithful grounding signal (it is empirically
anti-localised here). The report is produced AUTOREGRESSIVELY by the Phi-3 LLM
from 256 pooled visual tokens, so "did the model look here when it reported X"
is answered by how much each image region changes the LLM's probability of
writing X. All three methods below target that log-prob (`forward_logprob`).

Methods
-------
    grad_cam
        Backprop the finding log-prob through the LLM and the pooling projector
        to the last 3D ViT block. Standard Grad-CAM: alpha = mean_patch(grad),
        cam = ReLU(sum_c alpha*act). Native grid (8,16,16) -> (32,256,256).

    rise
        Petsiuk-style random keep-masks at the ViT grid (8,16,16), blur
        replacement (in-distribution). Score per mask = finding log-prob.
        Attribution per cell = mean positive drop ( max(0, baseline - masked) )
        over masks that REMOVED that cell. n_masks=512, keep_prob=0.5.

    occlusion
        Slide a 3D blur-replacement block across the input volume; per cell
        record positive log-prob drop ( max(0, baseline - occluded) ).
        Block size (4,32,32) -> 8*8*8 = 512 full LLM forward passes. The most
        direct causal "remove this tissue, does the finding's probability
        fall?" map.

    attention
        Abnar-Zuidema attention rollout over the Phi-3 decoder for one
        teacher-forced forward, read at the finding-token rows / visual-token
        columns. Native grid (4,8,8). Cheap (one forward) and faithful to the
        generative path; complements the causal occlusion map.

    chefer
        Chefer et al. (2021) transformer attribution: per-layer
        E_heads(ReLU(grad * attention)) rolled through the decoder, read at the
        finding rows / visual columns. Native grid (4,8,8). The gradient-weighted
        upgrade over both raw Grad-CAM and raw rollout; one forward + backward.

A cosine `token_cos` map is retained as an OPTIONAL diagnostic only (not in the
default order), to expose the model's native per-patch alignment for comparison.

The native segmentation head ("Track A") is also kept here — it produces a
probability volume per class via the model's [SEG] token, scored against the
same per-class GT cache.

Output layout (per run):
    <out>/scans/<stem>/report.txt
    <out>/scans/<stem>/findings.json                  (Track B only)
    <out>/scans/<stem>/metrics.csv                    rows for THIS scan
    <out>/scans/<stem>/f<idx>_<method>_<class>.png    overlay
    <out>/scans/<stem>/seg_<class>.png                Track A overlay
    <out>/per_class.csv                               flat rows
    <out>/summary.csv                                 per-(class, method) agg

Usage
-----
    # XAI only (default):
    python m3d_xai.py --task xai --out-dir results/xai

    # Native seg only:
    python m3d_xai.py --task seg --out-dir results/seg

    # Both, into separate sub-folders:
    python m3d_xai.py --task both --out-dir results/full

Common flags:
    --max-volumes N          number of scans that must PRODUCE output
    --max-overlay-scans N    PNG overlays for first N produced scans (-1=all, 0=off)
    --methods grad_cam rise occlusion   subset of XAI methods
"""

from __future__ import annotations

import argparse
import csv
import gc
import shutil
import json
import time
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from m3d_model import (
    M3DLaMed,
    PROJ_GRID, VIT_GRID, TARGET_SHAPE, N_VISUAL,
    VIS_POS_START, VIS_POS_END,
)
from m3d_data import (
    CATEGORIES,
    list_test_with_gt, load_perclass_gt, load_and_preprocess,
    parse_report_findings, find_class_keyword_span,
)


# =============================================================================
# Shared helpers
# =============================================================================
def _blur_volume(volume: torch.Tensor, kernel: int = 9) -> torch.Tensor:
    """3D box blur (avg_pool3d w/ reflective pad) — in-distribution occlusion."""
    pad = kernel // 2
    v = F.pad(volume, (pad, pad, pad, pad, pad, pad), mode="replicate")
    return F.avg_pool3d(v, kernel_size=kernel, stride=1, padding=0)


def _upsample_to_input(grid: np.ndarray,
                       target: tuple = TARGET_SHAPE) -> np.ndarray:
    """(d, h, w) -> TARGET_SHAPE via trilinear, min-max to [0, 1]."""
    t = torch.from_numpy(grid.astype(np.float32))[None, None]
    t = F.interpolate(t, size=target, mode="trilinear", align_corners=False)
    arr = t.squeeze().numpy()
    mn, mx = float(arr.min()), float(arr.max())
    return (arr - mn) / (mx - mn + 1e-8)


def _pack(method_name: str, grid: np.ndarray) -> Dict:
    return {
        "method": method_name,
        "native_shape": tuple(grid.shape),
        "grid": grid.astype(np.float32),
        "heatmap": _upsample_to_input(grid),
    }


# =============================================================================
# Cosine-similarity scaffolding (text embedding + projected visual mean)
# =============================================================================
@torch.no_grad()
def _get_finding_text_emb(model: M3DLaMed, label: str) -> torch.Tensor:
    """Mean of LLM-embedding-table rows for the tokens of `label`.

    Returned as float32 on model.device, L2-normalised, shape (1, D_llm).
    This is the canonical "what is the model talking about" target vector,
    matching `_get_finding_embedding` in 5xai.py.
    """
    ids = model.tokenizer(label, return_tensors="pt",
                           add_special_tokens=False).input_ids.to(model.device)
    if ids.numel() == 0:
        raise ValueError(f"Empty tokenization for label {label!r}")
    phi = model._phi_model()
    embed = (phi.get_input_embeddings()
             if hasattr(phi, "get_input_embeddings") else phi.embed_tokens)
    e = embed(ids).float().mean(dim=1)               # (1, D_llm)
    return F.normalize(e, dim=-1)


def _projected_mean(visual: torch.Tensor) -> torch.Tensor:
    """visual: (1, 256, D_llm) [any dtype] -> (1, D_llm) float32 L2-normalised."""
    return F.normalize(visual.float().mean(dim=1), dim=-1)


def _per_token_cos(visual: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    """visual: (1, N, D_llm), text_emb: (1, D_llm) L2-normed.
    Returns per-token cosine similarities of shape (N,) float32."""
    tok = F.normalize(visual.float(), dim=-1)                      # (1, N, D)
    cos = (tok * text_emb.unsqueeze(1)).sum(dim=-1).squeeze(0)     # (N,)
    return cos


def _topk_cos_score(visual: torch.Tensor,
                    text_emb: torch.Tensor,
                    k: int = 8) -> torch.Tensor:
    """Spatial-specific scalar: mean of the k highest per-token cosines.
    Replaces the global `mean(projector)` target so the score reflects the
    most lesion-aligned region, not the global representation."""
    cos = _per_token_cos(visual, text_emb)                         # (N,)
    kk = max(1, min(int(k), cos.numel()))
    vals, _ = cos.topk(kk)
    return vals.mean()


# =============================================================================
# Method 0 — Token-level cosine baseline (no perturbation, no gradient)
# =============================================================================
@torch.no_grad()
def token_cos(model: M3DLaMed,
              image_pt: torch.Tensor,
              finding_label: str) -> Dict:
    """Direct cosine similarity between each projected visual PATCH and the
    finding text embedding, reshaped to VIT_GRID. Uses `encode_images_fine`
    (un-pooled 2048 patches at (8,16,16)) instead of the pooled 256 tokens at
    (4,8,8), so the native grounding map is 8x finer. This is the model's
    native spatial alignment map — if THIS isn't localised, no perturbation
    method will save you, because the representation itself isn't grounding
    the pathology."""
    text_emb = _get_finding_text_emb(model, finding_label)
    image_dev = image_pt.to(model.device, dtype=model.dtype)
    visual = model.encode_images_fine(image_dev)                   # (1, N_VIT, D_llm)
    cos = _per_token_cos(visual, text_emb)                         # (N,)
    cos = torch.relu(cos).cpu().numpy()
    N = cos.size
    expected = VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2]
    if N == expected:
        grid = cos.reshape(VIT_GRID)
    elif N == expected + 1:
        grid = cos[1:].reshape(VIT_GRID)
    else:
        raise RuntimeError(f"token_cos: got {N} visual patches, "
                           f"expected {expected} or {expected+1}")
    del visual, image_dev
    torch.cuda.empty_cache()
    return _pack("token_cos", grid.astype(np.float32))


# =============================================================================
# Faithful target: log p(finding | image, prompt)
# =============================================================================
# M3D-LaMed is NOT a per-patch contrastive model. Its 3D ViT is CLIP-pretrained
# only at the GLOBAL [CLS] level and is then unlocked/fine-tuned for the LLM
# tasks; the report is produced AUTOREGRESSIVELY by the Phi-3 LLM from the 256
# pooled visual tokens (arXiv:2404.00578, Sec. 4.1-4.3). Therefore the faithful
# "did the model look here when it reported this finding" signal is the LLM's
# own generation log-probability of the finding text, NOT an input-space cosine
# between patch embeddings and a text embedding. All three methods below target
# that log-prob via `model.forward_logprob` (teacher-forced).
#
# This question must match M3DLaMed.generate_report so the prompt context and
# visual-token treatment mirror how the report was actually generated.
REPORT_QUESTION = ("Can you provide a detailed radiology report describing the "
                   "findings in this chest CT volume?")


def _finding_logprob(model: M3DLaMed,
                     target_text: str,
                     *,
                     image_pt: Optional[torch.Tensor] = None,
                     visual: Optional[torch.Tensor] = None,
                     no_grad: bool = True):
    """sum_t log p(finding_t | image, prompt) under teacher forcing.

    Pass `image_pt` (the perturbation methods re-encode the perturbed volume)
    or a precomputed `visual` override (Grad-CAM, to keep the ViT graph alive).
    Returns the raw ForwardOut so callers read `.logp_target` (with grad when
    `no_grad=False`).
    """
    return model.forward_logprob(
        image_pt=image_pt,
        target_text=target_text,
        question=REPORT_QUESTION,
        visual_tokens_override=visual,
        no_grad=no_grad,
    )


# =============================================================================
# Method 1 — Grad-CAM on the last 3D ViT block, finding log-prob target
# =============================================================================
def grad_cam(model: M3DLaMed,
             image_pt: torch.Tensor,
             finding_label: str) -> Dict:
    """Grad-CAM on the last 3D ViT block, targeting the finding's GENERATION
    log-probability.

    Gradient path: log p(finding) -> Phi-3 LLM -> 256 pooled visual tokens ->
    spatial-pooling projector (avg_pool3d is differentiable) -> 2048 ViT
    patches at VIT_GRID (8,16,16). The CAM therefore highlights the ViT patches
    whose features most increase the probability the model assigns to actually
    writing this finding in the report — i.e. where it "looked" to say it.
    The pooled 256 tokens (not the un-pooled ones) feed the LLM, exactly as in
    real generation; only the *attribution* is read at the finer 2048-patch
    grid through the pooling layer.
    """
    image_dev = image_pt.to(model.device, dtype=model.dtype)
    vit = model.vit()
    last_block = vit.blocks[-1]

    feats: Dict[str, torch.Tensor] = {}

    def fwd_hook(_m, _i, output):
        # Fresh leaf at this block so autograd.grad terminates here; returning
        # it rewires the downstream graph (norm -> projector -> LLM).
        new = output.detach().clone().requires_grad_(True)
        feats["act"] = new
        return new

    h = last_block.register_forward_hook(fwd_hook)
    act = grad_act = visual = out = score = None
    try:
        with torch.enable_grad():
            visual = model.encode_images(image_dev)        # pooled 256 tokens; fires hook
            act = feats["act"]
            out = _finding_logprob(model, finding_label,
                                   visual=visual, no_grad=False)
            score = out.logp_target                        # scalar log-prob, grad-enabled
            grad_act = torch.autograd.grad(
                score, act, retain_graph=False, allow_unused=True)[0]
    finally:
        h.remove()
        feats.clear()
        # Free the autograd graph held by these references promptly, even on
        # error, so a failed finding cannot accumulate GPU memory.
        del visual, out, score

    if grad_act is None:
        grad_act = torch.zeros_like(act)

    P = VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2]
    # M3D's 3D ViT prepends a CLS token (classification=True): output is P+1.
    if act.shape[1] == P + 1:
        act_p, g_p = act[:, 1:, :].detach(), grad_act[:, 1:, :].detach()
    else:
        act_p, g_p = act.detach(), grad_act.detach()
    alpha = g_p.mean(dim=1, keepdim=True)                  # (1, 1, C) channel weights
    cam = (alpha * act_p).sum(dim=-1).squeeze(0)           # (P,)
    cam = torch.relu(cam).float().cpu().numpy().reshape(VIT_GRID)
    del act, grad_act, act_p, g_p, alpha, image_dev
    torch.cuda.empty_cache()
    return _pack("grad_cam", cam)


# =============================================================================
# Method 2 — 3D-RISE with finding log-prob score
# =============================================================================
@torch.no_grad()
def rise(model: M3DLaMed,
         image_pt: torch.Tensor,
         finding_label: str,
         n_masks: int = 1500,
         mask_grid: tuple = (8, 8, 8),
         keep_prob: float = 0.5,
         seed: int = 0) -> Dict:
    """Petsiuk-style 3D-RISE targeting the finding GENERATION log-prob.

    Random keep-masks, blur replacement (in-distribution), score =
    log p(finding | masked volume). Attribution per cell = mean positive
    log-prob drop over the masks that REMOVED that cell.

    Sizing for THIS use case (verified against the data pipeline):
      * mask_grid=(8,8,8): depth 8 matches the ViT's depth resolution (patch
        depth 4 over 32 slices); in-plane is deliberately COARSER than the ViT
        16x16 grid. Per-cell sample count is N*(1-keep)=750 regardless of grid
        size (each cell is kept/removed independently), so a finer grid is not
        under-sampled -- but a finer cell has a tiny marginal effect that is
        swamped by the ~50%% of other removed cells, killing per-cell SNR. A
        coarser in-plane cell has a detectable marginal effect. Resolution is
        recovered by the random-sub-cell-shift trilinear upsampling, which
        turns the coarse grid into smooth continuous masks. This is exactly the
        canonical RISE recipe (coarse grid + smooth upsample), not a hack.
      * n_masks=1500, keep_prob=0.5: 750 removal samples/cell -- a stable mean.
        NOTE: finer grids (12x12), lower removal (0.3), and higher N (4000) were
        each tried to "sharpen" this map; every variant either biased diffuse
        findings (a whole-lobe opacity stops perturbing) or merely revealed that
        the run5 AUC was partly under-sampling noise (more masks -> a more
        faithful but slightly LOWER score). There is no free lunch here, so the
        canonical settings are kept.
      Each evaluation is a full LLM forward, so this is the dominant cost
      (~0.14 s/mask here => ~3.5 min/finding).
    """
    D, H, W = TARGET_SHAPE
    md, mh, mw = mask_grid
    image_dev = image_pt.to(model.device, dtype=model.dtype)
    blurred = _blur_volume(image_dev, kernel=9)

    baseline = float(_finding_logprob(
        model, finding_label, image_pt=image_dev).logp_target.item())

    cell_d, cell_h, cell_w = D // md, H // mh, W // mw
    acc = np.zeros(mask_grid, dtype=np.float64)
    weight = np.zeros(mask_grid, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for k in range(n_masks):
        m_lo = (rng.random(mask_grid) < keep_prob).astype(np.float32)
        m_lo_t = torch.from_numpy(m_lo).to(model.device).float()[None, None]
        # Random sub-cell shift -> smooth mask boundaries (standard RISE trick).
        big = F.interpolate(m_lo_t,
                            size=(D + cell_d, H + cell_h, W + cell_w),
                            mode="trilinear", align_corners=False)
        sd = int(rng.integers(0, cell_d + 1))
        sh = int(rng.integers(0, cell_h + 1))
        sw = int(rng.integers(0, cell_w + 1))
        m_up = big[:, :, sd:sd + D, sh:sh + H, sw:sw + W].to(model.dtype)

        pert = image_dev * m_up + blurred * (1.0 - m_up)
        lp = float(_finding_logprob(
            model, finding_label, image_pt=pert).logp_target.item())
        drop = max(0.0, baseline - lp)
        removed = 1.0 - m_lo
        acc += drop * removed
        weight += removed
        del pert, m_up, big, m_lo_t
        if (k + 1) % 16 == 0:
            torch.cuda.empty_cache()

    grid = acc / np.maximum(weight, 1e-6)
    del image_dev, blurred
    torch.cuda.empty_cache()
    return _pack("rise", grid.astype(np.float32))


# =============================================================================
# Method 3 — Counterfactual voxel-block occlusion, finding log-prob drop
# =============================================================================
@torch.no_grad()
def occlusion(model: M3DLaMed,
              image_pt: torch.Tensor,
              finding_label: str,
              coarse_block: tuple = (4, 32, 32),
              fine_block: tuple = (4, 16, 16),
              refine_frac: float = 0.25,
              refine_min: int = 24) -> Dict:
    """Coarse-to-fine counterfactual occlusion on the finding GENERATION log-prob.

    Slide a 3D blur-replacement block over the input; per cell record
    max(0, baseline_logp - occluded_logp). The most direct answer to the use
    case: "if this tissue volume is removed, does the model's probability of
    writing this finding drop?" -- a causal relevance map.

    WHY COARSE-TO-FINE (faithful sharpening, no anatomical prior):
      A flat full-grid sweep spends equal effort on every patch, so 95%% of the
      2048 forwards probe tissue the model does not react to -- that off-lesion
      noise is what makes the run5 map look speckled/blurry. Here we let the
      MODEL pick where to look:
        1. Coarse pass on a (8,8,8)=512-block grid (coarse_block=(4,32,32)).
        2. Keep the blocks with the largest log-prob drop (the regions the model
           itself is sensitive to) -- top `refine_frac` (>= `refine_min`).
        3. Refine ONLY those regions at the fine (8,16,16) ViT-patch grid.
      The coarse drops are inherited as the prior for every fine cell, then
      overwritten where we actually refine. Result: a sharper, cleaner map that
      concentrates resolution on the causally-relevant region, at a FRACTION of
      the forwards (~512 + ~few hundred vs a flat 2048). Nothing anatomical is
      injected -- the refinement region is chosen purely from the model's own
      causal response, so the method stays faithful.

    Grid sizing (verified against the data pipeline):
      * fine_block=(4,16,16) -> native grid (8,16,16)=2048, i.e. ONE 3D ViT
        patch per cell (patch = 4x16x16 input voxels) -- the finest causally-
        meaningful unit and the same grid as grad_cam. In-plane ~22 mm.
      * coarse_block=(4,32,32) -> (8,8,8)=512 blocks; each coarse block is a
        2x2 group of fine cells in-plane (depth shared), so refinement simply
        splits a flagged coarse block into its 4 fine sub-cells.
    """
    D, H, W = TARGET_SHAPE
    cbd, cbh, cbw = coarse_block
    fbd, fbh, fbw = fine_block
    for nm, bs in (("coarse_block", coarse_block), ("fine_block", fine_block)):
        assert D % bs[0] == 0 and H % bs[1] == 0 and W % bs[2] == 0, \
            f"{nm} {bs} must evenly divide input {TARGET_SHAPE}"
    assert cbd % fbd == 0 and cbh % fbh == 0 and cbw % fbw == 0, \
        f"coarse_block {coarse_block} must be a multiple of fine_block {fine_block}"

    cnd, cnh, cnw = D // cbd, H // cbh, W // cbw     # coarse grid
    fnd, fnh, fnw = D // fbd, H // fbh, W // fbw     # fine grid
    rd, rh, rw = cbd // fbd, cbh // fbh, cbw // fbw  # fine cells per coarse block

    image_dev = image_pt.to(model.device, dtype=model.dtype)
    blurred = _blur_volume(image_dev, kernel=9)

    baseline = float(_finding_logprob(
        model, finding_label, image_pt=image_dev).logp_target.item())

    pert = image_dev.clone()

    def _drop(zs, ys, xs, bd, bh, bw):
        pert.copy_(image_dev)
        pert[:, :, zs:zs + bd, ys:ys + bh, xs:xs + bw] = \
            blurred[:, :, zs:zs + bd, ys:ys + bh, xs:xs + bw]
        lp = float(_finding_logprob(
            model, finding_label, image_pt=pert).logp_target.item())
        return max(0.0, baseline - lp)

    # ---- Pass 1: coarse sweep (512 forwards) ----------------------------
    coarse = np.zeros((cnd, cnh, cnw), dtype=np.float32)
    step = 0
    for di in range(cnd):
        for hi in range(cnh):
            for wi in range(cnw):
                coarse[di, hi, wi] = _drop(
                    di * cbd, hi * cbh, wi * cbw, cbd, cbh, cbw)
                step += 1
                if (step % 16) == 0:
                    torch.cuda.empty_cache()

    # Seed the fine grid with the coarse prior (each fine cell inherits its
    # parent coarse block's drop), then overwrite refined regions below.
    grid = np.kron(coarse, np.ones((rd, rh, rw), dtype=np.float32))

    # ---- Pass 2: refine the model's most-reactive coarse blocks ---------
    flat = coarse.reshape(-1)
    n_ref = max(int(refine_min), int(np.ceil(refine_frac * flat.size)))
    n_ref = min(n_ref, int((flat > 0).sum()))        # never refine dead blocks
    if n_ref > 0:
        order = np.argsort(flat)[::-1][:n_ref]
        for idx in order:
            ci, cj, ck = np.unravel_index(int(idx), coarse.shape)
            for si in range(rd):
                for sj in range(rh):
                    for sk in range(rw):
                        fi, fj, fk = (ci * rd + si, cj * rh + sj, ck * rw + sk)
                        grid[fi, fj, fk] = _drop(
                            fi * fbd, fj * fbh, fk * fbw, fbd, fbh, fbw)
                        step += 1
                        if (step % 16) == 0:
                            torch.cuda.empty_cache()

    del pert, image_dev, blurred
    torch.cuda.empty_cache()
    return _pack("occlusion", grid)



# =============================================================================
# Method 4 — Attention rollout from finding tokens to visual tokens
# =============================================================================
@torch.no_grad()
def attention_rollout(model: M3DLaMed,
                      image_pt: torch.Tensor,
                      finding_label: str) -> Dict:
    """Abnar-Zuidema attention rollout, read at the finding tokens.

    A single teacher-forced forward (`want_attentions=True`) over the real
    report prompt gives the Phi-3 decoder's per-layer attention. We average
    heads, add the residual identity, row-normalise, and multiply the layers
    together (rollout) to get effective token->token influence that accounts
    for indirect paths through intermediate text tokens. We then read the rows
    of the FINDING tokens and the columns of the 256 VISUAL tokens: how much
    the model's writing of this finding attends (directly + indirectly) to
    each visual token. Native grid is PROJ_GRID (4,8,8) — the genuine
    resolution the LLM operates at, since it only ever sees the 256 pooled
    tokens. Cheap (one forward) and faithful to the generative path; a strong
    complement to the causal occlusion map.
    """
    image_dev = image_pt.to(model.device, dtype=model.dtype)
    out = model.forward_logprob(
        image_pt=image_dev,
        target_text=finding_label,
        question=REPORT_QUESTION,
        want_attentions=True,
        no_grad=True,
    )
    attns = out.attentions
    if not attns:
        raise RuntimeError("attention_rollout: model returned no attentions "
                           "(needs eager attention + output_attentions)")
    s, e = out.target_slice                         # absolute finding-token slice
    S = attns[0].shape[-1]
    eye = torch.eye(S, device=attns[0].device, dtype=torch.float32)
    roll = eye
    for a in attns:
        am = a[0].float().mean(0)                    # (S, S) head-averaged
        am = am + eye                               # residual connection
        am = am / am.sum(dim=-1, keepdim=True)       # row-renormalise
        roll = am @ roll                            # compose layers
    # rows = finding tokens, cols = visual tokens
    rel = roll[s:e, VIS_POS_START:VIS_POS_END].mean(dim=0)   # (256,)
    grid = rel.float().cpu().numpy().reshape(PROJ_GRID).astype(np.float32)
    del attns, roll, eye, rel, out, image_dev
    torch.cuda.empty_cache()
    return _pack("attention_rollout", grid)


# =============================================================================
# Method 5 — Chefer transformer attribution (attention x gradient relevance)
# =============================================================================
def chefer(model: M3DLaMed,
           image_pt: torch.Tensor,
           finding_label: str) -> Dict:
    """Chefer et al. (ICCV 2021) "Transformer Interpretability Beyond Attention
    Visualization", applied to the Phi-3 decoder, targeting the finding
    GENERATION log-prob.

    This is the principled upgrade over BOTH raw Grad-CAM and raw attention
    rollout. Plain rollout multiplies attention maps but ignores whether each
    attention edge actually HELPS the target; Grad-CAM uses gradients but throws
    away the attention structure. Chefer fuses them: for every decoder layer it
    weights the attention map A by its gradient wrt the finding log-prob, keeps
    only the positive (helpful) contribution, averages over heads, and rolls the
    per-layer relevance through the network:

        A_bar_l = E_heads( ReLU( dlogp/dA_l * A_l ) )         # (S, S)
        R       = R + A_bar_l @ R       (R initialised to I)  # rollout

    We then read the FINDING-token rows and the 256 VISUAL-token columns of R:
    how much writing this finding causally depends (directly + indirectly) on
    each visual token. Native grid PROJ_GRID (4,8,8) — the resolution the LLM
    actually operates at. One forward + one backward; far cheaper than the
    perturbation methods and usually the best gradient-based localiser.
    """
    image_dev = image_pt.to(model.device, dtype=model.dtype)
    # attr_leaf_inputs makes inputs_embeds a grad-requiring leaf so every
    # per-layer attention map is on the autograd graph (independent of whether
    # the model params are frozen).
    out = model.forward_logprob(
        image_pt=image_dev,
        target_text=finding_label,
        question=REPORT_QUESTION,
        want_attentions=True,
        attr_leaf_inputs=True,
    )
    attns = out.attentions
    if not attns:
        raise RuntimeError("chefer: model returned no attentions "
                           "(needs eager attention + output_attentions)")
    grads = torch.autograd.grad(out.logp_target, attns, allow_unused=True)

    s, e = out.target_slice
    S = attns[0].shape[-1]
    device = attns[0].device
    eye = torch.eye(S, device=device, dtype=torch.float32)
    R = eye.clone()
    for a, g in zip(attns, grads):
        if g is None:
            continue
        am = a[0].detach().float()                   # (heads, S, S) attention
        gm = g[0].detach().float()                   # (heads, S, S) gradient
        cam = torch.relu(gm * am).mean(0)            # E_h( (grad*A)+ )  (S, S)
        R = R + cam @ R                              # rollout with residual
        del am, gm, cam
    rel = R[s:e, VIS_POS_START:VIS_POS_END].mean(dim=0)     # (256,)
    grid = rel.detach().float().cpu().numpy().reshape(PROJ_GRID).astype(np.float32)
    del attns, grads, R, eye, rel, out, image_dev
    torch.cuda.empty_cache()
    return _pack("chefer", grid)


# =============================================================================
# Method registry
# =============================================================================
XAI_METHODS = {
    "grad_cam":     grad_cam,            # gradient of finding log-prob -> ViT
    "chefer":       chefer,              # attention x gradient relevance (LLM)
    "rise":         rise,                # stochastic causal (log-prob drop)
    "occlusion":    occlusion,           # exhaustive causal (log-prob drop)
    "attention":    attention_rollout,   # decoder attention finding -> visual
    "token_cos":    token_cos,           # optional cosine diagnostic (not faithful)
}
DEFAULT_XAI_ORDER = ["grad_cam", "chefer", "rise", "occlusion"]


# =============================================================================
# Metrics
# =============================================================================
def _align(heat_dhw: np.ndarray, target: Tuple[int, int, int]) -> np.ndarray:
    """(D,H,W) -> target via trilinear, min-max to [0, 1]."""
    t = torch.from_numpy(heat_dhw.astype(np.float32))[None, None]
    t = F.interpolate(t, size=target, mode="trilinear", align_corners=False)
    arr = t.squeeze().numpy()
    mn, mx = float(arr.min()), float(arr.max())
    return (arr - mn) / (mx - mn + 1e-8)


def _voxel_auc(heat: np.ndarray, mask: np.ndarray) -> float:
    s = int(mask.sum())
    if s == 0 or s == mask.size:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(mask.flatten().astype(np.uint8),
                                    heat.flatten().astype(np.float32)))
    except Exception:
        return float("nan")


def _pointing_game(heat: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    idx = np.unravel_index(int(heat.argmax()), heat.shape)
    return float(mask[idx] > 0)


def _iou_best(heat: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    if mask.sum() == 0:
        return float("nan"), float("nan")
    m = mask.astype(np.uint8)
    best_iou, best_t = 0.0, 0.0
    for t in np.linspace(0.05, 0.95, 19):
        pred = (heat >= t).astype(np.uint8)
        union = float((pred | m).sum())
        if union == 0:
            continue
        iou = float((pred & m).sum()) / union
        if iou > best_iou:
            best_iou, best_t = iou, float(t)
    return best_iou, best_t


def _dice_best(heat: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    if mask.sum() == 0:
        return float("nan"), float("nan")
    m = mask.astype(np.uint8)
    best_d, best_t = 0.0, 0.0
    for t in np.linspace(0.05, 0.95, 19):
        pred = (heat >= t).astype(np.uint8)
        denom = float(pred.sum() + m.sum())
        if denom <= 0:
            continue
        d = 2.0 * float((pred & m).sum()) / denom
        if d > best_d:
            best_d, best_t = d, float(t)
    return best_d, best_t


def _mass_in_gt(heat: np.ndarray, mask: np.ndarray) -> float:
    total = float(heat.sum())
    if total <= 0 or mask.sum() == 0:
        return float("nan")
    return float(heat[mask > 0].sum()) / total


def _topk_in_gt(heat: np.ndarray, mask: np.ndarray, k_frac: float = 0.05) -> float:
    if mask.sum() == 0 or heat.size == 0:
        return float("nan")
    flat = heat.flatten()
    k = max(1, int(flat.size * k_frac))
    thr = np.partition(flat, -k)[-k]
    top = heat >= thr
    return float(int((top & (mask > 0)).sum())) / float(top.sum())


def _argmax_dist(heat: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    am = np.array(np.unravel_index(int(heat.argmax()), heat.shape))
    gt_idx = np.argwhere(mask > 0)
    if gt_idx.size == 0:
        return float("nan")
    diff = gt_idx - am[None, :]
    return float(np.sqrt((diff * diff).sum(axis=1)).min())


def _rank_acc(heat: np.ndarray, mask: np.ndarray) -> float:
    """Relevance Rank Accuracy (Arras et al. 2022, CLEVR-XAI).

    Take the K highest-attribution voxels, where K = number of GT voxels, and
    report the fraction that fall inside GT. Threshold-free and size-matched
    (unlike top-5% mass), so it is comparable across findings of different
    sizes. Range [0, 1]; 1.0 = the K most-relevant voxels are exactly on the
    pathology. A graded localization score — a stronger signal than the binary
    pointing game on small single-scan GTs.
    """
    k = int(mask.sum())
    if k == 0 or heat.size == 0:
        return float("nan")
    k = min(k, heat.size)
    flat = heat.reshape(-1)
    top_idx = np.argpartition(flat, -k)[-k:]
    sel = np.zeros(flat.size, dtype=bool)
    sel[top_idx] = True
    sel = sel.reshape(heat.shape)
    return float(int((sel & (mask > 0)).sum())) / float(k)


def all_metrics(heat_at_gt: np.ndarray, mask: np.ndarray) -> dict:
    """Compute the metric bundle. `heat_at_gt` must be in `mask`'s shape."""
    iou, t_iou = _iou_best(heat_at_gt, mask)
    dice, t_dice = _dice_best(heat_at_gt, mask)
    return {
        "voxel_auc":         _voxel_auc(heat_at_gt, mask),
        "pointing_game":     _pointing_game(heat_at_gt, mask),
        "iou_best":          iou,    "iou_best_t":    t_iou,
        "dice_best":         dice,   "dice_best_t":   t_dice,
        "mass_in_gt":        _mass_in_gt(heat_at_gt, mask),
        "topk_mass_in_gt":   _topk_in_gt(heat_at_gt, mask),
        "rank_acc":          _rank_acc(heat_at_gt, mask),
        "argmax_dist_to_gt": _argmax_dist(heat_at_gt, mask),
    }


# =============================================================================
# Overlay rendering (CT + GT + heatmap montage)
# =============================================================================
def _ct_display_range(volume_hwd: np.ndarray,
                      lo_pct: float = 1.0, hi_pct: float = 99.0
                      ) -> Tuple[float, float]:
    flat = volume_hwd.reshape(-1)
    if flat.size > 4_000_000:
        flat = flat[:: flat.size // 4_000_000]
    lo, hi = np.percentile(flat.astype(np.float32), [lo_pct, hi_pct])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return float(lo), float(hi)


def _ct_to_display(slice2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    s = np.clip(slice2d.astype(np.float32), lo, hi)
    return (s - lo) / (hi - lo + 1e-8)


def _pick_slices(mask_dhw: Optional[np.ndarray], heat_dhw: np.ndarray,
                 max_slices: int) -> np.ndarray:
    D = heat_dhw.shape[0]
    if mask_dhw is not None and mask_dhw.any():
        z_nz = np.where(mask_dhw.sum(axis=(1, 2)) > 0)[0]
        if len(z_nz) <= max_slices:
            return z_nz.astype(int)
        idx = np.linspace(0, len(z_nz) - 1, max_slices).round().astype(int)
        return z_nz[idx].astype(int)
    mass = heat_dhw.sum(axis=(1, 2))
    if mass.max() <= 0:
        return np.linspace(D * 0.2, D * 0.8, max_slices).astype(int)
    order = np.argsort(-mass)
    return np.sort(order[:max_slices]).astype(int)


def _heatmap_rgba(sal2d: np.ndarray, cmap_name: str = "turbo",
                  alpha_gamma: float = 1.6, floor_alpha: float = 0.0
                  ) -> np.ndarray:
    """Soft per-pixel alpha — low-saliency pixels become nearly transparent
    instead of being hard-thresholded. Required for heavy-tailed methods."""
    import matplotlib
    sal = np.clip(np.asarray(sal2d, dtype=np.float32), 0.0, 1.0)
    rgba = matplotlib.colormaps[cmap_name](sal)
    alpha = np.power(sal, float(alpha_gamma))
    alpha = np.where(sal > 1e-3, np.maximum(alpha, floor_alpha), 0.0)
    rgba[..., 3] = alpha.astype(np.float32)
    return rgba


def render_overlay_png(volume_hwd: np.ndarray,
                       heatmap_dhw: np.ndarray,
                       mask_dhw: Optional[np.ndarray],
                       path: Path,
                       title: str = "",
                       max_slices: int = 8,
                       heat_lo_pct: float = 60.0,
                       heat_hi_pct: float = 99.7,
                       cmap_name: str = "turbo") -> None:
    """3-row axial montage: raw CT (+GT contour), CT+GT fill, CT+heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    H, W, D_src = volume_hwd.shape

    # Resample heatmap to CT grid.
    D_h, H_h, W_h = heatmap_dhw.shape
    if (D_h, H_h, W_h) != (D_src, H, W):
        t = torch.from_numpy(heatmap_dhw.astype(np.float32))[None, None]
        t = F.interpolate(t, size=(D_src, H, W),
                          mode="trilinear", align_corners=False)
        heat = t.squeeze().numpy()
    else:
        heat = heatmap_dhw.astype(np.float32)
    flat = heat.reshape(-1)
    if flat.size > 4_000_000:
        flat = flat[:: flat.size // 4_000_000]
    h_lo, h_hi = np.percentile(flat.astype(np.float32),
                                [heat_lo_pct, heat_hi_pct])
    heat = (np.clip((heat - h_lo) / (h_hi - h_lo + 1e-8), 0.0, 1.0)
            if h_hi - h_lo > 1e-8 else np.zeros_like(heat))

    if mask_dhw is not None:
        Dm, Hm, Wm = mask_dhw.shape
        if (Dm, Hm, Wm) != (D_src, H, W):
            m_t = torch.from_numpy(mask_dhw.astype(np.float32))[None, None]
            m_t = F.interpolate(m_t, size=(D_src, H, W),
                                mode="nearest").squeeze().numpy()
            m_full = (m_t > 0.5).astype(np.uint8)
        else:
            m_full = (mask_dhw > 0.5).astype(np.uint8)
    else:
        m_full = None

    picks = _pick_slices(m_full, heat, max_slices)
    n = len(picks) if len(picks) else 1
    if not len(picks):
        picks = np.array([D_src // 2], dtype=int)

    ct_lo, ct_hi = _ct_display_range(volume_hwd)
    fig, axes = plt.subplots(3, n, figsize=(2.6 * n, 7.4), squeeze=False)
    if m_full is not None:
        red_base = np.zeros((H, W, 4), dtype=np.float32); red_base[..., 0] = 1.0

    for i, z in enumerate(picks):
        ct_disp = _ct_to_display(volume_hwd[:, :, int(z)], ct_lo, ct_hi)
        h_slice = heat[int(z)]
        m_slice = m_full[int(z)] if m_full is not None else None

        ax = axes[0, i]
        ax.imshow(ct_disp, cmap="gray", vmin=0.0, vmax=1.0,
                  interpolation="nearest")
        if m_slice is not None and m_slice.any():
            ax.contour(m_slice, levels=[0.5], colors=["lime"], linewidths=1.2)
        ax.set_title(f"z={int(z)}   GT px: "
                     f"{int(m_slice.sum()) if m_slice is not None else 0}",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[1, i]
        ax.imshow(ct_disp, cmap="gray", vmin=0.0, vmax=1.0,
                  interpolation="nearest")
        if m_slice is not None and m_slice.any():
            rgba = red_base.copy()
            rgba[..., 3] = m_slice.astype(np.float32) * 0.45
            ax.imshow(rgba, interpolation="nearest")
            ax.contour(m_slice, levels=[0.5], colors=["red"], linewidths=1.0)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("CT + GT", fontsize=9)

        ax = axes[2, i]
        ax.imshow(ct_disp, cmap="gray", vmin=0.0, vmax=1.0,
                  interpolation="nearest")
        ax.imshow(_heatmap_rgba(h_slice, cmap_name=cmap_name),
                  interpolation="bilinear")
        if m_slice is not None and m_slice.any():
            ax.contour(m_slice, levels=[0.5], colors=["lime"], linewidths=1.0)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("CT + heatmap", fontsize=9)

    sm = plt.cm.ScalarMappable(cmap=cmap_name,
                               norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[2, :].tolist(), shrink=0.85,
                        location="right", pad=0.015)
    cbar.set_label("heatmap (norm)", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 0.96, 0.96))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Drivers — Track A (segmentation) and Track B (XAI)
# =============================================================================
_XAI_FIELDS = ["finding_idx", "finding_text", "target_source",
               "class_idx", "class_name", "method",
               "voxel_auc", "pointing_game", "rank_acc",
               "iou_best", "dice_best",
               "mass_in_gt", "topk_mass_in_gt", "argmax_dist_to_gt",
               "n_gt_voxels", "seconds"]

_SEG_FIELDS = ["class_idx", "class_name",
               "voxel_auc", "pointing_game", "iou_best", "dice_best",
               "n_gt_voxels", "seg_max_prob", "seconds"]


def _load_names(args) -> list:
    if args.volumes_file and args.volumes_file.exists():
        names = [ln.strip() for ln in args.volumes_file.read_text().splitlines()
                 if ln.strip()]
    else:
        names = list_test_with_gt(max_n=None)
    # NOTE: max_volumes is NOT applied here. It is the number of scans that must
    # actually PRODUCE output (a GT class matched by a generated finding); the
    # driver keeps scanning this candidate list until that many succeed.
    return names


def _log_factory(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")
    return log


def run_xai(model: M3DLaMed, args, out_dir: Path, methods: list) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scans").mkdir(exist_ok=True)
    log = _log_factory(out_dir / "run.log")
    log(f"[xai] methods: {methods}")
    names = _load_names(args)
    target = args.max_volumes if args.max_volumes else len(names)
    log(f"[xai] scanning up to {len(names)} candidate volumes for "
        f"{target} with matched output")

    rows_path = out_dir / "per_class.csv"
    csv_fields = ["scan"] + _XAI_FIELDS
    existed = rows_path.exists()
    fcsv = open(rows_path, "a" if existed else "w", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=csv_fields)
    if not existed:
        writer.writeheader(); fcsv.flush()

    try:
        produced = 0
        for vi, name in enumerate(names):
            if produced >= target:
                break
            stem = Path(name).stem
            scan_dir = out_dir / "scans" / stem
            scan_csv = scan_dir / "metrics.csv"
            if scan_csv.exists():
                log(f"[xai] [{vi+1}/{len(names)}] {name}: SKIP (already done)")
                produced += 1            # has output from a prior run
                continue
            scan_dir.mkdir(parents=True, exist_ok=True)
            try:
                gt = load_perclass_gt(name)
                if gt is None:
                    log(f"[xai] [{vi+1}/{len(names)}] {name}: SKIP (no GT)")
                    shutil.rmtree(scan_dir, ignore_errors=True)
                    continue
                gt_mask, gt_present = gt
                image_pt, raw_hwd = load_and_preprocess(name)
                log(f"[xai] [{vi+1}/{len(names)}] {name}")

                report = model.generate_report(image_pt, do_sample=False,
                                                max_new_tokens=256)
                (scan_dir / "report.txt").write_text(report)
                findings = parse_report_findings(report)
                if args.max_findings_per_scan:
                    findings = findings[: args.max_findings_per_scan]
                (scan_dir / "findings.json").write_text(
                    json.dumps(findings, indent=2))
                log(f"          report: {len(report)} chars, "
                    f"{len(findings)} parsed findings")

                want_overlay = (args.max_overlay_scans < 0
                                or produced < args.max_overlay_scans)

                n_rows = 0
                with open(scan_csv, "w", newline="") as fscan:
                    scan_writer = csv.DictWriter(fscan, fieldnames=_XAI_FIELDS)
                    scan_writer.writeheader()
                    # Drive by GT-present classes; require a generated finding
                    # sentence that mentions the class. SKIP if none — class-
                    # name fallbacks degenerate into a generic XAI target and
                    # bias the metrics.
                    for ci in [i for i in range(len(CATEGORIES)) if gt_present[i]]:
                        matched_fi, matched_text = -1, None
                        for fi, f in enumerate(findings):
                            if ci in f["classes"]:
                                matched_fi, matched_text = fi, f["text"]
                                break
                        if matched_text is None:
                            log(f"          skip {CATEGORIES[ci]}: "
                                f"GT present but no finding sentence mentions it")
                            continue
                        kw = find_class_keyword_span(matched_text, ci)
                        if kw is not None:
                            target_text = matched_text[kw[0]:kw[1]]
                            target_source = "span"
                        else:
                            target_text = matched_text
                            target_source = "sentence"
                        fi_for_row = matched_fi
                        text_for_row = matched_text

                        gt_bin = (gt_mask[ci] > 0.5).astype(np.uint8)
                        safe_cn = (CATEGORIES[ci]
                                   .replace(' ', '_').replace('/', '_'))
                        fi_tag = f"{fi_for_row:02d}"

                        for m_name in methods:
                            try:
                                t1 = time.time()
                                res = XAI_METHODS[m_name](
                                    model, image_pt, target_text)
                                dt = time.time() - t1
                                heat_at_gt = _align(res["heatmap"], gt_bin.shape)
                                metrics = all_metrics(heat_at_gt, gt_bin)
                                metrics["seconds"] = dt
                                metrics["n_gt_voxels"] = int(gt_bin.sum())
                                row = {
                                    "finding_idx":   fi_for_row,
                                    "finding_text":  text_for_row[:200],
                                    "target_source": target_source,
                                    "class_idx": ci,
                                    "class_name": CATEGORIES[ci],
                                    "method": m_name,
                                    "voxel_auc":      metrics["voxel_auc"],
                                    "pointing_game":  metrics["pointing_game"],
                                    "rank_acc":       metrics["rank_acc"],
                                    "iou_best":       metrics["iou_best"],
                                    "dice_best":      metrics["dice_best"],
                                    "mass_in_gt":     metrics["mass_in_gt"],
                                    "topk_mass_in_gt":   metrics["topk_mass_in_gt"],
                                    "argmax_dist_to_gt": metrics["argmax_dist_to_gt"],
                                    "n_gt_voxels":    metrics["n_gt_voxels"],
                                    "seconds":        metrics["seconds"],
                                }
                                scan_writer.writerow(row); fscan.flush()
                                writer.writerow({"scan": name, **row})
                                fcsv.flush()
                                n_rows += 1
                                if want_overlay:
                                    try:
                                        render_overlay_png(
                                            raw_hwd, res["heatmap"], gt_bin,
                                            scan_dir
                                            / f"f{fi_tag}_{m_name}_{safe_cn}.png",
                                            title=(f"{stem} f{fi_tag} {m_name} "
                                                   f"{CATEGORIES[ci]} ({target_source})\n"
                                                   f"AUC={metrics['voxel_auc']:.3f}  "
                                                   f"PG={metrics['pointing_game']:.0f}  "
                                                   f"RankAcc={metrics['rank_acc']:.3f}  "
                                                   f"Dice={metrics['dice_best']:.3f}"),
                                        )
                                    except Exception as oe:
                                        log(f"          overlay [{m_name} f{fi_tag} "
                                            f"{safe_cn}] FAILED: {oe}")
                            except Exception as e:
                                log(f"          [{m_name} f{fi_tag} {safe_cn}] "
                                    f"FAILED: {type(e).__name__}: {e}")
                                (scan_dir
                                 / f"ERROR_f{fi_tag}_{m_name}_{safe_cn}.txt"
                                 ).write_text(
                                    f"{type(e).__name__}: {e}\n"
                                    f"{traceback.format_exc()}")
                            finally:
                                torch.cuda.empty_cache()
                del image_pt, raw_hwd, gt_mask

                if n_rows == 0:
                    # No GT-present class was mentioned by a generated finding,
                    # so this scan produced no faithful attribution. Drop it so
                    # the output dir holds only scans with real output, and keep
                    # scanning for the next candidate that matches.
                    log(f"          no GT class matched a generated finding "
                        f"-> dropping scan, continuing")
                    shutil.rmtree(scan_dir, ignore_errors=True)
                else:
                    produced += 1
                    log(f"          produced output ({produced}/{target})")
            except Exception as e:
                log(f"[xai] [{vi+1}/{len(names)}] {name}: HARD FAIL "
                    f"{type(e).__name__}: {e}")
                log(traceback.format_exc())
            finally:
                torch.cuda.empty_cache(); gc.collect()
    finally:
        fcsv.close()
    _write_xai_summary(rows_path, out_dir / "summary.csv")
    log(f"[xai] wrote {rows_path}")
    log(f"[xai] wrote {out_dir / 'summary.csv'}")


def _write_xai_summary(rows_path: Path, summary_path: Path) -> None:
    by_key: dict = {}
    with open(rows_path) as f:
        for row in csv.DictReader(f):
            by_key.setdefault((row["class_name"], row["method"]), []).append(row)
    fields = ["class_name", "method", "n",
              "voxel_auc_mean", "voxel_auc_median",
              "pointing_game_mean", "rank_acc_mean",
              "iou_best_mean", "dice_best_mean",
              "topk_mass_in_gt_mean", "mass_in_gt_mean",
              "argmax_dist_to_gt_mean"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for (cn, m), rows in sorted(by_key.items()):
            def arr(key):
                return np.array(
                    [float(r[key]) for r in rows
                     if r.get(key, "") not in ("", "nan", "NaN")],
                    dtype=np.float64)
            def stat(key, op):
                a = arr(key)
                return float(op(a)) if len(a) else float("nan")
            w.writerow({
                "class_name": cn, "method": m, "n": len(rows),
                "voxel_auc_mean":         stat("voxel_auc", np.mean),
                "voxel_auc_median":       stat("voxel_auc", np.median),
                "pointing_game_mean":     stat("pointing_game", np.mean),
                "rank_acc_mean":          stat("rank_acc", np.mean),
                "iou_best_mean":          stat("iou_best", np.mean),
                "dice_best_mean":         stat("dice_best", np.mean),
                "topk_mass_in_gt_mean":   stat("topk_mass_in_gt", np.mean),
                "mass_in_gt_mean":        stat("mass_in_gt", np.mean),
                "argmax_dist_to_gt_mean": stat("argmax_dist_to_gt", np.mean),
            })


def run_seg(model: M3DLaMed, args, out_dir: Path) -> None:
    """Native [SEG]-head: for each present class, prompt the model to segment
    and score the returned probability volume against the per-class GT mask.

    Known to be unreliable on CT-RATE pathology vocabulary — the M3D seg
    head returns all-zero volumes for most prompts. Kept here for ceiling /
    diagnostic comparison, NOT as a strong baseline.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scans").mkdir(exist_ok=True)
    log = _log_factory(out_dir / "run.log")
    names = _load_names(args)
    log(f"[seg] processing {len(names)} volumes")

    rows_path = out_dir / "per_class.csv"
    csv_fields = ["scan"] + _SEG_FIELDS
    with open(rows_path, "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=csv_fields)
        writer.writeheader()
        for vi, name in enumerate(names):
            stem = Path(name).stem
            scan_dir = out_dir / "scans" / stem
            scan_dir.mkdir(parents=True, exist_ok=True)
            scan_csv = scan_dir / "metrics.csv"
            if scan_csv.exists():
                log(f"[seg] [{vi+1}/{len(names)}] {name}: SKIP")
                try:
                    with open(scan_csv) as fcache:
                        for row in csv.DictReader(fcache):
                            writer.writerow({"scan": name, **row})
                    fcsv.flush()
                except Exception:
                    pass
                continue
            try:
                gt = load_perclass_gt(name)
                if gt is None:
                    log(f"[seg] [{vi+1}/{len(names)}] {name}: SKIP (no GT)")
                    continue
                gt_mask, gt_present = gt
                present_idxs = [i for i in range(len(CATEGORIES)) if gt_present[i]]
                if not present_idxs:
                    continue
                image_pt, raw_hwd = load_and_preprocess(name)
                want_overlay = (args.max_overlay_scans < 0
                                or vi < args.max_overlay_scans)
                log(f"[seg] [{vi+1}/{len(names)}] {name}: "
                    f"{len(present_idxs)} present classes"
                    f"{' (+overlays)' if want_overlay else ''}")
                with open(scan_csv, "w", newline="") as fscan:
                    sw = csv.DictWriter(fscan, fieldnames=_SEG_FIELDS)
                    sw.writeheader()
                    for ci in present_idxs:
                        cname = CATEGORIES[ci]
                        gt_bin = (gt_mask[ci] > 0.5).astype(np.uint8)
                        try:
                            t1 = time.time()
                            _, prob, _ = model.segment(image_pt, cname)
                            dt = time.time() - t1
                            prob_at_gt = _align(prob, gt_bin.shape)
                            metrics = all_metrics(prob_at_gt, gt_bin)
                            metrics["seconds"] = dt
                            metrics["n_gt_voxels"] = int(gt_bin.sum())
                            metrics["seg_max_prob"] = float(prob.max())
                            log(f"          [{cname}] AUC={metrics['voxel_auc']:.3f}  "
                                f"Dice={metrics['dice_best']:.3f}  "
                                f"max_prob={metrics['seg_max_prob']:.3f}  ({dt:.1f}s)")
                            if want_overlay:
                                safe_cn = cname.replace(' ', '_').replace('/', '_')
                                try:
                                    render_overlay_png(
                                        raw_hwd, prob, gt_bin,
                                        scan_dir / f"seg_{safe_cn}.png",
                                        title=(f"{stem} seg-head: {cname}\n"
                                               f"AUC={metrics['voxel_auc']:.3f}  "
                                               f"Dice={metrics['dice_best']:.3f}  "
                                               f"max_prob={metrics['seg_max_prob']:.3f}"),
                                    )
                                except Exception as oe:
                                    log(f"          overlay [{cname}] FAILED: {oe}")
                            row = {
                                "class_idx": ci, "class_name": cname,
                                "voxel_auc":     metrics["voxel_auc"],
                                "pointing_game": metrics["pointing_game"],
                                "iou_best":      metrics["iou_best"],
                                "dice_best":     metrics["dice_best"],
                                "n_gt_voxels":   metrics["n_gt_voxels"],
                                "seg_max_prob":  metrics["seg_max_prob"],
                                "seconds":       metrics["seconds"],
                            }
                            sw.writerow(row); fscan.flush()
                            writer.writerow({"scan": name, **row}); fcsv.flush()
                        except Exception as e:
                            log(f"          [{cname}] FAILED: "
                                f"{type(e).__name__}: {e}")
                        finally:
                            torch.cuda.empty_cache()
                del image_pt, raw_hwd, gt_mask
            except Exception as e:
                log(f"[seg] [{vi+1}/{len(names)}] {name}: HARD FAIL "
                    f"{type(e).__name__}: {e}")
                log(traceback.format_exc())
            finally:
                torch.cuda.empty_cache(); gc.collect()
    _write_seg_summary(rows_path, out_dir / "summary.csv")
    log(f"[seg] wrote {rows_path}")
    log(f"[seg] wrote {out_dir / 'summary.csv'}")


def _write_seg_summary(rows_path: Path, summary_path: Path) -> None:
    by_class: dict = {}
    with open(rows_path) as f:
        for row in csv.DictReader(f):
            by_class.setdefault(row["class_name"], []).append(row)
    fields = ["class_name", "n",
              "voxel_auc_mean", "voxel_auc_median",
              "pointing_game_mean", "iou_best_mean", "dice_best_mean"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for cn, rows in sorted(by_class.items()):
            def arr(key):
                return np.array(
                    [float(r[key]) for r in rows
                     if r.get(key, "") not in ("", "nan", "NaN")],
                    dtype=np.float64)
            def stat(key, op):
                a = arr(key)
                return float(op(a)) if len(a) else float("nan")
            w.writerow({
                "class_name": cn, "n": len(rows),
                "voxel_auc_mean":     stat("voxel_auc", np.mean),
                "voxel_auc_median":   stat("voxel_auc", np.median),
                "pointing_game_mean": stat("pointing_game", np.mean),
                "iou_best_mean":      stat("iou_best", np.mean),
                "dice_best_mean":     stat("dice_best", np.mean),
            })


# =============================================================================
# CLI
# =============================================================================
def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["xai", "seg", "both"], default="xai")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--volumes-file", type=Path, default=None)
    p.add_argument("--max-volumes", type=int, default=None,
                    help="number of scans that must PRODUCE output (a GT class "
                         "matched by a generated finding); the driver keeps "
                         "scanning candidates until this many succeed.")
    p.add_argument("--max-findings-per-scan", type=int, default=None)
    p.add_argument("--max-overlay-scans", type=int, default=-1,
                    help="PNG overlays for first N scans (-1=all, 0=off).")
    p.add_argument("--methods", nargs="+", default=DEFAULT_XAI_ORDER,
                    choices=DEFAULT_XAI_ORDER,
                    help="Subset of XAI methods to run.")
    p.add_argument("--dtype", default="float16",
                    choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[args.dtype]
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    print(f"[m3d_xai] task={args.task}  out={args.out_dir}  "
          f"dtype={args.dtype}  methods={args.methods}")
    t0 = time.time()
    model = M3DLaMed(device=args.device, dtype=dtype)
    print(f"[m3d_xai] model loaded in {time.time() - t0:.1f}s")

    if args.task in ("xai", "both"):
        out = args.out_dir / "xai" if args.task == "both" else args.out_dir
        run_xai(model, args, out, args.methods)
    if args.task in ("seg", "both"):
        out = args.out_dir / "seg" if args.task == "both" else args.out_dir
        run_seg(model, args, out)


if __name__ == "__main__":
    main()
