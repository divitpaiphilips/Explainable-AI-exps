"""
Ker-VLJEPA-3B Explainability Pipeline (5 methods, single pass)
==============================================================

For each CT volume + generated report we localise *every finding* the model
mentions, using FIVE different explainability techniques applied
**independently** to the same model.  This lets us directly compare them on
the same ReXGroundingCT GT masks.

Methods (one subfolder per method under local/3dxai/exp/):

  1. attention_rollout
       Chefer-style attention flow: roll Flamingo text→zone cross-attention
       (layers 7/14/21) into ZCA zone→slice attention to obtain a
       finding_token → slice influence map.  Z signal only (uniform XY).

  2. integrated_gradients
       IG on slice-embedding inputs w.r.t. NLL of the finding's token span.
       Per-slice IG L2-norm gives Z importance; the IG vector itself defines a
       direction in feature space, projected onto dense ViT patch tokens for XY.

  3. slice_occlusion
       Causal perturbation: split the volume into K=16 contiguous slice
       groups, zero each one's slice embedding in turn, measure the increase
       in the finding's NLL.  Z signal only (uniform XY).

  4. flamingo_xattn
       VLM-specific: directly capture text→zone attention weights from the
       Flamingo cross-attention adapters at layers 7/14/21 during one full
       forward pass over (prompt + generated report).  For each finding's
       token span, average attention rows → 32-dim zone importance, then
       compose with ZCA to map to slices.  Z signal only (uniform XY).

  5. hybrid_patch_counterfactual   <-- the method designed for this work
       Z = attention_rollout (Method 1).  XY = post-patch-embed counterfactual
       on the LeJEPA backbone:  for each top-K slice, mask each ViT patch in
       embedding space, re-run the rest of the ViT, measure the cosine drop
       between the resulting CLS embedding and the original — projected onto
       the finding's text direction.  This is the 3D analogue of the
       fusedsignals 2D-CXR pipeline.

Output structure
  local/3dxai/exp/
    <method>/
      images/
        <volume_id>/
          finding_<id>_heatmap.png        # overlay at heatmap peak slice
      metrics/
        <volume_id>.json                  # per-volume per-finding metrics
      localization_metrics.json           # global aggregate
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kervljepa3b import (
    CLIP_MAX,
    CLIP_MIN,
    DATASET_DIR,
    DATASET_JSON,
    INJECTION_LAYERS,
    KerVLJEPA3B,
    NUM_REGIONS,
    RANGE_HU,
    VISUAL_TOKEN,
    extract_slice_embeddings,
    load_ct_volume,
    load_lejepa_backbone,
    preprocess_ct_slice,
)

# ============================================================================
# Constants
# ============================================================================
ROOT_OUT = Path("local/3dxai/exp")
SEG_DIR = DATASET_DIR / "segmentations"

METHODS = [
    "attention_rollout",
    "integrated_gradients",
    "slice_occlusion",
    "flamingo_xattn",
    "hybrid_patch_counterfactual",
]

# Method hyperparameters
IG_STEPS = 16          # integrated gradients path steps
OCC_GROUPS = 16        # slice-occlusion: number of contiguous slice groups
HYBRID_TOPK = 32       # number of slices to compute dense XY for in hybrid
PATCH_SIDE = 37        # 518/14 = 37 patches per side after LeJEPA ViT


# ============================================================================
# 1.  Utilities — finding-span location, JSON serialisation
# ============================================================================
def find_finding_spans(report: str, finding_texts: List[str]) -> List[Tuple[int, int]]:
    """Locate (start_char, end_char) of each finding string inside the report.

    Falls back to first n-content-words match, then longest unique word.
    """
    spans = []
    used: set = set()
    for ft in finding_texts:
        ft_clean = ft.strip()
        if not ft_clean:
            spans.append((0, 0))
            continue

        match = None
        idx = report.lower().find(ft_clean.lower())
        if idx >= 0:
            match = (idx, idx + len(ft_clean))
        else:
            words = re.findall(r"\w+", ft_clean.lower())
            for n in (5, 4, 3, 2):
                if len(words) < n:
                    continue
                phrase = " ".join(words[:n])
                idx2 = report.lower().find(phrase)
                if idx2 >= 0:
                    match = (idx2, idx2 + len(phrase))
                    break
            if match is None:
                for w in sorted(words, key=len, reverse=True):
                    if len(w) < 5 or w in used:
                        continue
                    idx3 = report.lower().find(w)
                    if idx3 >= 0:
                        match = (idx3, idx3 + len(w))
                        used.add(w)
                        break
        spans.append(match if match is not None else (0, 0))
    return spans


def char_spans_to_token_spans(
    tokenizer, report: str, char_spans: List[Tuple[int, int]]
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """Tokenise the report (no special tokens) and convert each char span to
    the corresponding (token_start, token_end) span in the resulting ids."""
    enc = tokenizer(
        report, return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt"
    )
    gen_ids = enc["input_ids"][0]
    offsets = enc["offset_mapping"][0].tolist()
    token_spans = []
    for cs, ce in char_spans:
        if ce <= cs:
            token_spans.append((-1, -1))
            continue
        ts, te = -1, -1
        for ti, (a, b) in enumerate(offsets):
            if b <= cs:
                continue
            if a >= ce:
                break
            if ts < 0:
                ts = ti
            te = ti + 1
        token_spans.append((ts, te))
    return gen_ids, token_spans


def _to_native(obj):
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ============================================================================
# 2.  Helpers for running the LLM forward with cross-attention hooks
# ============================================================================
def _build_full_input(
    model: KerVLJEPA3B, report: str, gen_ids: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Construct (full_ids, full_attn, prompt_len) for prompt+report."""
    placeholders = VISUAL_TOKEN * NUM_REGIONS
    messages = [
        {
            "role": "system",
            "content": (
                "You are a radiology reporting assistant. Describe thoracic findings "
                "based on the provided CT scan visual features. Report only what you observe."
            ),
        },
        {
            "role": "user",
            "content": (
                "Based on the visual features from this CT scan, describe the thoracic "
                f"findings. {placeholders}"
            ),
        },
    ]
    prompt_ids = model.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = prompt_ids.to(model.device)
    prompt_len = prompt_ids.shape[1]
    full_ids = torch.cat([prompt_ids, gen_ids.unsqueeze(0).to(model.device)], dim=1)
    full_attn = torch.ones_like(full_ids)
    return full_ids, full_attn, prompt_len


def _run_llm_with_hooks(
    model: KerVLJEPA3B,
    full_ids: torch.Tensor,
    full_attn: torch.Tensor,
    visual_tokens: torch.Tensor,
    capture_xattn: bool = False,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Run a full forward pass through the LLM with the Flamingo cross-attn
    hooks installed.  Returns (logits, captured_xattn_dict).

    If capture_xattn=True, captured_xattn_dict[layer] holds attention weights
    of shape (1, num_heads, seq_len, num_zones).
    """
    embed_layer = model._get_embed_layer()
    llm_layers = model._get_llm_layers()

    inputs_embeds = embed_layer(full_ids).clone()
    vis_mask = full_ids == model.vis_token_id
    vis_positions = vis_mask[0].nonzero(as_tuple=True)[0]
    for idx, pos in enumerate(vis_positions):
        inputs_embeds[0, pos] = visual_tokens[0, idx].to(inputs_embeds.dtype)

    captured: Dict[int, torch.Tensor] = {}
    hooks = []

    for layer_idx in INJECTION_LAYERS:
        li = str(layer_idx)
        proj = model.layer_projectors[li]
        adapter = model.cross_attn_adapters[li]
        seq_len = full_ids.shape[1]

        def make_hook(p, a, vt, vmask, slen, lidx=layer_idx):
            def hook_fn(module, args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] == slen:
                    projected = p(vt.to(hidden.dtype))
                    vp = vmask[0].nonzero(as_tuple=True)[0]
                    hidden = hidden.clone()
                    hidden[0, vp] = hidden[0, vp] + projected[0, : len(vp)]
                if capture_xattn:
                    # Re-implement the adapter forward to extract attention weights.
                    B, S, _ = hidden.shape
                    dt = a.q_proj.weight.dtype
                    th = hidden.to(dt)
                    vtt = vt.to(dt)
                    q = (
                        a.q_proj(a.q_norm(th))
                        .view(B, S, a.num_heads, a.head_dim)
                        .transpose(1, 2)
                    )
                    k = (
                        a.k_proj(vtt)
                        .view(B, -1, a.num_heads, a.head_dim)
                        .transpose(1, 2)
                    )
                    v = (
                        a.v_proj(vtt)
                        .view(B, -1, a.num_heads, a.head_dim)
                        .transpose(1, 2)
                    )
                    scale = 1.0 / (a.head_dim ** 0.5)
                    attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale
                    attn_weights = attn_logits.softmax(dim=-1)  # (B, H, S, 32)
                    captured[lidx] = attn_weights.detach().float().cpu()
                    out = torch.matmul(attn_weights, v)
                    xattn_out = a.o_proj(
                        out.transpose(1, 2).contiguous().view(B, S, a.hidden_dim)
                    )
                else:
                    xattn_out = a(hidden, vt.to(hidden.dtype))
                modified = hidden + xattn_out.to(hidden.dtype)
                return (modified,) + output[1:] if isinstance(output, tuple) else modified

            return hook_fn

        hooks.append(
            llm_layers[layer_idx].register_forward_hook(
                make_hook(proj, adapter, visual_tokens, vis_mask, seq_len)
            )
        )

    try:
        out = model.llm(inputs_embeds=inputs_embeds, attention_mask=full_attn)
        logits = out.logits[0]
    finally:
        for h in hooks:
            h.remove()
    return logits, captured


def _finding_nll(
    logits: torch.Tensor,
    full_ids: torch.Tensor,
    prompt_len: int,
    token_span: Tuple[int, int],
) -> torch.Tensor:
    """Return the mean NLL of the finding's token span under the supplied logits."""
    ts, te = token_span
    if ts < 0 or te <= ts:
        return torch.tensor(0.0, device=logits.device)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    ts_full = prompt_len + ts
    te_full = min(prompt_len + te, full_ids.shape[1])
    target_ids = full_ids[0, ts_full:te_full]
    log_pos = torch.arange(ts_full - 1, te_full - 1, device=logits.device).clamp(min=0)
    return -log_probs[log_pos, target_ids].mean()


# ============================================================================
# 3.  Cached state once per volume
# ============================================================================
class VolumeState:
    """Everything we compute once per volume and re-use across all 5 methods."""

    def __init__(
        self,
        model: KerVLJEPA3B,
        backbone: nn.Module,
        volume: np.ndarray,
        slice_embeddings: torch.Tensor,
        report: str,
        finding_texts: List[str],
    ):
        self.model = model
        self.backbone = backbone
        self.volume = volume
        self.H, self.W, self.D = volume.shape
        self.slice_embeddings = slice_embeddings.to(model.device, dtype=torch.bfloat16)
        self.mask = torch.ones(1, self.D, device=model.device, dtype=torch.bfloat16)
        self.report = report
        self.finding_texts = finding_texts

        # Visual encoder forward — also capture ZCA attention (32, D)
        with torch.no_grad():
            ve = model.visual_encoder
            regions, attn_w = ve.region_query(self.slice_embeddings, self.mask)
            self.zca_attn = attn_w[0].float().cpu().numpy()  # (32, D)
            regions = ve.global_self_attn(regions)
            visual_tokens = ve.jepa_predictor(regions) * ve._norm_scale
            self.visual_tokens = model._normalize_visual(visual_tokens.to(torch.bfloat16))

        # Locate each finding in the generated report
        self.char_spans = find_finding_spans(report, finding_texts)
        self.gen_ids, self.token_spans = char_spans_to_token_spans(
            model.tokenizer, report, self.char_spans
        )
        self.full_ids, self.full_attn, self.prompt_len = _build_full_input(
            model, report, self.gen_ids
        )

        # Per-slice "is this slice inside the body?"  (used to suppress air slices)
        self.body_mask = np.array(
            [(volume[:, :, z] > -500).mean() > 0.05 for z in range(self.D)],
            dtype=np.float32,
        )

    # --------------------------------------------------------------------
    # On-demand: capture Flamingo attention weights once for the entire
    # generated report.  Cached lazily.
    # --------------------------------------------------------------------
    _xattn_cache: Optional[Dict[int, torch.Tensor]] = None

    def get_flamingo_attention(self) -> Dict[int, torch.Tensor]:
        if self._xattn_cache is None:
            with torch.no_grad():
                _, captured = _run_llm_with_hooks(
                    self.model,
                    self.full_ids,
                    self.full_attn,
                    self.visual_tokens,
                    capture_xattn=True,
                )
            self._xattn_cache = captured
        return self._xattn_cache


# ============================================================================
# 4.  METHOD 1 — Attention Rollout (Chefer-style on Flamingo + ZCA)
# ============================================================================
def method_attention_rollout(
    state: VolumeState, token_span: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (z_importance (D,), xy_saliency dict) — XY is uniform per slice
    for this method, so we return None and let the heatmap builder broadcast."""
    ts, te = token_span
    if ts < 0 or te <= ts:
        return np.zeros(state.D, dtype=np.float32), None

    xattn = state.get_flamingo_attention()      # {layer: (1, H, S, 32)}
    ts_full = state.prompt_len + ts
    te_full = min(state.prompt_len + te, state.full_ids.shape[1])

    # Per-zone importance: average over heads, finding tokens, and layers.
    zone_imp = np.zeros(NUM_REGIONS, dtype=np.float32)
    for layer_idx, attn in xattn.items():
        attn_np = attn[0].mean(dim=0).numpy()    # (S, 32) — mean over heads
        zone_imp += attn_np[ts_full:te_full].mean(axis=0)
    zone_imp /= max(len(xattn), 1)

    # Roll into slice space via ZCA: zone_imp @ zca_attn (32, D) → (D,)
    z_imp = zone_imp @ state.zca_attn
    return z_imp.astype(np.float32), None


# ============================================================================
# 5.  METHOD 2 — Integrated Gradients on slice embeddings
# ============================================================================
def method_integrated_gradients(
    state: VolumeState, token_span: Tuple[int, int]
) -> Tuple[np.ndarray, Optional[Dict[int, np.ndarray]]]:
    """IG attribution on slice_embeddings -> direction in 1024-d feature space.

    Z = ‖IG[z]‖₂.  XY = sum over patches of ReLU(patch_token · IG_direction[z])
    on a stride-sampled set of slices (cosine-style projection).
    """
    ts, te = token_span
    if ts < 0 or te <= ts:
        return np.zeros(state.D, dtype=np.float32), None

    model = state.model
    device = model.device
    baseline = torch.zeros_like(state.slice_embeddings)
    target = state.slice_embeddings.detach()

    # We accumulate gradients at IG_STEPS interpolation points (Riemann sum).
    accumulated = torch.zeros_like(target, dtype=torch.float32)

    for step in range(1, IG_STEPS + 1):
        alpha = step / IG_STEPS
        x = (baseline + alpha * (target - baseline)).detach().requires_grad_(True)

        # Forward visual encoder
        ve = model.visual_encoder
        regions, _ = ve.region_query(x, state.mask)
        regions = ve.global_self_attn(regions)
        vt = (ve.jepa_predictor(regions) * ve._norm_scale).to(torch.bfloat16)
        vt = model._normalize_visual(vt)

        logits, _ = _run_llm_with_hooks(model, state.full_ids, state.full_attn, vt)
        nll = _finding_nll(logits, state.full_ids, state.prompt_len, token_span)
        if not nll.requires_grad:
            continue
        grad = torch.autograd.grad(nll, x, retain_graph=False)[0]
        if torch.isnan(grad).any():
            grad = torch.nan_to_num(grad)
        accumulated = accumulated + grad.float().detach()

        # free
        del x, vt, logits, nll, grad
        torch.cuda.empty_cache()

    # IG = (target - baseline) * mean_grad   (Sundararajan et al. 2017)
    ig = ((target - baseline).float() * (accumulated / IG_STEPS)).cpu()  # (1, D, 1024)
    direction = ig[0]                                  # (D, 1024)
    z_imp = direction.norm(dim=-1).numpy().astype(np.float32)

    # XY: project unit-normalised dense patch tokens onto -direction
    xy_maps = _patch_projection_xy(state, direction)
    return z_imp, xy_maps


# ============================================================================
# 6.  METHOD 3 — Slice-group occlusion (causal perturbation)
# ============================================================================
def method_slice_occlusion(
    state: VolumeState, token_span: Tuple[int, int]
) -> Tuple[np.ndarray, None]:
    """Zero each of K=OCC_GROUPS contiguous slice groups in turn, measure the
    increase in finding NLL; broadcast that delta to every slice in the group."""
    ts, te = token_span
    if ts < 0 or te <= ts:
        return np.zeros(state.D, dtype=np.float32), None

    model = state.model

    # Baseline NLL (with original slice embeddings)
    with torch.no_grad():
        logits_base, _ = _run_llm_with_hooks(
            model, state.full_ids, state.full_attn, state.visual_tokens
        )
        nll_base = _finding_nll(
            logits_base, state.full_ids, state.prompt_len, token_span
        ).item()

    z_imp = np.zeros(state.D, dtype=np.float32)
    group_size = max(1, state.D // OCC_GROUPS)

    with torch.no_grad():
        ve = model.visual_encoder
        for g in range(OCC_GROUPS):
            s = g * group_size
            e = min(s + group_size, state.D)
            if s >= state.D:
                break

            occluded = state.slice_embeddings.clone()
            occluded[:, s:e, :] = 0.0
            regions, _ = ve.region_query(occluded, state.mask)
            regions = ve.global_self_attn(regions)
            vt = (ve.jepa_predictor(regions) * ve._norm_scale).to(torch.bfloat16)
            vt = model._normalize_visual(vt)
            logits, _ = _run_llm_with_hooks(
                model, state.full_ids, state.full_attn, vt
            )
            nll = _finding_nll(
                logits, state.full_ids, state.prompt_len, token_span
            ).item()
            delta = max(nll - nll_base, 0.0)  # positive = removing slices hurt
            z_imp[s:e] = delta

    return z_imp, None


# ============================================================================
# 7.  METHOD 4 — Flamingo cross-attention (raw VLM attribution)
# ============================================================================
def method_flamingo_xattn(
    state: VolumeState, token_span: Tuple[int, int]
) -> Tuple[np.ndarray, None]:
    """Like attention_rollout but uses **only** layer 14 (the middle injection
    layer) and uses the max over heads instead of mean.  This gives a sharper,
    less averaged VLM-attention signal as a comparison baseline."""
    ts, te = token_span
    if ts < 0 or te <= ts:
        return np.zeros(state.D, dtype=np.float32), None

    xattn = state.get_flamingo_attention()
    if 14 not in xattn:
        return np.zeros(state.D, dtype=np.float32), None
    attn = xattn[14][0]                       # (H, S, 32)
    ts_full = state.prompt_len + ts
    te_full = min(state.prompt_len + te, state.full_ids.shape[1])

    # max over heads, then mean over finding tokens
    head_max = attn.max(dim=0).values.numpy()    # (S, 32)
    zone_imp = head_max[ts_full:te_full].mean(axis=0)   # (32,)

    z_imp = zone_imp @ state.zca_attn            # (D,)
    return z_imp.astype(np.float32), None


# ============================================================================
# 8.  METHOD 5 — Hybrid: attention-rollout Z + post-conv1 patch counterfactual XY
# ============================================================================
def method_hybrid_patch_counterfactual(
    state: VolumeState, token_span: Tuple[int, int]
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Z from Method 1 (attention rollout); XY from per-patch
    embedding-space counterfactual (the fusedsignals 2D-CXR technique
    adapted for 3D).

    For each top-K slice (selected from Z importance):
      1. Cache `base_conv = backbone.patch_embed(slice)` and zero baseline.
      2. For each patch position (i, j), zero only that patch in base_conv,
         re-run the rest of the ViT, and measure the cosine drop between the
         new CLS embedding and the original CLS embedding.
      3. The 2D map of cosine drops is the XY saliency for that slice.
    """
    z_imp, _ = method_attention_rollout(state, token_span)
    if z_imp.max() <= 0:
        return z_imp, None

    z_imp_clean = z_imp.copy()
    z_imp_clean[state.body_mask < 0.5] = 0
    if z_imp_clean.max() <= 0:
        z_imp_clean = z_imp.copy()
    top_slices = np.argsort(z_imp_clean)[-HYBRID_TOPK:]
    top_slices = sorted(int(z) for z in top_slices)

    backbone = state.backbone
    device = state.model.device
    xy_maps: Dict[int, np.ndarray] = {}

    with torch.no_grad():
        for z in top_slices:
            xy_maps[z] = _patch_counterfactual_xy(backbone, state.volume[:, :, z], device)

    return z_imp, xy_maps


# ============================================================================
# 9.  Shared XY helpers
# ============================================================================
@torch.no_grad()
def _extract_patch_tokens(backbone: nn.Module, slice_2d: np.ndarray, device):
    """Return (patches (P, 1024), gh, gw) for a single CT slice."""
    x = preprocess_ct_slice(slice_2d).to(device)
    feats = backbone.forward_features(x)
    if hasattr(backbone, "fc_norm"):
        feats = backbone.fc_norm(feats)
    patches = feats[0, 1:, :].float().cpu()
    side = int(round(patches.shape[0] ** 0.5))
    return patches, side, side


def _patch_projection_xy(
    state: VolumeState, direction: torch.Tensor
) -> Dict[int, np.ndarray]:
    """For Method 2 (Integrated Gradients): project per-patch features onto the
    finding direction at each stride-sampled body slice."""
    body_z = [int(z) for z in range(state.D) if state.body_mask[z] > 0]
    stride = 4
    eval_slices = body_z[::stride] if body_z else list(range(state.D))[::stride]

    out: Dict[int, np.ndarray] = {}
    backbone = state.backbone
    device = state.model.device

    with torch.no_grad():
        for z in eval_slices:
            patches, gh, gw = _extract_patch_tokens(backbone, state.volume[:, :, z], device)
            patches = F.normalize(patches, dim=-1, eps=1e-6)
            d = direction[z]
            d_norm = d.norm()
            if d_norm < 1e-8:
                continue
            d_unit = -(d / d_norm)               # negative because IG is grad of NLL
            proj = (patches @ d_unit).clamp(min=0).numpy().reshape(gh, gw)
            out[z] = proj
    return out


def _patch_counterfactual_xy(
    backbone: nn.Module, slice_2d: np.ndarray, device
) -> np.ndarray:
    """fusedsignals-style: post-patch-embed zeroing + cosine-drop on CLS.

    We avoid manually re-implementing timm's pos_embed / dynamic-resize logic
    by installing a forward hook on `patch_embed` that returns whatever
    pre-computed token tensor we want.  Then `forward_features(x)` runs the
    rest of the ViT for us correctly.
    """
    x = preprocess_ct_slice(slice_2d).to(device)
    pe = backbone.patch_embed

    # Compute the baseline patch tokens once.  Keep them in whatever layout
    # patch_embed naturally produced so the hook can return them verbatim.
    with torch.no_grad():
        base_native = pe(x)                       # NLD or BCHW depending on timm
    if base_native.dim() == 4:
        B, C, H, W = base_native.shape
        base_flat = base_native.flatten(2).transpose(1, 2).contiguous()  # (B, P, C)
        layout = "bchw"
        bchw_shape = (C, H, W)
    else:
        base_flat = base_native.contiguous()      # (B, P, C)
        layout = "nld"
        bchw_shape = None
    P = base_flat.shape[1]
    side = int(round(P ** 0.5))
    if side * side != P:
        side = int(np.sqrt(P))

    custom_tokens = {"value": None}

    def hook(module, inp, out):
        v = custom_tokens["value"]
        if v is None:
            return out
        if layout == "bchw":
            C, H, W = bchw_shape
            return v.transpose(1, 2).reshape(v.shape[0], C, H, W).contiguous()
        return v.contiguous()

    handle = pe.register_forward_hook(hook)

    try:
        with torch.no_grad():
            custom_tokens["value"] = base_flat
            base_feats = backbone.forward_features(x)
            base_cls = F.normalize(base_feats[:, 0, :], dim=-1)

            sal = np.zeros(P, dtype=np.float32)
            BATCH = 64
            for start in range(0, P, BATCH):
                end = min(start + BATCH, P)
                b = end - start
                big = base_flat.repeat(b, 1, 1).contiguous()   # (b, P, C)
                idx = torch.arange(b, device=big.device)
                pos = torch.arange(start, end, device=big.device)
                big[idx, pos, :] = 0
                x_big = x.repeat(b, 1, 1, 1)
                custom_tokens["value"] = big
                feats = backbone.forward_features(x_big)
                new_cls = F.normalize(feats[:, 0, :], dim=-1)
                cos = (base_cls * new_cls).sum(dim=-1)
                drop = (1.0 - cos).clamp(min=0).float().cpu().numpy()
                sal[start:end] = drop
    finally:
        handle.remove()
        custom_tokens["value"] = None

    return sal.reshape(side, side)


# ============================================================================
# 10.  Heatmap building & evaluation
# ============================================================================
def build_heatmap(
    z_importance: np.ndarray,
    xy_maps: Optional[Dict[int, np.ndarray]],
    volume_shape: Tuple[int, int, int],
    body_mask: np.ndarray,
) -> np.ndarray:
    H, W, D = volume_shape
    z = z_importance.astype(np.float32).copy()
    z = np.maximum(z, 0)
    z[body_mask < 0.5] = 0
    # Smooth Z so the activation isn't a single-slice spike
    if z.size >= 5:
        kern = np.ones(5, dtype=np.float32) / 5.0
        z = np.convolve(z, kern, mode="same")
    if z.max() > 0:
        z = z / z.max()

    heatmap = np.zeros((H, W, D), dtype=np.float32)
    if xy_maps:
        sorted_z = sorted(xy_maps.keys())

        def nearest_xy(zi):
            best = min(sorted_z, key=lambda k: abs(k - zi))
            return xy_maps[best] if abs(best - zi) <= 8 else None

        for zi in range(D):
            if z[zi] <= 0:
                continue
            sp = xy_maps.get(zi)
            if sp is None:
                sp = nearest_xy(zi)
            if sp is None:
                continue
            sp_t = torch.from_numpy(sp).float().unsqueeze(0).unsqueeze(0)
            sp_full = (
                F.interpolate(sp_t, size=(H, W), mode="bilinear", align_corners=False)
                .squeeze()
                .numpy()
            )
            if sp_full.max() > 0:
                sp_full = sp_full / sp_full.max()
            heatmap[:, :, zi] = z[zi] * sp_full
    else:
        # Uniform XY per slice — set centre body region to z[zi]
        for zi in range(D):
            if z[zi] > 0:
                heatmap[:, :, zi] = z[zi]

    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap


def evaluate_heatmap(
    heatmap: np.ndarray, gt_mask: np.ndarray, thresholds=(0.1, 0.3, 0.5)
) -> Dict:
    if heatmap.shape != gt_mask.shape:
        ht = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float()
        heatmap = (
            F.interpolate(ht, size=gt_mask.shape, mode="trilinear", align_corners=False)
            .squeeze()
            .numpy()
        )
    gt = (gt_mask > 0).astype(np.float32)
    if gt.sum() == 0:
        return {
            "iou": 0.0,
            "dice": 0.0,
            "pointing_game": 0,
            "mass_accuracy": 0.0,
            "slice_recall": 0.0,
            "best_threshold": 0.0,
            "peak_slice": int(np.unravel_index(int(heatmap.argmax()), heatmap.shape)[2]),
        }

    peak = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
    pointing = int(gt[peak] > 0)
    total = float(heatmap.sum())
    mass_acc = float((heatmap * gt).sum() / total) if total > 0 else 0.0

    best_iou, best_dice, best_thr = 0.0, 0.0, 0.0
    for thr in thresholds:
        pred = (heatmap >= thr).astype(np.float32)
        inter = float((pred * gt).sum())
        union = float(pred.sum() + gt.sum() - inter)
        iou = inter / union if union > 0 else 0.0
        dice = (
            2 * inter / (pred.sum() + gt.sum())
            if (pred.sum() + gt.sum()) > 0
            else 0.0
        )
        if iou > best_iou:
            best_iou, best_dice, best_thr = iou, dice, thr

    pred_active = (heatmap >= 0.3).any(axis=(0, 1))
    gt_active = (gt > 0).any(axis=(0, 1))
    inter_slices = (pred_active & gt_active).sum()
    slice_recall = float(inter_slices / max(gt_active.sum(), 1))

    return {
        "iou": best_iou,
        "dice": best_dice,
        "pointing_game": pointing,
        "mass_accuracy": mass_acc,
        "slice_recall": slice_recall,
        "best_threshold": best_thr,
        "peak_slice": int(peak[2]),
    }


def compute_localization(
    heatmap: np.ndarray, gt_mask: np.ndarray, threshold: float = 0.3
) -> Dict:
    H, W, D = heatmap.shape
    peak = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
    active = heatmap >= threshold
    if active.any():
        coords = np.where(active)
        bbox_min = [int(coords[i].min()) for i in range(3)]
        bbox_max = [int(coords[i].max()) for i in range(3)]
        bbox_dims = [bbox_max[i] - bbox_min[i] + 1 for i in range(3)]
    else:
        bbox_min = bbox_max = bbox_dims = [0, 0, 0]

    x_frac, y_frac, z_frac = peak[1] / W, peak[0] / H, peak[2] / D
    laterality = "left" if x_frac > 0.5 else "right"
    ap = "anterior" if y_frac < 0.5 else "posterior"
    cc = "upper" if z_frac < 0.33 else ("middle" if z_frac < 0.66 else "lower")

    gt = (gt_mask > 0).astype(np.float32)
    gt_slices = np.where(gt.sum(axis=(0, 1)) > 0)[0]

    return {
        "peak_voxel": [int(peak[0]), int(peak[1]), int(peak[2])],
        "peak_slice": int(peak[2]),
        "region": f"{cc} {laterality} lung ({ap})",
        "laterality": laterality,
        "craniocaudal": cc,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_size_voxels": bbox_dims,
        "gt_slice_range": (
            [int(gt_slices[0]), int(gt_slices[-1])] if len(gt_slices) > 0 else []
        ),
        "gt_num_slices": int(len(gt_slices)),
    }


def save_overlay(
    ct_slice: np.ndarray,
    heatmap_slice: np.ndarray,
    gt_slice: Optional[np.ndarray],
    save_path: Path,
    title: str = "",
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ct_d = np.clip(ct_slice, CLIP_MIN, CLIP_MAX)
    ct_d = (ct_d - CLIP_MIN) / RANGE_HU
    ax.imshow(ct_d, cmap="gray", aspect="equal")

    if heatmap_slice.max() > 0:
        active = heatmap_slice[heatmap_slice > 0]
        if active.size > 5:
            lo, hi = np.percentile(active, [50, 99])
        else:
            lo, hi = 0.0, max(heatmap_slice.max(), 1e-6)
        if hi <= lo:
            hi = lo + 1e-6
        h = np.clip((heatmap_slice - lo) / (hi - lo), 0, 1)
    else:
        h = heatmap_slice

    ax.imshow(h, cmap="jet", alpha=0.45, aspect="equal", vmin=0, vmax=1)
    if gt_slice is not None and (gt_slice > 0).any():
        ax.contour(gt_slice > 0, levels=[0.5], colors="lime", linewidths=2)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# 11.  Per-volume runner
# ============================================================================
METHOD_FUNCS = {
    "attention_rollout": method_attention_rollout,
    "integrated_gradients": method_integrated_gradients,
    "slice_occlusion": method_slice_occlusion,
    "flamingo_xattn": method_flamingo_xattn,
    "hybrid_patch_counterfactual": method_hybrid_patch_counterfactual,
}


def process_volume(
    sample: Dict,
    model: KerVLJEPA3B,
    backbone: nn.Module,
    ct_dir: Optional[str],
    batch_size: int,
    enabled_methods: List[str],
    global_records: Dict[str, List[Dict]],
):
    volume_name = sample["name"]
    volume_id = volume_name.replace(".nii.gz", "")
    findings = sample["findings"]
    finding_ids = list(findings.keys())
    finding_texts = list(findings.values())

    print(f"\n{'='*70}\n[{volume_id}] {len(findings)} findings")

    seg_path = SEG_DIR / volume_name
    if not seg_path.exists():
        print(f"  skip — missing GT seg")
        return
    seg_mask = nib.load(str(seg_path)).get_fdata().astype(np.float32)

    try:
        volume = load_ct_volume(volume_name, ct_dir)
    except Exception as e:
        print(f"  skip — could not load volume: {e}")
        return
    H, W, D = volume.shape
    print(f"  Volume {volume.shape}, seg {seg_mask.shape}")

    print("  Extracting slice embeddings…")
    slice_embeddings = extract_slice_embeddings(backbone, volume, str(model.device), batch_size)

    print("  Generating report…")
    with torch.no_grad():
        report = model.generate_report(
            slice_embeddings, torch.ones(1, slice_embeddings.shape[1])
        )
    print(f"  Report ({len(report)} chars): {report[:120]!r}…")

    state = VolumeState(model, backbone, volume, slice_embeddings, report, finding_texts)

    # Per-method per-finding processing
    for method in enabled_methods:
        method_dir = ROOT_OUT / method
        img_dir = method_dir / "images" / volume_id
        met_dir = method_dir / "metrics"
        img_dir.mkdir(parents=True, exist_ok=True)
        met_dir.mkdir(parents=True, exist_ok=True)

        per_volume = {"volume_id": volume_id, "report": report, "findings": []}
        method_fn = METHOD_FUNCS[method]
        print(f"  [{method}]")

        for f_idx, fid_str in enumerate(finding_ids):
            fid = int(fid_str)
            ftext = finding_texts[f_idx]
            category = sample["categories"].get(fid_str, "unknown")

            if seg_mask.ndim == 4 and fid < seg_mask.shape[0]:
                gt = seg_mask[fid]
            elif seg_mask.ndim == 3:
                gt = seg_mask
            else:
                continue

            try:
                z_imp, xy_maps = method_fn(state, state.token_spans[f_idx])
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"     F{fid:2d} ERROR: {e}")
                continue
            heatmap = build_heatmap(z_imp, xy_maps, (H, W, D), state.body_mask)
            ev = evaluate_heatmap(heatmap, gt)
            loc = compute_localization(heatmap, gt)

            peak_z = ev["peak_slice"]
            if 0 <= peak_z < D:
                save_overlay(
                    volume[:, :, peak_z],
                    heatmap[:, :, peak_z],
                    gt[:, :, peak_z] if gt.shape[2] > peak_z else None,
                    img_dir / f"finding_{fid}_heatmap.png",
                    title=(
                        f"[{method}] F{fid} ({category}) z={peak_z}\n"
                        f"{ftext[:80]}"
                    ),
                )

            record = {
                "finding_id": fid,
                "finding_text": ftext,
                "category": category,
                "evaluation": ev,
                "localization": loc,
            }
            per_volume["findings"].append(record)
            global_records[method].append(
                {**record, "volume_id": volume_id}
            )

            gt_slices = np.where((gt > 0).sum(axis=(0, 1)) > 0)[0]
            gt_range = (
                f"[{gt_slices[0]}-{gt_slices[-1]}]" if len(gt_slices) else "[]"
            )
            print(
                f"     F{fid:2d} GT z={gt_range:>10s}  "
                f"IoU={ev['iou']:.4f} Dice={ev['dice']:.4f} "
                f"Point={'HIT' if ev['pointing_game'] else 'MISS'} "
                f"Mass={ev['mass_accuracy']:.4f} "
                f"SlcRec={ev['slice_recall']:.2f} peak={peak_z}"
            )

        with open(met_dir / f"{volume_id}.json", "w") as f:
            json.dump(_to_native(per_volume), f, indent=2)
        torch.cuda.empty_cache()


def save_global(global_records: Dict[str, List[Dict]]):
    for method, records in global_records.items():
        out = ROOT_OUT / method / "localization_metrics.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(_to_native(records), f, indent=2)


def print_summary(global_records: Dict[str, List[Dict]]):
    print(f"\n{'='*70}\nFINAL SUMMARY\n{'='*70}")
    print(f"{'method':<32s} {'#':>4s} {'IoU':>6s} {'Dice':>6s} {'Pt':>5s} {'Mass':>6s} {'SR':>5s}")
    for method, records in global_records.items():
        if not records:
            print(f"{method:<32s}  no records")
            continue
        n = len(records)
        iou = np.mean([r["evaluation"]["iou"] for r in records])
        dice = np.mean([r["evaluation"]["dice"] for r in records])
        pg = np.mean([r["evaluation"]["pointing_game"] for r in records])
        ma = np.mean([r["evaluation"]["mass_accuracy"] for r in records])
        sr = np.mean([r["evaluation"]["slice_recall"] for r in records])
        print(
            f"{method:<32s} {n:4d} {iou:6.4f} {dice:6.4f} {pg:5.2f} {ma:6.4f} {sr:5.2f}"
        )


# ============================================================================
# 12.  CLI
# ============================================================================
def run_pipeline(split, max_samples, device, ct_dir, batch_size, methods):
    print("=" * 70)
    print("Ker-VLJEPA-3B Multi-Method Explainability")
    print("=" * 70)
    print(f"Methods: {methods}")
    print(f"Output:  {ROOT_OUT}")

    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    samples = dataset[split][:max_samples]
    print(f"Processing {len(samples)} samples from '{split}' split\n")

    backbone = load_lejepa_backbone(device)
    model = KerVLJEPA3B(device)

    ROOT_OUT.mkdir(parents=True, exist_ok=True)
    global_records: Dict[str, List[Dict]] = {m: [] for m in methods}

    for i, sample in enumerate(samples):
        print(f"\n### Sample {i+1}/{len(samples)} ###")
        try:
            process_volume(
                sample, model, backbone, ct_dir, batch_size, methods, global_records
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  FAILED: {e}")
            continue
        save_global(global_records)

    save_global(global_records)
    print_summary(global_records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_samples", type=int, default=5)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--ct_volumes_dir", default="local/chestctdataset/")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument(
        "--methods", nargs="+", default=METHODS,
        help=f"Subset of methods to run. Default: all of {METHODS}",
    )
    args = ap.parse_args()
    run_pipeline(
        split=args.split,
        max_samples=args.max_samples,
        device=args.device,
        ct_dir=args.ct_volumes_dir,
        batch_size=args.batch_size,
        methods=args.methods,
    )
