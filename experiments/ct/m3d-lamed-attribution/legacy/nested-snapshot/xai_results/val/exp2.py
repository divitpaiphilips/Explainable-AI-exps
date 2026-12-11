"""
M3D-LaMed-Phi-3-4B Explainability Suite v3 (xai_results2/)
============================================================

Goal
----
Recover voxel-level grounding of report findings WITHOUT going through the
Phi-3 LLM. Every method in `exp.py` / `exp1.py` attributes through the LLM
and produces near-identical heatmaps across different findings on the same
volume (cross-finding Pearson r >= 0.95 for attn_raw, attn_rollout, ig,
chefer_vit; see xai_results1/val/cross_finding.json). That signal is
"where the LLM looks when generating *any* CT report", not finding-specific
grounding.

This file queries the actual text-aligned representations: the patch
features inside the M3D-CLIP vision tower that M3D-LaMed uses as its image
encoder. M3D-CLIP was trained contrastively with (volume, report) pairs,
so individual patch features carry a learned mapping from voxel regions to
clinical-concept directions in the joint embedding space. That alignment
exists nowhere downstream (the mm_projector destroys it via spatial pooling
and the LLM was trained with no spatial supervision).

Methods implemented
-------------------
  M7  MaskCLIP-3D (Zhou et al. 2022, generalised to 3D ViT)
      Patch features V_i in R^768 from the last ViT block (post-CLIP
      mm_vision_proj head, L2-normalised inside encode_image); text feature
      t in R^768 from M3D-CLIP's text encoder for the finding sentence;
      heatmap_i = cosine(V_i, t). Native grid (8, 16, 16) = 2048 tokens,
      then upsample to (32, 256, 256).

  M8  MaskCLIP-3D + V-projection trick
      Same as M7, but in the LAST attention block we replace the attention
      output  out = softmax(QK^T) V  with  out = V . This stops the CLS
      token from absorbing everything and yields sharper per-patch
      localisation. Standard MaskCLIP enhancement.

  M9  Per-clinical-noun Grad-CAM (cheap LLM-side control)
      Same forward as the gradcam_vit baseline in exp.py, but the scalar
      that backprops is log p(target_word | context) for *one* clinical
      noun extracted from the finding (the first nominal token in a short
      hand-crafted list). Tests whether sharpening the LLM-side target
      changes anything. Included as a comparable LLM-side baseline so the
      "ViT-zero-shot beats LLM-conditioned" story is airtight.

  M10 Counterfactual occlusion in input space (3D RISE/Occlusion)
      For each 3D block position in a (Dg x Hg x Wg) coarse occluder grid,
      replace that block of the input volume with a baseline value (zero
      after min-max normalisation = lung-window minimum) and measure the
      drop in CLIP similarity between the volume's CLS feature and the
      text feature. Importance = sim_baseline - sim_occluded. Pure causal
      attribution at the *input* level -- no claim about internal features.
      Direct generalisation of the user's CXR-LLaVA occlusion method to 3D.
      Default grid (8, 16, 16) matches the ViT patch grid for fair
      comparison with M7 / M8.

Evaluation
----------
Identical metrics to exp/exp1 so numbers are directly comparable:
  - voxel-grid IoU at best threshold
  - pointing game (voxel grid)
  - mass_in_mask_ratio (voxel)
  - coarse_iou + coarse_pointing on the native grid
  - lung-conditioned mass-in-mask and pointing
  - cross-finding pairwise Pearson r per (volume, method)

Outputs
-------
  local/3dxai/m3dlamed/xai_results2/<split>/
      heatmaps/<volume>__f<idx>__<method>.nii.gz
      metrics.json
      summary.json
      cross_finding.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Reuse: everything tested already lives in exp.py / exp1.py
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent

_spec_exp = importlib.util.spec_from_file_location("exp", str(_THIS_DIR / "exp.py"))
exp = importlib.util.module_from_spec(_spec_exp)
_spec_exp.loader.exec_module(exp)

_spec_exp1 = importlib.util.spec_from_file_location("exp1", str(_THIS_DIR / "exp1.py"))
exp1 = importlib.util.module_from_spec(_spec_exp1)
_spec_exp1.loader.exec_module(exp1)

M3DLaMed                     = exp.M3DLaMed
preprocess_ct_volume_for_m3d = exp.preprocess_ct_volume_for_m3d
load_ct_volume               = exp.load_ct_volume
DATASET_JSON                 = exp.DATASET_JSON
SEG_DIR                      = exp.SEG_DIR
TARGET_DEPTH                 = exp.TARGET_DEPTH
TARGET_HW                    = exp.TARGET_HW
VIT_GRID                     = exp.VIT_GRID                 # (8, 16, 16)

upsample_to_input_grid       = exp.upsample_to_input_grid
resize_mask                  = exp.resize_mask
iou_at_best_threshold        = exp.iou_at_best_threshold
pointing_game                = exp.pointing_game
mass_in_mask_ratio           = exp.mass_in_mask_ratio
coarse_iou_and_pointing      = exp.coarse_iou_and_pointing
save_heatmap_nii             = exp.save_heatmap_nii
_target_logprob              = exp._target_logprob
_force_eager_attention       = exp._force_eager_attention
_freeze_and_checkpoint       = exp._freeze_and_checkpoint
gradcam_vit_last_block       = exp.gradcam_vit_last_block

derive_lung_mask             = exp1.derive_lung_mask
lung_conditioned_metrics     = exp1.lung_conditioned_metrics
cross_finding_analysis       = exp1.cross_finding_analysis

OUTPUT_ROOT = _THIS_DIR / "xai_results2"
ALL_METHODS = ["maskclip3d", "maskclip3d_vproj", "occlusion_clip",
               "gradcam_word"]

M3D_CLIP_REPO = "GoodBaiBai88/M3D-CLIP"

# A tiny finding-noun extractor. ReXGroundingCT finding sentences are short
# and clinically constrained; we look up the first hit in a curated list
# (covers ~all common findings). If none matches we fall back to the longest
# alphabetical token in the sentence.
_CLINICAL_NOUNS = [
    "nodule", "nodules", "mass", "masses", "consolidation", "opacity",
    "opacities", "atelectasis", "effusion", "effusions", "pneumothorax",
    "pleural", "edema", "emphysema", "fibrosis", "ground-glass",
    "ground glass", "cardiomegaly", "lymphadenopathy", "calcification",
    "calcifications", "bronchiectasis", "cavitation", "cyst", "cysts",
    "thickening", "scarring", "infiltrate", "tumor", "lesion", "lesions",
    "hernia", "aneurysm",
]


def extract_clinical_noun(text: str) -> str:
    low = text.lower()
    for n in _CLINICAL_NOUNS:
        if n in low:
            return n
    # Fallback: longest alpha token
    toks = [t for t in low.replace(",", " ").replace(".", " ").split() if t.isalpha()]
    if not toks:
        return text.strip().split()[0] if text.strip() else "lesion"
    return max(toks, key=len)


# ===========================================================================
# M3D-CLIP wrapper (text encoder + a hook to grab patch features)
# ===========================================================================
class M3DCLIPHelper:
    """
    Loads GoodBaiBai88/M3D-CLIP for two purposes:

      1. Encode finding text into the 768-d joint embedding space.
      2. (Optional) Run the M3D-CLIP vision tower directly and read out
         patch features in the joint space, i.e. *after* the CLIP visual
         projection head. This is what MaskCLIP-3D needs.

    Why both? In M3D-LaMed, the vision tower output is consumed by an
    mm_projector that maps to LLM hidden dim (NOT the CLIP joint space).
    So we cannot reuse M3D-LaMed's `encode_images` for MaskCLIP. We have
    to re-run the volume through the standalone M3D-CLIP visual encoder,
    which crucially keeps the visual_projection head intact.

    Memory: M3D-CLIP is 0.2 B params (3D ViT + BERT). Easily fits.
    """
    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.float32):
        from transformers import AutoModel, AutoTokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        print(f"  loading {M3D_CLIP_REPO} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            M3D_CLIP_REPO,
            model_max_length=512,
            padding_side="right",
            use_fast=False,
            trust_remote_code=True,
        )
        # NOTE: M3D-CLIP's __init__ internally calls
        # `BertModel.from_pretrained(...)`. transformers >= 4.50 wraps the
        # outer `from_pretrained(M3D_CLIP_REPO, ...)` in a meta-device context
        # (via accelerate.init_empty_weights), and the inner BertModel call
        # then trips `check_and_set_device_map` which hard-errors with
        # "You are using from_pretrained with a meta device context manager".
        # `low_cpu_mem_usage=False` and `device_map=` only affect the OUTER
        # call; the inner one is hardcoded inside the remote modeling file
        # and we cannot pass kwargs through.
        #
        # Robust fix: monkey-patch `BertModel.from_pretrained` for the
        # duration of this load so the inner call escapes the meta context
        # via `with torch.device("cpu"):`. We restore the original after.
        from transformers import AutoModel, BertModel  # noqa: F811
        _orig_bert_fp = BertModel.from_pretrained.__func__  # underlying fn

        @classmethod
        def _bert_fp_no_meta(cls, *a, **kw):
            with torch.device("cpu"):
                kw.setdefault("low_cpu_mem_usage", False)
                return _orig_bert_fp(cls, *a, **kw)

        BertModel.from_pretrained = _bert_fp_no_meta

        # transformers >= 4.50 also calls `model._move_missing_keys_from_meta_to_device`
        # at the end of from_pretrained, which references `self.all_tied_weights_keys`.
        # That attribute is set by `PreTrainedModel.__init__` -- but M3DCLIP's
        # custom __init__ does not call super().__init__() in the right order,
        # so the attribute is missing on M3DCLIP instances and the load crashes
        # with `AttributeError: 'M3DCLIP' object has no attribute 'all_tied_weights_keys'`.
        # Patch the method to skip cleanly when that attr is missing.
        from transformers.modeling_utils import PreTrainedModel
        _orig_move = PreTrainedModel._move_missing_keys_from_meta_to_device

        def _safe_move(self, *a, **kw):
            if not hasattr(self, "all_tied_weights_keys"):
                self.all_tied_weights_keys = {}
            return _orig_move(self, *a, **kw)

        PreTrainedModel._move_missing_keys_from_meta_to_device = _safe_move
        try:
            self.model = AutoModel.from_pretrained(
                M3D_CLIP_REPO,
                trust_remote_code=True,
                dtype=dtype,
                low_cpu_mem_usage=False,
            ).to(self.device).eval()
        finally:
            BertModel.from_pretrained = classmethod(_orig_bert_fp)
            PreTrainedModel._move_missing_keys_from_meta_to_device = _orig_move
        for p in self.model.parameters():
            p.requires_grad_(False)

        # ---- Patch BertEmbeddings to work with newer transformers. ----
        # The M3D-CLIP checkpoint overwrites BertEmbeddings.position_embeddings
        # with a smaller weight tensor than bert-base-uncased's default 512.
        # `load_state_dict` replaces the underlying tensor but does NOT update
        # the `num_embeddings` attribute, so we must check the actual weight
        # shape. We also delete the token_type_ids buffer so the embeddings
        # forward falls back to creating a zeros tensor matching input shape.
        be = self.model.language_encoder.embeddings
        if hasattr(be, "token_type_ids"):
            try:
                del be.token_type_ids
            except (AttributeError, KeyError):
                if "token_type_ids" in be._buffers:
                    del be._buffers["token_type_ids"]
            print("  [BertEmbeddings] removed token_type_ids buffer")

        # Use the ACTUAL weight shape, not the cached num_embeddings.
        true_pos_len = int(be.position_embeddings.weight.shape[0])
        # Update the module attribute so future code sees the right value.
        be.position_embeddings.num_embeddings = true_pos_len
        # Trim the position_ids buffer to match.
        if be.position_ids.shape[-1] != true_pos_len:
            be.position_ids = be.position_ids[:, :true_pos_len].contiguous()
        self._bert_max_len = true_pos_len
        print(f"  [BertEmbeddings] position_embeddings actual size: {true_pos_len}")
        print(f"  [BertEmbeddings] effective max sequence length: {self._bert_max_len}")

        # ---- Diagnostic: report device + dtype of key BERT tensors. ----
        # If anything is on `meta`, embedding lookups crash with CUDA OOB at
        # index 0. Force-materialize on real device.
        for name, t in [
            ("word_embeddings.weight", be.word_embeddings.weight),
            ("position_embeddings.weight", be.position_embeddings.weight),
            ("token_type_embeddings.weight", be.token_type_embeddings.weight),
            ("position_ids buffer", be.position_ids),
        ]:
            print(f"    {name}: shape={tuple(t.shape)} dtype={t.dtype} device={t.device}")
            if t.device.type == "meta":
                raise RuntimeError(
                    f"BERT tensor {name} is on meta device after load -- "
                    f"the M3D-CLIP load failed to materialise weights.")
        # Make sure everything is on self.device.
        self.model.language_encoder = self.model.language_encoder.to(self.device)
        be.position_ids = be.position_ids.to(self.device)

        # Locate the 3D ViT inside M3D-CLIP. The HF code names it
        # `vision_encoder` (the ViT itself) and the joint-space projection is
        # `mm_vision_proj` on the top-level model. encode_image() applies
        # mm_vision_proj + F.normalize internally so we never call them by
        # hand.
        self.vit = self._find_vit()
        # Joint-space dim is set in M3DCLIPConfig.hidden_size (768).
        self.joint_dim = int(getattr(self.model.config, "hidden_size", 768))
        n_blocks = len(self.vit.blocks) if hasattr(self.vit, "blocks") else "?"
        print(f"    M3D-CLIP ViT blocks: {n_blocks}, joint dim: {self.joint_dim}")

    def _find_vit(self):
        m = self.model
        for path in (("vision_encoder", "vit"), ("vision_encoder",),
                     ("visual",), ("image_encoder", "vit"),
                     ("image_encoder",)):
            obj = m
            for p in path:
                obj = getattr(obj, p, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "blocks"):
                return obj
        # Fall back: search modules
        for _, mod in m.named_modules():
            if hasattr(mod, "blocks") and "ViT" in mod.__class__.__name__:
                return mod
        raise RuntimeError("Could not locate M3D-CLIP 3D ViT.")

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """Returns a (1, joint_dim) text feature.

        We bypass M3DCLIP.encode_text -> BertModel.forward entirely because
        transformers >= 4.50 has decorator-stack issues that produce CUDA
        index-out-of-bounds errors with this checkpoint. Instead we run the
        BertEmbeddings + BertEncoder manually with explicit safe position_ids,
        then apply the joint-space projection and L2-normalisation ourselves.
        """
        max_len = int(getattr(self, "_bert_max_len", 128))
        tok = self.tokenizer(text, max_length=max_len, truncation=True,
                             padding="max_length", return_tensors="pt")
        input_ids = tok["input_ids"].to(self.device)
        attn = tok["attention_mask"].to(self.device)
        B, L = input_ids.shape

        bert = self.model.language_encoder
        be = bert.embeddings

        # Manually build embeddings: word + token_type(0) + position
        word_emb = be.word_embeddings(input_ids)                     # (B, L, H)
        position_ids = torch.arange(L, device=self.device).unsqueeze(0)  # (1, L)
        pos_emb = be.position_embeddings(position_ids)               # (1, L, H)
        tt_ids = torch.zeros((B, L), dtype=torch.long, device=self.device)
        tt_emb = be.token_type_embeddings(tt_ids)                    # (B, L, H)
        embeddings = word_emb + pos_emb + tt_emb
        embeddings = be.LayerNorm(embeddings)
        # Skip dropout (eval mode anyway).

        # Build extended attention mask (additive, -inf on pad positions).
        ext_mask = attn[:, None, None, :].to(dtype=embeddings.dtype)
        ext_mask = (1.0 - ext_mask) * torch.finfo(embeddings.dtype).min

        # Run the encoder. Different transformers versions return tuple or
        # BaseModelOutput; handle both.
        enc_out = bert.encoder(embeddings, attention_mask=ext_mask)
        if hasattr(enc_out, "last_hidden_state"):
            last_hidden = enc_out.last_hidden_state
        elif isinstance(enc_out, tuple):
            last_hidden = enc_out[0]
        else:
            last_hidden = enc_out

        text_feats = self.model.mm_language_proj(last_hidden)        # (B, L, D)
        text_feats = torch.nn.functional.normalize(text_feats, dim=-1)
        return text_feats[:, 0].float()                              # (1, D)

    # -------------- patch-feature extractors ---------------------------------
    @torch.no_grad()
    def patch_features_clip(
        self,
        volume_pt: torch.Tensor,
        vproj_last_block: bool = False,
    ) -> torch.Tensor:
        """
        Run M3D-CLIP's 3D ViT on `volume_pt` and return (1, 2048, 768) patch
        features in the joint embedding space (post mm_vision_proj, already
        L2-normalised by encode_image).

        If `vproj_last_block` is True, swap the last attention block's
        Attn(@V) for V (MaskCLIP V2 trick).

        Implementation notes
        --------------------
        The MONAI ViT used here returns either:
          - hidden states (B, N+1, D) including CLS, or
          - a list of intermediate hidden states.
        We monkey-patch only the LAST SABlock when vproj_last_block=True
        and restore on exit.
        """
        unpatch = []
        if vproj_last_block:
            last_blk = self.vit.blocks[-1]
            sab = last_blk.attn
            if not hasattr(sab, "_exp2_orig_fwd"):
                sab._exp2_orig_fwd = sab.forward

                def _vproj_forward(x, _sab=sab):
                    output = _sab.input_rearrange(_sab.qkv(x))
                    _, _, v = output[0], output[1], output[2]
                    # Skip attention reweighting: out = V
                    out = _sab.out_rearrange(v)
                    out = _sab.out_proj(out)
                    out = _sab.drop_output(out)
                    return out

                sab.forward = _vproj_forward
                unpatch.append((sab,))

        try:
            # encode_image returns (B, N+1, joint_dim) already L2-normalised.
            # We do NOT renormalize.
            feats = self.model.encode_image(volume_pt.to(self.dtype))
            n_patches = VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2]
            if feats.shape[1] == n_patches + 1:
                patches = feats[:, 1:, :].float()
            elif feats.shape[1] == n_patches:
                patches = feats.float()
            else:
                # Unexpected layout -- log and return as-is for the caller to
                # handle via shape assertion.
                print(f"  WARNING: M3D-CLIP returned shape {tuple(feats.shape)},"
                      f" expected last dim = {n_patches} or {n_patches + 1}")
                patches = feats.float()
            return patches
        finally:
            for (sab,) in unpatch:
                if hasattr(sab, "_exp2_orig_fwd"):
                    sab.forward = sab._exp2_orig_fwd
                    del sab._exp2_orig_fwd


# ===========================================================================
# M7 / M8: MaskCLIP-3D heatmaps
# ===========================================================================
def maskclip_3d(
    clip: M3DCLIPHelper,
    volume_pt: torch.Tensor,
    target_text: str,
    vproj_last_block: bool = False,
) -> np.ndarray:
    """
    Returns a (8, 16, 16) heatmap of cosine-similarity between each ViT
    patch feature (in CLIP joint space) and the text embedding of
    `target_text`. No LLM involvement. No gradients.
    """
    with torch.no_grad():
        patches = clip.patch_features_clip(volume_pt, vproj_last_block)   # (1, 2048, D)
        text = clip.encode_text(target_text)                              # (1, D)
        # Both already L2-normalised, so dot product = cosine similarity.
        sims = (patches * text.unsqueeze(1)).sum(dim=-1).squeeze(0)       # (2048,)
        # Keep negatives -> shifted later by normalisation. We don't ReLU
        # because the joint-space sign carries information; ReLU happens
        # naturally in upsample_to_input_grid (min-max).
        n_patches = VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2]
        if sims.numel() != n_patches:
            # Shouldn't happen; surface loudly.
            raise RuntimeError(
                f"maskclip_3d expected {n_patches} patches, got {sims.numel()}"
            )
        grid = sims.float().cpu().numpy().reshape(VIT_GRID)
    return grid


# ===========================================================================
# M10: Counterfactual occlusion in input space (3D RISE/Occlusion)
# ===========================================================================
def occlusion_clip_3d(
    clip: M3DCLIPHelper,
    volume_pt: torch.Tensor,                # (1, 1, 32, 256, 256), [0, 1]
    target_text: str,
    grid: Tuple[int, int, int] = VIT_GRID,  # (Dg, Hg, Wg) occluder grid
    baseline: float = 0.0,
) -> np.ndarray:
    """
    For each cell of an (Dg x Hg x Wg) occluder grid, replace the corresponding
    3D block of the volume with `baseline` (default 0 = lung-window minimum
    after the [0, 1] min-max normalisation done in preprocess_ct_volume_for_m3d)
    and measure the drop in CLIP similarity between the CLS feature of the
    volume and the finding text. Importance = sim_unoccluded - sim_occluded.

    Total cost: 1 + Dg*Hg*Wg forward passes through M3D-CLIP's vision tower.
    For grid (8, 16, 16) that's 2049 forwards. ~5-7 minutes per finding on a
    16 GB GPU. Reduce `grid` for faster runs (e.g. (4, 8, 8) -> 257 forwards).
    """
    Dg, Hg, Wg = grid
    D, H, W = TARGET_DEPTH, TARGET_HW, TARGET_HW
    if not (D % Dg == 0 and H % Hg == 0 and W % Wg == 0):
        raise ValueError(
            f"Occluder grid {grid} does not evenly divide volume {(D, H, W)}")
    bd, bh, bw = D // Dg, H // Hg, W // Wg

    with torch.no_grad():
        text = clip.encode_text(target_text)                          # (1, D)
        # Baseline similarity using CLS feature
        feats0 = clip.model.encode_image(volume_pt.to(clip.dtype))    # (1, N+1, D)
        cls0 = feats0[:, 0, :].float()                                # (1, D)
        sim0 = float((cls0 * text).sum().item())

        importance = np.zeros(grid, dtype=np.float32)
        for zi in range(Dg):
            for yi in range(Hg):
                for xi in range(Wg):
                    occ = volume_pt.clone()
                    occ[:, :,
                        zi * bd:(zi + 1) * bd,
                        yi * bh:(yi + 1) * bh,
                        xi * bw:(xi + 1) * bw] = baseline
                    feats = clip.model.encode_image(occ.to(clip.dtype))
                    cls = feats[:, 0, :].float()
                    sim = float((cls * text).sum().item())
                    importance[zi, yi, xi] = sim0 - sim
            # Free transient activations every depth-slab.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return importance


# ===========================================================================
# M9: Per-clinical-noun Grad-CAM (LLM-side control)
# ===========================================================================
def gradcam_word(
    model: M3DLaMed,
    volume_pt: torch.Tensor,
    finding_text: str,
) -> Tuple[np.ndarray, str]:
    """
    Run the existing gradcam_vit_last_block but with the scalar reduced to
    log p of a single clinical-noun token sequence rather than the whole
    finding sentence. Returns (heatmap, noun_used).
    """
    noun = extract_clinical_noun(finding_text)
    grid = gradcam_vit_last_block(model, volume_pt, noun)
    return grid, noun


# ===========================================================================
# Driver
# ===========================================================================
def run_one_volume(
    model: M3DLaMed,
    clip: M3DCLIPHelper,
    sample: Dict,
    methods: List[str],
    out_dir: Path,
    ct_volumes_dir: Optional[str],
    occlusion_grid: Tuple[int, int, int] = VIT_GRID,
) -> Tuple[List[Dict], Dict[str, Dict[str, np.ndarray]]]:
    volume_name = sample["name"]
    findings: Dict[str, str] = sample["findings"]
    print(f"\n{'=' * 60}\n[{volume_name}] findings={len(findings)}")

    try:
        vol_hu = load_ct_volume(volume_name, ct_volumes_dir)
    except Exception as e:
        print(f"  ERROR loading volume: {e}")
        return [], {}

    vol_in = preprocess_ct_volume_for_m3d(vol_hu)
    volume_pt = torch.from_numpy(vol_in).unsqueeze(0).to(
        device=model.device, dtype=model.dtype)
    print(f"  preprocessed -> {vol_in.shape}")

    lung = derive_lung_mask(vol_in[0].astype(np.float32))
    print(f"  lung mask voxels: {int(lung.sum())} "
          f"({100 * lung.mean():.1f}% of volume)")

    seg_path = SEG_DIR / volume_name
    seg_arr = None
    if seg_path.exists():
        seg_arr = nib.load(str(seg_path)).get_fdata()

    grids_per_finding: Dict[str, Dict[str, np.ndarray]] = {}
    results: List[Dict] = []

    # Pre-encode the volume through M3D-CLIP once for the maskclip3d variants.
    volume_pt_clip = volume_pt.to(clip.device, dtype=clip.dtype)

    for f_idx, f_text in findings.items():
        print(f"\n  -- finding {f_idx}: {f_text[:70]}...")
        fmetrics: Dict = {"finding_text": f_text}

        gt_mask = None
        if seg_arr is not None and int(f_idx) < seg_arr.shape[0]:
            gt_mask = resize_mask(seg_arr[int(f_idx)])
            fmetrics["gt_voxels_resampled"] = int(gt_mask.sum())

        per_method_grid: Dict[str, np.ndarray] = {}

        for method in methods:
            print(f"     [{method}] ", end="", flush=True)
            try:
                if method == "maskclip3d":
                    grid = maskclip_3d(clip, volume_pt_clip, f_text,
                                       vproj_last_block=False)
                elif method == "maskclip3d_vproj":
                    grid = maskclip_3d(clip, volume_pt_clip, f_text,
                                       vproj_last_block=True)
                elif method == "occlusion_clip":
                    grid = occlusion_clip_3d(clip, volume_pt_clip, f_text,
                                             grid=occlusion_grid)
                elif method == "gradcam_word":
                    grid, noun = gradcam_word(model, volume_pt, f_text)
                    fmetrics.setdefault("gradcam_word_noun", noun)
                else:
                    print(f"unknown {method}")
                    continue

                heatmap = upsample_to_input_grid(grid)
                tag = (f"{volume_name.replace('.nii.gz', '')}"
                       f"__f{f_idx}__{method}")
                save_heatmap_nii(heatmap, out_dir / "heatmaps" / f"{tag}.nii.gz")
                per_method_grid[method] = grid

                m: Dict = {"grid_shape": list(grid.shape)}
                if gt_mask is not None:
                    iou, best_t = iou_at_best_threshold(heatmap, gt_mask)
                    m["iou_best"] = iou
                    m["iou_best_threshold"] = best_t
                    m["pointing_game"] = pointing_game(heatmap, gt_mask)
                    m["mass_in_mask_ratio"] = mass_in_mask_ratio(heatmap, gt_mask)
                    c_iou, c_thr, c_pg = coarse_iou_and_pointing(grid, gt_mask)
                    m["coarse_iou_best"] = c_iou
                    m["coarse_iou_best_threshold"] = c_thr
                    m["coarse_pointing_game"] = c_pg
                    lung_m = lung_conditioned_metrics(heatmap, gt_mask, lung)
                    m.update(lung_m)

                fmetrics[method] = m
                if "iou_best" in m:
                    print(
                        f"IoU={m['iou_best']:.3f} pt={m['pointing_game']:.0f} "
                        f"cIoU={m['coarse_iou_best']:.3f} "
                        f"cPt={m['coarse_pointing_game']:.0f} "
                        f"mratio={m['mass_in_mask_ratio']:.2f} "
                        f"mratio_lung={m.get('mass_in_mask_ratio_lung', float('nan')):.2f}"
                    )
                else:
                    print("(no GT mask)")
            except Exception as e:
                import traceback; traceback.print_exc()
                fmetrics[method] = {"error": str(e)}
                print(f"ERROR: {e}")

        grids_per_finding[f_idx] = per_method_grid
        results.append({"volume": volume_name, "finding_idx": f_idx, **fmetrics})
        torch.cuda.empty_cache()

    return results, grids_per_finding


def aggregate(per_sample: List[Dict], methods: List[str]) -> Dict:
    keys = ("iou_best", "pointing_game", "mass_in_mask_ratio",
            "coarse_iou_best", "coarse_pointing_game",
            "mass_in_mask_ratio_lung", "pointing_game_lung")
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
            return {"n": int(len(xs)),
                    "mean": float(xs.mean()),
                    "std": float(xs.std(ddof=1)) if len(xs) > 1 else 0.0,
                    "median": float(np.median(xs))}

        summary[method] = {k: stat(buckets[k]) for k in keys}
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--max_samples", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--clip_device", default=None,
                   help="Device for M3D-CLIP (default: same as --device).")
    p.add_argument("--ct_volumes_dir", default=None)
    p.add_argument("--methods", nargs="+", default=ALL_METHODS)
    p.add_argument("--occlusion_grid", type=int, nargs=3, default=list(VIT_GRID),
                   metavar=("D", "H", "W"),
                   help="Occluder grid for occlusion_clip. Default (8,16,16) = 2049 "
                        "forwards/finding (~5-7 min). Try (4 8 8) for ~30 sec.")
    args = p.parse_args()

    print("=" * 70)
    print("M3D-LaMed XAI Suite v3 (MaskCLIP-3D + V-proj + per-noun Grad-CAM)")
    print("=" * 70)
    print(f"methods = {args.methods}")

    out_dir = OUTPUT_ROOT / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    samples = dataset[args.split][:args.max_samples]
    print(f"processing {len(samples)} samples from '{args.split}'")

    # Load M3D-LaMed only if a gradcam method is requested.
    needs_lamed = any(m in ("gradcam_word",) for m in args.methods)
    model = None
    if needs_lamed:
        model = M3DLaMed(device=args.device)
        _force_eager_attention(model)
        _freeze_and_checkpoint(model)
    else:
        # Minimal stub so signatures work
        class _Stub:
            device = torch.device(args.device); dtype = torch.bfloat16
        model = _Stub()

    clip = M3DCLIPHelper(device=args.clip_device or args.device,
                         dtype=torch.float32)

    all_records: List[Dict] = []
    grids_by_volume: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for s in samples:
        rs, grids = run_one_volume(
            model, clip, s, args.methods, out_dir,
            ct_volumes_dir=args.ct_volumes_dir,
            occlusion_grid=tuple(args.occlusion_grid),
        )
        all_records.extend(rs)
        if grids:
            grids_by_volume[s["name"]] = grids
        with open(out_dir / "metrics.json", "w") as f:
            json.dump({"per_finding": all_records,
                       "summary": aggregate(all_records, args.methods)},
                      f, indent=2)

    summary = aggregate(all_records, args.methods)

    # Cross-finding analysis (uses the saved grids in memory).
    # exp1.cross_finding_analysis iterates over ALL_METHODS from exp1; we
    # patch its expectation by passing only ours via the same data shape and
    # calling it with our method list. The function reads ALL_METHODS from
    # its own module, so to be safe we reimplement the per-method loop here
    # over OUR method list.
    cross = _cross_finding_local(grids_by_volume, args.methods)

    with open(out_dir / "summary.json", "w") as f:
        json.dump({"config": vars(args), "summary": summary,
                   "cross_finding": cross["summary"]}, f, indent=2)
    with open(out_dir / "cross_finding.json", "w") as f:
        json.dump(cross, f, indent=2)

    print(f"\nDone. metrics.json:        {out_dir / 'metrics.json'}")
    print(f"      summary.json:        {out_dir / 'summary.json'}")
    print(f"      cross_finding.json:  {out_dir / 'cross_finding.json'}\n")
    for method, s in summary.items():
        line = [method]
        for k in ("iou_best", "pointing_game", "coarse_iou_best",
                  "coarse_pointing_game", "mass_in_mask_ratio_lung"):
            v = s.get(k)
            if v:
                line.append(f"{k}={v['mean']:.3f}±{v['std']:.3f}(n={v['n']})")
        print("  " + "  ".join(line))
    print()
    print("cross-finding pairwise Pearson r (lower = more finding-specific):")
    for method, st in cross["summary"].items():
        r = st.get("mean_pearson_r")
        d = st.get("mean_argmax_dist_norm")
        if r is not None:
            print(f"  {method:18s}  r={r:+.3f}  argmax_d={d:.3f}  n={st['n_pairs']}")


def _cross_finding_local(
    grids_by_volume: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    methods: List[str],
) -> Dict:
    """Local copy of exp1.cross_finding_analysis but iterating over OUR
    method list (exp1 hardcodes its own ALL_METHODS)."""
    per_volume_records: List[Dict] = []
    method_corrs: Dict[str, List[float]] = {m: [] for m in methods}
    method_dists: Dict[str, List[float]] = {m: [] for m in methods}

    for volume, by_finding in grids_by_volume.items():
        finding_ids = sorted(by_finding.keys())
        if len(finding_ids) < 2:
            continue
        rec = {"volume": volume, "n_findings": len(finding_ids), "methods": {}}
        for method in methods:
            grids = [by_finding[fi].get(method) for fi in finding_ids]
            valid_idx = [k for k, g in enumerate(grids) if g is not None]
            if len(valid_idx) < 2:
                continue
            shape = grids[valid_idx[0]].shape
            max_dist = float(np.linalg.norm(np.array(shape) - 1))
            corrs, dists = [], []
            for a in range(len(valid_idx)):
                for b in range(a + 1, len(valid_idx)):
                    i, j = valid_idx[a], valid_idx[b]
                    gi, gj = grids[i].flatten(), grids[j].flatten()
                    si, sj = gi.std(), gj.std()
                    if si > 1e-9 and sj > 1e-9:
                        r = float(np.corrcoef(gi, gj)[0, 1])
                    else:
                        r = float("nan")
                    am_i = np.array(np.unravel_index(grids[i].argmax(), grids[i].shape))
                    am_j = np.array(np.unravel_index(grids[j].argmax(), grids[j].shape))
                    d = float(np.linalg.norm(am_i - am_j) / max(max_dist, 1e-8))
                    corrs.append(r); dists.append(d)
            valid = [c for c in corrs if not np.isnan(c)]
            rec["methods"][method] = {
                "mean_pairwise_pearson_r": float(np.mean(valid)) if valid else None,
                "mean_pairwise_argmax_dist_norm": float(np.mean(dists)) if dists else None,
                "n_pairs": len(corrs),
            }
            method_corrs[method].extend(valid)
            method_dists[method].extend(dists)
        per_volume_records.append(rec)

    summary = {}
    for method in methods:
        c = method_corrs.get(method, [])
        d = method_dists.get(method, [])
        summary[method] = {
            "n_pairs": len(c),
            "mean_pearson_r":  float(np.mean(c)) if c else None,
            "median_pearson_r": float(np.median(c)) if c else None,
            "std_pearson_r":   float(np.std(c, ddof=1)) if len(c) > 1 else None,
            "mean_argmax_dist_norm":   float(np.mean(d)) if d else None,
            "median_argmax_dist_norm": float(np.median(d)) if d else None,
        }
    return {"per_volume": per_volume_records, "summary": summary}


if __name__ == "__main__":
    main()
