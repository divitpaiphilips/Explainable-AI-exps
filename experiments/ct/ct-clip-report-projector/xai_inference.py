"""
xai_inference.py
================

Finding-specific XAI for the CustomVLM (CT-CLIP -> PoolingProjector -> Qwen2.5
frozen LLM). Generates a report, identifies finding tokens, then runs four
attribution methods, each producing a *per-finding* 3D heatmap.

Methods
-------
  1. cross_attn_lastK
        Mean of LLM cross-attention from finding-token rows to the 1728
        visual-token columns, restricted to the last K layers (default 8) and
        averaged over heads.  Fast, fully faithful (LLM is frozen + text-only,
        so all image info flows through these visual tokens).

  2. attn_rollout
        Abnar & Zuidema (2020) attention rollout, restricted to visual columns.
        Captures multi-hop attention paths.

  3. grad_x_attn   (Chefer-lite, CVPR 2021)
        For each layer, A_l * grad(target log-prob)/grad(A_l), clipped to >=0,
        averaged over heads, summed across the last K layers.  Rows = finding
        tokens, columns = visual tokens.

  4. visual_input_gradient
        d(target log-prob)/d(visual_embed) ; L2 over channels per visual token.
        Pure input saliency on the visual stream.

Output layout
-------------
    {out_root}/{image_id}/
        report.txt
        findings.json                       # list of {name, char_span, token_ids}
        cross_attn_lastK/{finding}.npy      # (12,12,12) heatmap, [0,1]
        cross_attn_lastK/{finding}.nii.gz   # heatmap upsampled to volume shape
        cross_attn_lastK/{finding}_mip.png  # axial MIP overlay (if matplotlib)
        attn_rollout/...
        grad_x_attn/...
        visual_input_gradient/...

Usage
-----
    python xai_inference.py \
        --projector_ckpt projector_ckpts/projector_latest.pt \
        --split val --max_samples 5

Notes
-----
* Requires the projector to have been trained -- attribution on a random
  projector is meaningless.
* Faithfulness control: pass --cross_finding_control to compute pairwise
  Pearson r between heatmaps of different findings on the same volume.
  Low r (< 0.6) demonstrates that heatmaps are finding-specific.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from customvlm import (
    CustomVLM,
    SYSTEM_PROMPT,
    USER_PROMPT,
    DATASET_JSON,
    POOL_GRID,
    preprocess_volume_for_ctclip,
)

# load_ct_volume comes via m3dlamed re-export inside customvlm
_spec = importlib.util.spec_from_file_location(
    "threedvlm", str(_THIS_DIR.parent / "m3dlamed" / "m3dlamed.py")
)
threedvlm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(threedvlm)
load_ct_volume = threedvlm.load_ct_volume

try:
    import nibabel as nib
    _HAS_NIB = True
except Exception:
    _HAS_NIB = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False


# ============================================================================
# Finding keywords (chest-CT / CT-RATE common findings).  Map keyword variants
# -> a canonical finding name used as folder name.
# ============================================================================
FINDING_KEYWORDS: Dict[str, List[str]] = {
    "nodule":              ["nodule", "nodules", "nodular"],
    "mass":                ["mass", "masses", "tumor", "tumour", "neoplasm"],
    "consolidation":       ["consolidation", "consolidations"],
    "ground_glass":        ["ground glass", "ground-glass", "ggo"],
    "atelectasis":         ["atelectasis", "atelectatic"],
    "pleural_effusion":    ["pleural effusion", "effusion", "pleural fluid"],
    "pericardial_effusion":["pericardial effusion"],
    "pneumothorax":        ["pneumothorax"],
    "emphysema":           ["emphysema", "emphysematous"],
    "bronchiectasis":      ["bronchiectasis", "bronchiectatic"],
    "fibrosis":            ["fibrosis", "fibrotic", "scarring", "scar"],
    "calcification":       ["calcific", "calcified", "calcification"],
    "cyst":                ["cyst", "cystic", "bulla", "bullae", "bleb"],
    "lymphadenopathy":     ["lymphadenopathy", "lymphadenopathies",
                            "enlarged lymph node", "lymph node enlargement"],
    "cardiomegaly":        ["cardiomegaly"],
    "pleural_thickening":  ["pleural thickening"],
    "hiatal_hernia":       ["hiatal hernia", "hiatus hernia"],
    "aortic_calcification":["aortic calcification", "aortic atherosclerosis"],
    "coronary_calcification":["coronary calcification", "coronary atherosclerosis"],
    "edema":               ["edema", "oedema", "edematous"],
    "thyroid":             ["thyroid"],
}


def find_finding_token_spans(
    report_text: str,
    generated_ids: List[int],
    tokenizer,
) -> List[Dict]:
    """Detect findings in report_text and map keyword char-spans to generated-token
    indices.  Returns a list of dicts:
        {"name": str, "keyword": str, "char_span": [s,e], "token_idx": [int,...]}
    """
    if not generated_ids:
        return []
    # Re-tokenize the cleaned report text with the same tokenizer to get char->token offsets.
    enc = tokenizer(report_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]  # list of (s, e)
    text_lower = report_text.lower()

    findings = []
    for name, keywords in FINDING_KEYWORDS.items():
        for kw in keywords:
            for m in re.finditer(re.escape(kw.lower()), text_lower):
                cs, ce = m.start(), m.end()
                tok_idx = [i for i, (s, e) in enumerate(offsets) if s < ce and e > cs]
                if not tok_idx:
                    continue
                findings.append({
                    "name": name,
                    "keyword": kw,
                    "char_span": [cs, ce],
                    "token_idx": tok_idx,
                })
                break  # one canonical hit per keyword variant
    # Dedup by (name, char_span)
    seen = set()
    uniq = []
    for f in findings:
        key = (f["name"], tuple(f["char_span"]))
        if key in seen:
            continue
        seen.add(key); uniq.append(f)
    return uniq


# ============================================================================
# Teacher-forced forward pass (used by gradient + attention methods).
# ============================================================================
def _build_teacher_forced_inputs(
    model: CustomVLM,
    volume_npy: np.ndarray,
    report_text: str,
    spacing_zxy: Optional[Tuple[float, float, float]] = None,
) -> Dict:
    """Run vision tower + projector, build inputs_embeds = prefix + visual + suffix + report.
    Returns a dict with everything needed by XAI methods, including a *visual_embeds*
    leaf tensor (requires_grad set externally).
    """
    visual_emb, pool_grid = model.encode_volume(volume_npy, spacing_zxy=spacing_zxy)  # (1,N,d)
    prefix_ids, suffix_ids = model._build_prompt_segments()
    device = model.llm_device

    embed_layer = model.llm.get_input_embeddings()
    prefix_emb = embed_layer(prefix_ids).unsqueeze(0)
    suffix_emb = embed_layer(suffix_ids).unsqueeze(0)

    # Encode the model-generated report so token positions match the generation step indices.
    rep_ids = model.tokenizer(report_text, return_tensors="pt",
                              add_special_tokens=False).input_ids.to(device)
    report_emb = embed_layer(rep_ids)

    Lp = prefix_emb.shape[1]; Nv = visual_emb.shape[1]; Ls = suffix_emb.shape[1]
    vis_start, vis_end = Lp, Lp + Nv
    rep_start = Lp + Nv + Ls

    return {
        "visual_emb": visual_emb,                 # (1,Nv,d), bf16, requires_grad=False by default
        "prefix_emb": prefix_emb,                 # (1,Lp,d)
        "suffix_emb": suffix_emb,                 # (1,Ls,d)
        "report_emb": report_emb,                 # (1,Lr,d)
        "rep_ids":     rep_ids[0],                # (Lr,)
        "vis_start":   vis_start,
        "vis_end":     vis_end,
        "rep_start":   rep_start,
        "pool_grid":   pool_grid,
    }


def _run_teacher_forced(model: CustomVLM, parts: Dict,
                        output_attentions: bool = False):
    inputs_embeds = torch.cat(
        [parts["prefix_emb"], parts["visual_emb"], parts["suffix_emb"], parts["report_emb"]],
        dim=1,
    )
    out = model.llm(
        inputs_embeds=inputs_embeds,
        use_cache=False,
        output_attentions=output_attentions,
    )
    return out


def _target_logprob(logits: torch.Tensor, rep_start: int,
                    rep_ids: torch.Tensor, finding_tok_idx: List[int]) -> torch.Tensor:
    """Sum of log-prob of the target finding tokens (under teacher forcing).
    The logit at position p predicts the token at p+1, so for report token at
    absolute position (rep_start + k), use logit at (rep_start + k - 1).
    """
    logp = F.log_softmax(logits.float(), dim=-1)
    total = []
    for k in finding_tok_idx:
        if k >= rep_ids.shape[0]:
            continue
        pos = rep_start + k - 1
        if pos < 0:
            continue
        tok_id = int(rep_ids[k].item())
        total.append(logp[0, pos, tok_id])
    if not total:
        return logits.sum() * 0.0
    return torch.stack(total).sum()


# ============================================================================
# XAI methods.  Each takes:
#   model, parts, finding_tok_idx (token indices INSIDE the generated report)
# and returns a numpy heatmap of shape pool_grid (12,12,12), normalized to [0,1].
# ============================================================================
def _normalize_to_grid(vec_visual: np.ndarray, grid: Tuple[int, int, int]) -> np.ndarray:
    h = vec_visual.reshape(grid).astype(np.float32)
    lo, hi = float(h.min()), float(h.max())
    if hi > lo:
        h = (h - lo) / (hi - lo)
    return h


def xai_cross_attn_lastK(model: CustomVLM, parts: Dict, finding_tok_idx: List[int],
                         last_k: int = 8) -> np.ndarray:
    with torch.no_grad():
        out = _run_teacher_forced(model, parts, output_attentions=True)
    layer_attns = out.attentions[-last_k:]
    vs, ve = parts["vis_start"], parts["vis_end"]
    rep_start = parts["rep_start"]
    rows = [rep_start + k for k in finding_tok_idx]
    # mean over selected layers and heads, then over finding rows
    stacked = torch.stack([la[0].mean(dim=0) for la in layer_attns], dim=0)  # (K,L,L)
    A = stacked.mean(dim=0)                                                  # (L,L)
    attn = A[rows, vs:ve].mean(dim=0).float().cpu().numpy()                  # (Nv,)
    return _normalize_to_grid(attn, parts["pool_grid"])


def xai_attn_rollout(model: CustomVLM, parts: Dict, finding_tok_idx: List[int],
                     last_k: int = 8) -> np.ndarray:
    """Abnar rollout on the last K layers (full rollout over all layers is
    prohibitive for long sequences). With residual: R = prod_l 0.5*(I + A_l_mean_heads).
    Then take rows = finding tokens, cols = visual tokens.
    """
    with torch.no_grad():
        out = _run_teacher_forced(model, parts, output_attentions=True)
    layer_attns = out.attentions[-last_k:]
    L = layer_attns[0].shape[-1]
    R = torch.eye(L, device=layer_attns[0].device, dtype=torch.float32)
    for la in layer_attns:
        A = la[0].mean(dim=0).float()                            # (L,L)
        A = A + torch.eye(L, device=A.device, dtype=A.dtype)
        A = A / (A.sum(dim=-1, keepdim=True) + 1e-9)
        R = A @ R
    vs, ve = parts["vis_start"], parts["vis_end"]
    rep_start = parts["rep_start"]
    rows = [rep_start + k for k in finding_tok_idx]
    attn = R[rows, vs:ve].mean(dim=0).cpu().numpy()
    return _normalize_to_grid(attn, parts["pool_grid"])


def xai_grad_x_attn(model: CustomVLM, parts: Dict, finding_tok_idx: List[int],
                    last_k: int = 8) -> np.ndarray:
    """Chefer-lite: average over last K layers of clamp_pos(A * dL/dA), mean heads.
    L = sum log-prob of finding tokens under teacher forcing.
    """
    # Force grad on visual embed so the graph carries to attention weights.
    parts["visual_emb"] = parts["visual_emb"].detach().clone().requires_grad_(True)
    out = _run_teacher_forced(model, parts, output_attentions=True)
    layer_attns = out.attentions[-last_k:]
    target = _target_logprob(out.logits, parts["rep_start"], parts["rep_ids"],
                             finding_tok_idx)
    grads = torch.autograd.grad(target, list(layer_attns), retain_graph=False)
    vs, ve = parts["vis_start"], parts["vis_end"]
    rep_start = parts["rep_start"]
    rows = [rep_start + k for k in finding_tok_idx]

    acc = None
    for A, gA in zip(layer_attns, grads):
        rel = (A * gA).clamp(min=0).mean(dim=1)[0]               # mean heads -> (L,L)
        contrib = rel[rows, vs:ve].mean(dim=0).float()           # (Nv,)
        acc = contrib if acc is None else acc + contrib
    attn = acc.detach().cpu().numpy()
    return _normalize_to_grid(attn, parts["pool_grid"])


def xai_visual_input_gradient(model: CustomVLM, parts: Dict,
                              finding_tok_idx: List[int]) -> np.ndarray:
    """L2 of d(target_logp)/d(visual_emb) over the channel axis -> per visual token saliency."""
    parts["visual_emb"] = parts["visual_emb"].detach().clone().requires_grad_(True)
    out = _run_teacher_forced(model, parts, output_attentions=False)
    target = _target_logprob(out.logits, parts["rep_start"], parts["rep_ids"],
                             finding_tok_idx)
    g, = torch.autograd.grad(target, parts["visual_emb"])
    sal = g[0].float().pow(2).sum(dim=-1).sqrt().detach().cpu().numpy()      # (Nv,)
    return _normalize_to_grid(sal, parts["pool_grid"])


XAI_METHODS = {
    "cross_attn_lastK":      xai_cross_attn_lastK,
    "attn_rollout":          xai_attn_rollout,
    "grad_x_attn":           xai_grad_x_attn,
    "visual_input_gradient": xai_visual_input_gradient,
}


# ============================================================================
# Saving / visualization helpers
# ============================================================================
def _upsample_to_volume(heatmap: np.ndarray,
                        vol_shape: Tuple[int, int, int]) -> np.ndarray:
    """heatmap is in pool-grid order (T,H,W) = (12,12,12) where T = depth (D=240).
    Target vol_shape is the CT-CLIP-preprocessed shape (D,H,W) = (240,480,480)."""
    t = torch.from_numpy(heatmap)[None, None].float()
    t = F.interpolate(t, size=vol_shape, mode="trilinear", align_corners=False)
    return t[0, 0].numpy()


def _save_mip_overlay(heatmap_vol: np.ndarray, ct_vol: np.ndarray, path: Path):
    """Axial MIP of CT + sum-along-z of heatmap as red overlay."""
    if not _HAS_MPL:
        return
    # CT comes in (H, W, D); MIP along Z
    if ct_vol.ndim != 3:
        return
    ct_mip = ct_vol.max(axis=2)                  # (H,W)
    hm_proj = heatmap_vol.sum(axis=0)            # (H,W) if heatmap is (D,H,W)
    if hm_proj.shape != ct_mip.shape:
        # heatmap_vol is (D,H,W), CT vol is (H,W,D). Resize hm projection.
        hm_t = torch.from_numpy(hm_proj)[None, None].float()
        hm_t = F.interpolate(hm_t, size=ct_mip.shape, mode="bilinear",
                             align_corners=False)
        hm_proj = hm_t[0, 0].numpy()
    hm_proj = (hm_proj - hm_proj.min()) / (hm_proj.max() - hm_proj.min() + 1e-9)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(ct_mip.T, cmap="gray", origin="lower", aspect="equal")
    ax.imshow(hm_proj.T, cmap="jet", alpha=0.45, origin="lower", aspect="equal")
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(path, dpi=110, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _save_heatmap(method_dir: Path, finding_name: str, hm_grid: np.ndarray,
                  ct_vol_proc: np.ndarray, ct_vol_raw: Optional[np.ndarray]):
    method_dir.mkdir(parents=True, exist_ok=True)
    np.save(method_dir / f"{finding_name}.npy", hm_grid.astype(np.float32))
    # Upsample to processed volume shape (D=240, H=480, W=480).
    hm_vol = _upsample_to_volume(hm_grid, (240, 480, 480))
    if _HAS_NIB:
        nib.save(nib.Nifti1Image(hm_vol.astype(np.float32), np.eye(4)),
                 str(method_dir / f"{finding_name}.nii.gz"))
    if ct_vol_raw is not None:
        _save_mip_overlay(hm_vol, ct_vol_raw, method_dir / f"{finding_name}_mip.png")


# ============================================================================
# Faithfulness control
# ============================================================================
def _cross_finding_correlation(per_finding: Dict[str, Dict[str, np.ndarray]]) -> Dict:
    """For each method, compute pairwise Pearson r between flattened heatmaps
    of different findings on the same volume. Returns mean r per method."""
    out = {}
    for method, fmaps in per_finding.items():
        names = list(fmaps.keys())
        if len(names) < 2:
            out[method] = None
            continue
        vecs = [fmaps[n].ravel() for n in names]
        rs = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                a, b = vecs[i], vecs[j]
                a = a - a.mean(); b = b - b.mean()
                denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
                rs.append(float((a * b).sum() / denom))
        out[method] = {"mean_r": float(np.mean(rs)),
                       "max_r":  float(np.max(rs)),
                       "min_r":  float(np.min(rs)),
                       "n_pairs": len(rs)}
    return out


# ============================================================================
# Main
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_samples", type=int, default=5)
    ap.add_argument("--ct_volumes_dir", default=None)
    ap.add_argument("--projector_ckpt", required=True)
    ap.add_argument("--vit_device", default="cuda:0")
    ap.add_argument("--llm_device", default="cuda:0")
    ap.add_argument("--max_new_tokens", type=int, default=350)
    ap.add_argument("--out_dir", default=str(_THIS_DIR / "xai_outputs"))
    ap.add_argument("--last_k", type=int, default=8,
                    help="Number of last LLM layers used for attn / rollout / grad_x_attn.")
    ap.add_argument("--methods", nargs="+", default=list(XAI_METHODS.keys()),
                    choices=list(XAI_METHODS.keys()))
    ap.add_argument("--cross_finding_control", action="store_true",
                    help="Compute pairwise heatmap correlation across findings (faithfulness).")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    model = CustomVLM(vit_device=args.vit_device, llm_device=args.llm_device,
                      projector_ckpt=args.projector_ckpt)
    # IMPORTANT: eager attention is required to expose attentions for XAI.
    if getattr(model.llm.config, "_attn_implementation", None) != "eager":
        print("[xai] WARNING: LLM not loaded with attn_implementation='eager'. "
              "Attention-based methods will be unavailable.")

    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    samples = dataset[args.split][: args.max_samples]
    print(f"[xai] {len(samples)} samples from split={args.split}")

    summary = []
    for i, s in enumerate(samples):
        name = s["name"] if isinstance(s, dict) else s
        image_id = Path(name).stem
        out_dir = out_root / image_id
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{i+1}/{len(samples)}] {image_id}")

        try:
            vol_hwd = load_ct_volume(name, ct_volumes_dir=args.ct_volumes_dir)
        except Exception as e:
            print(f"  load failed: {e}"); continue

        # 1) Generate report (no attention needed here)
        gen = model.generate_report(
            vol_hwd, max_new_tokens=args.max_new_tokens, return_attention=False,
        )
        report_text = gen.text
        (out_dir / "report.txt").write_text(report_text)
        print(f"  report: {report_text[:160]}{'...' if len(report_text)>160 else ''}")

        # 2) Detect finding spans in the *generated* report
        findings = find_finding_token_spans(report_text, gen.generated_token_ids,
                                            model.tokenizer)
        # Drop findings whose tokens fall outside our re-tokenized report length
        # (they'll be filtered by _target_logprob).
        with open(out_dir / "findings.json", "w") as f:
            json.dump(findings, f, indent=2)
        print(f"  detected findings: {[f['name'] for f in findings]}")

        if not findings:
            print("  no findings detected; skipping XAI.")
            summary.append({"image_id": image_id, "n_findings": 0}); continue

        # 3) Build teacher-forced inputs ONCE per volume (reused across findings & methods).
        parts_base = _build_teacher_forced_inputs(model, vol_hwd, report_text)

        per_finding_maps: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in args.methods}
        for f in findings:
            tok_idx = f["token_idx"]
            tag = f"{f['name']}@{f['char_span'][0]}"
            for method in args.methods:
                # fresh copy of parts so requires_grad flips don't leak across methods
                parts = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                         for k, v in parts_base.items()}
                fn = XAI_METHODS[method]
                t0 = time.time()
                try:
                    if method == "cross_attn_lastK":
                        hm = fn(model, parts, tok_idx, last_k=args.last_k)
                    elif method == "attn_rollout":
                        hm = fn(model, parts, tok_idx, last_k=args.last_k)
                    elif method == "grad_x_attn":
                        hm = fn(model, parts, tok_idx, last_k=args.last_k)
                    else:
                        hm = fn(model, parts, tok_idx)
                except Exception as e:
                    print(f"    [{method}] {tag} FAILED: {e}")
                    continue
                dt = time.time() - t0
                per_finding_maps[method][tag] = hm
                _save_heatmap(out_dir / method, tag, hm, ct_vol_proc=None,
                              ct_vol_raw=vol_hwd)
                print(f"    [{method}] {tag}  ({dt:.2f}s)")

        # 4) Faithfulness control
        if args.cross_finding_control and any(len(v) >= 2 for v in per_finding_maps.values()):
            corr = _cross_finding_correlation(per_finding_maps)
            with open(out_dir / "cross_finding_correlation.json", "w") as f:
                json.dump(corr, f, indent=2)
            print(f"  cross-finding correlation: { {m: (v['mean_r'] if v else None) for m,v in corr.items()} }")

        summary.append({
            "image_id": image_id,
            "n_findings": len(findings),
            "findings": [f["name"] for f in findings],
        })
        with open(out_root / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"\n[xai] done. outputs at: {out_root}")


if __name__ == "__main__":
    main()
