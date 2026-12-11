"""
M3D-LaMed-Phi-3-4B Explainability Suite v2  (xai_results1/)
============================================================

Builds on `exp.py` and adds three rigorous controls/extensions for the
"no visual grounding" claim:

  (A) Lung-region-conditioned metrics
      -------------------------------------------------------------
      Derive a lung mask from the resampled CT (3D body-fill - body), then
      restrict mass-in-mask ratio and pointing-game to the lung volume.
      Activations outside the lung no longer dilute the score, so we can
      ask "given that the model attends *somewhere in the lung*, does it
      attend to the right region?"

  (B) Cross-finding permutation control
      -------------------------------------------------------------
      For each volume with multiple findings, we already compute one
      heatmap per (finding, method) on the SAME visual tokens. If the
      model is grounded, heatmaps for different findings should differ
      (low pairwise Pearson r, large argmax distance). If they're nearly
      identical, attribution depends on the *image* not the *question* --
      direct evidence of no grounding. We compute per-volume per-method
      finding-pair correlation matrices and aggregate.

  (C) Chefer-style ViT relevance (Chefer et al. CVPR 2021)
      -------------------------------------------------------------
      The recommended ViT XAI method. Forward through the vision tower
      grabbing attention matrices WITH gradients, then propagate
      relevance via R <- R + (relu(A * grad_A) mean over heads,
      row-normalised) @ R. Operates on the 8x16x16 ViT patch grid --
      the finest spatial resolution available before the projector pools
      it down. If even Chefer fails, the negative result is bulletproof.

Reuses the model wrapper, preprocessing and the 5 baseline methods from
`exp.py` and `3dvlm.py`. Outputs to `xai_results1/<split>/`.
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
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Module reuse: pull everything tested from exp.py
# -----------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("exp", str(_THIS_DIR / "exp.py"))
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)

M3DLaMed                     = exp.M3DLaMed
preprocess_ct_volume_for_m3d = exp.preprocess_ct_volume_for_m3d
load_ct_volume               = exp.load_ct_volume
DATASET_JSON                 = exp.DATASET_JSON
SEG_DIR                      = exp.SEG_DIR
TARGET_DEPTH                 = exp.TARGET_DEPTH
TARGET_HW                    = exp.TARGET_HW
N_VISUAL                     = exp.N_VISUAL
PROJ_GRID                    = exp.PROJ_GRID
VIT_GRID                     = exp.VIT_GRID

attn_target_to_visual        = exp.attn_target_to_visual
integrated_gradients_visual  = exp.integrated_gradients_visual
gradcam_vit_last_block       = exp.gradcam_vit_last_block
ablation_visual_tokens       = exp.ablation_visual_tokens
deletion_auc                 = exp.deletion_auc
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

OUTPUT_ROOT = _THIS_DIR / "xai_results1"
ALL_METHODS = ["attn_raw", "attn_rollout", "ig", "gradcam_vit",
               "ablation", "chefer_vit"]


# -----------------------------------------------------------------------------
# (A) Lung mask from the resampled CT
# -----------------------------------------------------------------------------
def derive_lung_mask(ct_norm: np.ndarray,
                     body_thresh: float = 0.30,
                     min_lung_voxels: int = 200) -> np.ndarray:
    """
    Cheap pseudo-lung segmentation from the (already preprocessed) CT in
    [0, 1] space.

    Logic per axial slice (D=32 axial slices, each (H, W)):
      1. body voxels = ct > body_thresh (~ -400 HU after min-max norm)
      2. fill 2D holes inside the body silhouette  -> body_filled
      3. lungs-in-slice = body_filled AND NOT body
    The 2D approach is robust to the volume being cropped at top/bottom
    (3D fill needs a closed surface, which a cropped chest CT lacks).
    Then we drop tiny 3D components (trachea, gas pockets, noise).

    Returns uint8 mask of shape (D, H, W).
    """
    body = ct_norm > body_thresh
    body_filled = np.zeros_like(body)
    for z in range(body.shape[0]):
        body_filled[z] = ndi.binary_fill_holes(body[z])
    lung = body_filled & ~body
    if lung.sum() == 0:
        return np.zeros_like(ct_norm, dtype=np.uint8)
    labels, _ = ndi.label(lung)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.where(sizes >= min_lung_voxels)[0]
    return np.isin(labels, keep).astype(np.uint8)


def lung_conditioned_metrics(heatmap: np.ndarray,
                             mask: np.ndarray,
                             lung: np.ndarray) -> Dict[str, float]:
    """
    Mass-in-mask and pointing-game restricted to the lung region.

    `heatmap` : (D, H, W) float in [0, 1]
    `mask`    : (D, H, W) uint8 GT lesion mask (resampled)
    `lung`    : (D, H, W) uint8 lung mask
    """
    out = {"mass_in_mask_ratio_lung": float("nan"),
           "pointing_game_lung": float("nan"),
           "mask_in_lung_voxels": 0,
           "lung_voxels": int(lung.sum())}
    if lung.sum() == 0:
        return out
    in_lung = lung > 0
    mask_in_lung = (mask > 0) & in_lung
    out["mask_in_lung_voxels"] = int(mask_in_lung.sum())
    if mask_in_lung.sum() == 0:
        return out
    h = heatmap.copy()
    h[~in_lung] = 0.0
    total = float(h.sum())
    if total <= 0:
        return out
    inside = float(h[mask_in_lung].sum())
    frac_in = inside / total
    vol_frac = float(mask_in_lung.sum()) / float(in_lung.sum())
    out["mass_in_mask_ratio_lung"] = frac_in / vol_frac if vol_frac > 0 else float("nan")
    am = np.unravel_index(h.argmax(), h.shape)
    out["pointing_game_lung"] = float(mask_in_lung[am] > 0)
    return out


# -----------------------------------------------------------------------------
# (C) Chefer-style ViT relevance
# -----------------------------------------------------------------------------
class _ViTAttnGrabber:
    """Monkey-patch each MONAI SABlock.forward so that the *post-softmax*
    attention matrix is retained on the autograd graph (the stock SABlock
    detaches it when self.save_attn=True). On `restore()`, the original
    forward is put back."""
    def __init__(self, vit):
        self.vit = vit
        self.attns: List[torch.Tensor] = []
        for blk in vit.blocks:
            self._patch(blk.attn)

    def _patch(self, sab):
        if hasattr(sab, "_orig_fwd_xai"):
            return
        grabber = self
        sab._orig_fwd_xai = sab.forward

        def new_forward(x):
            output = sab.input_rearrange(sab.qkv(x))
            q, k, v = output[0], output[1], output[2]
            att_mat = (torch.einsum("blxd,blyd->blxy", q, k) * sab.scale).softmax(dim=-1)
            grabber.attns.append(att_mat)              # KEEP grad
            att_mat_d = sab.drop_weights(att_mat)
            out = torch.einsum("bhxy,bhyd->bhxd", att_mat_d, v)
            out = sab.out_rearrange(out)
            out = sab.out_proj(out)
            out = sab.drop_output(out)
            return out

        sab.forward = new_forward

    def restore(self):
        for blk in self.vit.blocks:
            sab = blk.attn
            if hasattr(sab, "_orig_fwd_xai"):
                sab.forward = sab._orig_fwd_xai
                del sab._orig_fwd_xai


def chefer_vit_relevance(
    model: M3DLaMed,
    volume_pt: torch.Tensor,
    target_text: str,
) -> np.ndarray:
    """
    Chefer et al. 2021 'Transformer interpretability beyond attention
    visualization' restricted to the vision tower.

    For each ViT block l with attention A_l (post-softmax, with grad)
    and grad_A_l = d(scalar)/d(A_l):
        bar_A_l = mean_h(relu(A_l * grad_A_l))
        bar_A_l = bar_A_l / row_sum(bar_A_l)
        R       <- R + bar_A_l @ R                 (residual update)
    Per-patch relevance is the CLS row of R, dropping the CLS column.
    Reshape to the (8, 16, 16) ViT grid.
    """
    vit = model.model.get_model().vision_tower.vision_tower
    grabber = _ViTAttnGrabber(vit)
    try:
        # All model params are frozen (requires_grad=False). To make the
        # attention tensors land on the autograd graph we have to feed an
        # input that itself requires grad; otherwise scalar.requires_grad is
        # False and autograd.grad raises.
        vol_in = volume_pt.detach().clone().requires_grad_(True)
        visual_tokens = model.model.encode_images(vol_in)
        scalar, _ = _target_logprob(model, visual_tokens, target_text)
        if not grabber.attns:
            return np.zeros(VIT_GRID, dtype=np.float32)
        if not scalar.requires_grad:
            print(" [chefer] scalar has no grad path; returning zeros")
            return np.zeros(VIT_GRID, dtype=np.float32)
        grads = torch.autograd.grad(
            scalar, grabber.attns,
            retain_graph=False, allow_unused=True,
        )
        with torch.no_grad():
            T = grabber.attns[0].shape[-1]
            device = grabber.attns[0].device
            R = torch.eye(T, dtype=torch.float32, device=device)
            for A, gA in zip(grabber.attns, grads):
                if gA is None:
                    continue
                rel = torch.relu(A.float() * gA.float()).mean(dim=1).squeeze(0)
                rel = rel / rel.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                R = R + rel @ R
            # Per-patch importance: CLS row, drop CLS column
            n_patches = VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2]
            if T == n_patches + 1:
                rel_per_patch = R[0, 1:]
            else:
                rel_per_patch = R[0, :n_patches]
            arr = rel_per_patch.float().cpu().numpy().reshape(VIT_GRID)
        return arr
    finally:
        grabber.restore()


# -----------------------------------------------------------------------------
# (B) Cross-finding (permutation) analysis - operates on saved grids
# -----------------------------------------------------------------------------
def cross_finding_analysis(
    grids_by_volume: Dict[str, Dict[str, Dict[str, np.ndarray]]],
) -> Dict:
    """
    `grids_by_volume[volume][finding_idx][method] = grid heatmap (np array)`

    For each (volume, method) pair with >= 2 findings:
      - flatten each finding's grid heatmap, compute pairwise Pearson r
        between all (i, j), i != j  -> the lower the r, the more
        "finding-specific" the heatmap.
      - argmax distance between findings i and j (in voxels of the grid).

    Aggregate across volumes per method:
      - mean off-diagonal correlation (the smoking gun)
      - mean argmax distance / max possible distance
    """
    per_volume_records: List[Dict] = []
    method_corrs: Dict[str, List[float]] = {}
    method_dists: Dict[str, List[float]] = {}

    for volume, by_finding in grids_by_volume.items():
        finding_ids = sorted(by_finding.keys())
        if len(finding_ids) < 2:
            continue
        rec = {"volume": volume, "n_findings": len(finding_ids), "methods": {}}
        for method in ALL_METHODS:
            grids = []
            for fi in finding_ids:
                g = by_finding[fi].get(method)
                if g is None:
                    grids.append(None)
                else:
                    grids.append(g.flatten())
            valid_idx = [k for k, g in enumerate(grids) if g is not None]
            if len(valid_idx) < 2:
                continue
            shape = by_finding[finding_ids[valid_idx[0]]][method].shape
            max_dist = float(np.linalg.norm(np.array(shape) - 1))
            corrs, dists = [], []
            for a in range(len(valid_idx)):
                for b in range(a + 1, len(valid_idx)):
                    i, j = valid_idx[a], valid_idx[b]
                    gi, gj = grids[i], grids[j]
                    si, sj = gi.std(), gj.std()
                    if si > 1e-9 and sj > 1e-9:
                        r = float(np.corrcoef(gi, gj)[0, 1])
                    else:
                        r = float("nan")
                    g_i = by_finding[finding_ids[i]][method]
                    g_j = by_finding[finding_ids[j]][method]
                    am_i = np.array(np.unravel_index(g_i.argmax(), g_i.shape))
                    am_j = np.array(np.unravel_index(g_j.argmax(), g_j.shape))
                    d = float(np.linalg.norm(am_i - am_j) / max(max_dist, 1e-8))
                    corrs.append(r); dists.append(d)
            valid_corrs = [c for c in corrs if not np.isnan(c)]
            rec["methods"][method] = {
                "mean_pairwise_pearson_r": float(np.mean(valid_corrs)) if valid_corrs else None,
                "mean_pairwise_argmax_dist_norm": float(np.mean(dists)) if dists else None,
                "n_pairs": len(corrs),
            }
            method_corrs.setdefault(method, []).extend(valid_corrs)
            method_dists.setdefault(method, []).extend(dists)
        per_volume_records.append(rec)

    summary = {}
    for method in ALL_METHODS:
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


# -----------------------------------------------------------------------------
# Per-volume driver
# -----------------------------------------------------------------------------
def run_one_volume(
    model: M3DLaMed,
    sample: Dict,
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

    try:
        vol_hu = load_ct_volume(volume_name, ct_volumes_dir)
    except Exception as e:
        print(f"  ERROR loading volume: {e}")
        return [], {}

    vol_in = preprocess_ct_volume_for_m3d(vol_hu)             # (1, 32, 256, 256)
    volume_pt = torch.from_numpy(vol_in).unsqueeze(0).to(
        device=model.device, dtype=model.dtype)
    print(f"  preprocessed -> {vol_in.shape}")

    # Lung mask from the resampled CT (D, H, W).
    lung = derive_lung_mask(vol_in[0].astype(np.float32))
    print(f"  lung mask voxels: {int(lung.sum())} "
          f"({100 * lung.mean():.1f}% of volume)")

    with torch.no_grad():
        visual_tokens = model.model.encode_images(volume_pt).detach()
    print(f"  visual tokens: {tuple(visual_tokens.shape)}")

    seg_path = SEG_DIR / volume_name
    seg_arr = None
    if seg_path.exists():
        seg_arr = nib.load(str(seg_path)).get_fdata()
        print(f"  segmentation mask: {seg_arr.shape}")
    else:
        print(f"  WARNING no seg mask at {seg_path}")

    grids_per_finding: Dict[str, Dict[str, np.ndarray]] = {}
    results: List[Dict] = []

    for f_idx, f_text in findings.items():
        print(f"\n  -- finding {f_idx}: {f_text[:70]}...")
        finding_metrics: Dict = {"finding_text": f_text}

        gt_mask_resampled = None
        if seg_arr is not None and int(f_idx) < seg_arr.shape[0]:
            gt_mask_resampled = resize_mask(seg_arr[int(f_idx)])
            finding_metrics["gt_voxels_resampled"] = int(gt_mask_resampled.sum())

        grids_per_finding[f_idx] = {}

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
                elif method == "chefer_vit":
                    grid = chefer_vit_relevance(model, volume_pt, f_text)
                else:
                    print(f"unknown method {method}")
                    continue

                grids_per_finding[f_idx][method] = grid
                heatmap = upsample_to_input_grid(grid)
                tag = f"{volume_name.replace('.nii.gz', '')}__f{f_idx}__{method}"
                save_heatmap_nii(heatmap, out_dir / "heatmaps" / f"{tag}.nii.gz")

                m = {"grid_shape": list(grid.shape)}
                if gt_mask_resampled is not None:
                    iou, best_t = iou_at_best_threshold(heatmap, gt_mask_resampled)
                    m["iou_best"] = iou
                    m["iou_best_threshold"] = best_t
                    m["pointing_game"] = pointing_game(heatmap, gt_mask_resampled)
                    m["mass_in_mask_ratio"] = mass_in_mask_ratio(heatmap, gt_mask_resampled)
                    c_iou, c_thr, c_pg = coarse_iou_and_pointing(grid, gt_mask_resampled)
                    m["coarse_iou_best"] = c_iou
                    m["coarse_iou_best_threshold"] = c_thr
                    m["coarse_pointing_game"] = c_pg
                    m.update(lung_conditioned_metrics(heatmap, gt_mask_resampled, lung))
                # Faithfulness deletion AUC for projector-grid methods only.
                if method in ("attn_raw", "attn_rollout", "ig", "ablation"):
                    m["deletion_auc"] = deletion_auc(
                        model, visual_tokens, f_text, grid, n_steps=deletion_steps,
                    )
                finding_metrics[method] = m
                if "iou_best" in m:
                    print(
                        f"cIoU={m['coarse_iou_best']:.3f} "
                        f"mratio={m['mass_in_mask_ratio']:.2f} "
                        f"mratioL={m.get('mass_in_mask_ratio_lung', float('nan')):.2f} "
                        f"pgL={m.get('pointing_game_lung', float('nan')):.0f}",
                        end="",
                    )
                if "deletion_auc" in m:
                    print(f" delAUC={m['deletion_auc']:.3f}", end="")
                print()
            except Exception as e:
                import traceback; traceback.print_exc()
                finding_metrics[method] = {"error": str(e)}
                print(f"ERROR: {e}")

        results.append({"volume": volume_name,
                        "finding_idx": f_idx,
                        **finding_metrics})
        torch.cuda.empty_cache()

    return results, grids_per_finding


# -----------------------------------------------------------------------------
# Aggregation
# -----------------------------------------------------------------------------
def aggregate(per_sample: List[Dict], methods: List[str]) -> Dict:
    keys = ("iou_best", "pointing_game", "mass_in_mask_ratio",
            "coarse_iou_best", "coarse_pointing_game",
            "mass_in_mask_ratio_lung", "pointing_game_lung",
            "deletion_auc")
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


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--max_samples", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ct_volumes_dir", default=None)
    p.add_argument("--methods", nargs="+", default=ALL_METHODS,
                   help=f"subset of {ALL_METHODS}")
    p.add_argument("--ig_steps", type=int, default=24)
    p.add_argument("--ablation_batch", type=int, default=16)
    p.add_argument("--deletion_steps", type=int, default=16)
    args = p.parse_args()

    print("=" * 70)
    print("M3D-LaMed Explainability Suite v2  (lung-conditioned + Chefer + permutation)")
    print("=" * 70)
    print(f"methods = {args.methods}")
    print(f"output  = {OUTPUT_ROOT / args.split}")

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
    grids_by_volume: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for s in samples:
        rs, grids = run_one_volume(
            model, s, args.methods, out_dir,
            ct_volumes_dir=args.ct_volumes_dir,
            ig_steps=args.ig_steps,
            ablation_batch=args.ablation_batch,
            deletion_steps=args.deletion_steps,
        )
        all_records.extend(rs)
        if grids:
            grids_by_volume[s["name"]] = grids
        with open(out_dir / "metrics.json", "w") as f:
            json.dump({"per_finding": all_records,
                       "summary": aggregate(all_records, args.methods)},
                      f, indent=2)

    # Cross-finding (permutation control) analysis.
    cross = cross_finding_analysis(grids_by_volume)
    with open(out_dir / "cross_finding.json", "w") as f:
        json.dump(cross, f, indent=2)

    summary = aggregate(all_records, args.methods)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"config": vars(args),
                   "per_finding_summary": summary,
                   "cross_finding_summary": cross["summary"]},
                  f, indent=2)

    print(f"\nDone. metrics.json + cross_finding.json + summary.json -> {out_dir}\n")
    print("--- per-finding aggregates ---")
    for method, s in summary.items():
        line = [f"{method:<14s}"]
        for k in ("coarse_iou_best", "mass_in_mask_ratio",
                  "mass_in_mask_ratio_lung", "pointing_game_lung",
                  "deletion_auc"):
            v = s.get(k)
            if v:
                line.append(f"{k}={v['mean']:.3f}±{v['std']:.3f}")
        print(" ".join(line))

    print("\n--- cross-finding correlation (lower = more finding-specific) ---")
    for method, s in cross["summary"].items():
        if s["n_pairs"] == 0:
            continue
        print(f"  {method:<14s} mean_r={s['mean_pearson_r']:.3f} "
              f"argmax_dist_norm={s['mean_argmax_dist_norm']:.3f} "
              f"(n_pairs={s['n_pairs']})")


if __name__ == "__main__":
    main()
