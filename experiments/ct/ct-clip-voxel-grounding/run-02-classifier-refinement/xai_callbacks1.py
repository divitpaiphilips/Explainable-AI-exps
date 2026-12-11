"""
xai_callbacks1.py
=================

Extended version of xai_callbacks.py used by 3dvit1.py. The original
xai_callbacks.py is left untouched so the in-flight training run on
3dvit.py is not disturbed.

What's new vs xai_callbacks.py
------------------------------
1. Mean-feature baseline:
     `integrated_gradients_features(..., baseline=...)`
     `occlusion_features(..., baseline=...)`
   Zero is NOT "absence" after a non-linear encoder. Passing the
   training-set per-channel feature mean is much closer to a neutral
   baseline.

2. Faithfulness metrics in feature space:
     `deletion_auc(head, feats, saliency, cls, baseline, n_steps)`
     `insertion_auc(head, feats, saliency, cls, baseline, n_steps)`
   Sort tokens by saliency; progressively REPLACE (deletion) or REVEAL
   (insertion) the top-k% tokens; measure the area under the class-c
   logit curve. Lower deletion / higher insertion AUC = more faithful.

3. Pointing game (region-level):
     `pointing_game(saliency, bboxes_voxel, vol_shape_voxel, grid)`
   Upsamples (T,H,W) saliency to vol_shape and reports:
     * `argmax_inside` : 1 if argmax voxel is inside any GT bbox else 0
     * `mass_inside`   : fraction of total saliency mass inside any bbox
     * `top10_inside`  : fraction of top-10% saliency voxels inside any bbox

4. Cross-seed stability:
     `saliency_spearman(maps)` -> mean pairwise Spearman rank
     correlation of flattened (T,H,W) maps.

5. Per-class probe expansion:
   `_select_probes` now returns one `_Probe` per (volume, class) pair
   rather than one per volume. `num_probes` now caps the number of
   probe rows. Distinct classes are preferred so the gallery actually
   shows different findings.

6. Raw saliency tensors are saved as .npy alongside the PNGs in
   `final_snapshot`, enabling cross-seed Spearman without re-running.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# CT IO helper for visualization backgrounds
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_M3D_PATH = _THIS_DIR.parent / "m3dlamed" / "m3dlamed.py"
_spec = importlib.util.spec_from_file_location("_m3d_io", str(_M3D_PATH))
_m3d_io = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m3d_io)
load_ct_volume = _m3d_io.load_ct_volume


VIZ_DHW = (96, 192, 192)


def _preview_volume(name: str, target_dhw: Tuple[int, int, int] = VIZ_DHW) -> np.ndarray:
    """Load CT, clip HU to [-1000, 1000], center-crop/pad to target. Returns (D,H,W) fp32 in ~[-1, 1]."""
    vol = load_ct_volume(name)                  # (H, W, D) raw HU
    vol = np.clip(vol, -1000.0, 1000.0)
    vol = np.transpose(vol, (2, 0, 1))          # (D, H, W)
    td, th, tw = target_dhw
    d, h, w = vol.shape

    def _crop(arr, axis, t):
        cur = arr.shape[axis]
        if cur <= t: return arr
        s = (cur - t) // 2
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(s, s + t)
        return arr[tuple(sl)]

    vol = _crop(vol, 0, td); vol = _crop(vol, 1, th); vol = _crop(vol, 2, tw)
    pad = []
    for cur, t in zip(vol.shape, (td, th, tw)):
        diff = max(0, t - cur)
        pad.append((diff // 2, diff - diff // 2))
    vol = np.pad(vol, pad, mode="constant", constant_values=-1000.0)
    return (vol / 1000.0).astype(np.float32)


# ===========================================================================
# Saliency methods
# ===========================================================================
def head_attention(head: nn.Module, feats: torch.Tensor,
                   grid: Tuple[int, int, int] = (24, 24, 24)) -> torch.Tensor:
    head.eval()
    was_recording = getattr(head, "record_attn", False)
    head.record_attn = True
    with torch.no_grad():
        _ = head(feats)
    head.record_attn = was_recording
    attn = head.last_attn                              # (B, N)
    B = attn.shape[0]
    return attn.reshape(B, *grid).detach()


def gradcam_features(head: nn.Module, feats: torch.Tensor, target_class: int,
                     grid: Tuple[int, int, int] = (24, 24, 24)) -> torch.Tensor:
    head.eval()
    feats = feats.detach().requires_grad_(True)
    logits = head(feats)
    target = logits[:, target_class].sum()
    grads = torch.autograd.grad(target, feats, retain_graph=False, create_graph=False)[0]
    weights = grads.mean(dim=(1, 2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=-1))
    return cam.detach()


def integrated_gradients_features(head: nn.Module, feats: torch.Tensor, target_class: int,
                                  steps: int = 32,
                                  grid: Tuple[int, int, int] = (24, 24, 24),
                                  baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Integrated gradients in feature space.

    baseline: (C,) or (T,H,W,C) or None. If None -> zeros (legacy behaviour).
    """
    head.eval()
    feats = feats.detach()
    base = _resolve_baseline(baseline, feats)
    diff = feats - base
    accum = torch.zeros_like(feats)
    for s in range(steps):
        a = (s + 0.5) / steps
        x = (base + a * diff).requires_grad_(True)
        logits = head(x)
        target = logits[:, target_class].sum()
        g = torch.autograd.grad(target, x)[0]
        accum = accum + g
    ig = (diff * accum / steps)
    return ig.abs().sum(dim=-1).detach()


def occlusion_features(head: nn.Module, feats: torch.Tensor, target_class: int,
                       cube: Tuple[int, int, int] = (4, 4, 4),
                       stride: Tuple[int, int, int] = (4, 4, 4),
                       grid: Tuple[int, int, int] = (24, 24, 24),
                       baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Slide a baseline-filled cube; record drop in class logit.

    baseline: (C,) or (T,H,W,C) or None. If None -> zeros (legacy).
    """
    head.eval()
    feats = feats.detach()
    base = _resolve_baseline(baseline, feats)
    B = feats.shape[0]
    with torch.no_grad():
        base_logits = head(feats)
        base_score = base_logits[:, target_class]
    sal = torch.zeros((B, *grid), device=feats.device)
    counts = torch.zeros_like(sal)
    T, H, W = grid
    cd, ch, cw = cube
    sd, sh, sw = stride
    with torch.no_grad():
        for tt in range(0, T, sd):
            for hh in range(0, H, sh):
                for ww in range(0, W, sw):
                    perturbed = feats.clone()
                    t1 = min(tt + cd, T); h1 = min(hh + ch, H); w1 = min(ww + cw, W)
                    perturbed[:, tt:t1, hh:h1, ww:w1, :] = base[:, tt:t1, hh:h1, ww:w1, :]
                    logits = head(perturbed)
                    drop = (base_score - logits[:, target_class]).clamp(min=0.0)
                    sal[:, tt:t1, hh:h1, ww:w1] += drop.view(B, 1, 1, 1)
                    counts[:, tt:t1, hh:h1, ww:w1] += 1.0
    return (sal / counts.clamp(min=1.0)).detach()


def _resolve_baseline(baseline: Optional[torch.Tensor], feats: torch.Tensor) -> torch.Tensor:
    """Broadcast a (C,) or (T,H,W,C) baseline to feats' (B,T,H,W,C). None -> zeros."""
    if baseline is None:
        return torch.zeros_like(feats)
    b = baseline.to(device=feats.device, dtype=feats.dtype)
    if b.dim() == 1:                          # (C,)
        return b.view(1, 1, 1, 1, -1).expand_as(feats).contiguous()
    if b.dim() == 4:                          # (T,H,W,C)
        return b.unsqueeze(0).expand_as(feats).contiguous()
    if b.dim() == 5 and b.shape == feats.shape:
        return b
    raise ValueError(f"baseline shape {tuple(b.shape)} not compatible with feats {tuple(feats.shape)}")


# ===========================================================================
# Faithfulness metrics (deletion / insertion AUC)
# ===========================================================================
@torch.no_grad()
def _logit_curve_along_ranking(
    head: nn.Module,
    feats: torch.Tensor,                     # (1, T, H, W, C)
    saliency: torch.Tensor,                  # (T, H, W) or (1, T, H, W)
    target_class: int,
    baseline: Optional[torch.Tensor],
    n_steps: int,
    mode: str,                               # "deletion" or "insertion"
) -> np.ndarray:
    """Returns logit curve of length n_steps+1 (fraction-occluded from 0 .. 1)."""
    assert mode in ("deletion", "insertion")
    head.eval()
    feats = feats.detach()
    base = _resolve_baseline(baseline, feats)
    if saliency.dim() == 4:
        saliency = saliency[0]
    T, H, W = saliency.shape
    flat = saliency.reshape(-1)
    order = torch.argsort(flat, descending=True)        # most-salient first
    total = order.numel()
    fracs = np.linspace(0.0, 1.0, n_steps + 1)
    curve = np.zeros(n_steps + 1, dtype=np.float32)
    for i, f in enumerate(fracs):
        k = int(round(f * total))
        if mode == "deletion":
            # start from real feats; replace top-k most-salient with baseline
            x = feats.clone()
            if k > 0:
                idx = order[:k]
                tt, rem = idx // (H * W), idx % (H * W)
                hh, ww = rem // W, rem % W
                x[0, tt, hh, ww, :] = base[0, tt, hh, ww, :]
        else:  # insertion
            # start from baseline; reveal top-k most-salient real feats
            x = base.clone()
            if k > 0:
                idx = order[:k]
                tt, rem = idx // (H * W), idx % (H * W)
                hh, ww = rem // W, rem % W
                x[0, tt, hh, ww, :] = feats[0, tt, hh, ww, :]
        logits = head(x)
        curve[i] = float(logits[0, target_class].item())
    return curve


def deletion_auc(head: nn.Module, feats: torch.Tensor, saliency: torch.Tensor,
                 target_class: int, baseline: Optional[torch.Tensor] = None,
                 n_steps: int = 20) -> Dict[str, float]:
    curve = _logit_curve_along_ranking(head, feats, saliency, target_class, baseline, n_steps, "deletion")
    # Normalise so AUC is in [0,1] roughly; lower = more faithful (logit drops fast).
    raw_auc = float(np.trapz(curve, dx=1.0 / n_steps))
    # also report drop from start to end
    return {"deletion_auc": raw_auc, "deletion_drop": float(curve[0] - curve[-1])}


def insertion_auc(head: nn.Module, feats: torch.Tensor, saliency: torch.Tensor,
                  target_class: int, baseline: Optional[torch.Tensor] = None,
                  n_steps: int = 20) -> Dict[str, float]:
    curve = _logit_curve_along_ranking(head, feats, saliency, target_class, baseline, n_steps, "insertion")
    raw_auc = float(np.trapz(curve, dx=1.0 / n_steps))
    return {"insertion_auc": raw_auc, "insertion_gain": float(curve[-1] - curve[0])}


# ===========================================================================
# Pointing game (region-level)
# ===========================================================================
def _upsample_to_volume(saliency: np.ndarray, target_dhw: Tuple[int, int, int]) -> np.ndarray:
    t = torch.from_numpy(saliency.astype(np.float32))[None, None]
    up = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    return up[0, 0].numpy()


def pointing_game(saliency: np.ndarray,
                  bboxes_voxel: List[Tuple[int, int, int, int, int, int]],
                  vol_shape_voxel: Tuple[int, int, int],
                  grid: Tuple[int, int, int] = (24, 24, 24)) -> Dict[str, float]:
    """Region-level pointing game.

    saliency: (T,H,W) numpy
    bboxes_voxel: list of (x1, y1, z1, x2, y2, z2) in ORIGINAL CT voxel space
                  matching anatomical_cot.json convention.
    vol_shape_voxel: (X, Y, Z) of the original CT volume (so bboxes can be
                     normalised to [0,1] and re-projected to our grid).

    Returns:
      argmax_inside: 0/1
      mass_inside  : fraction of total saliency mass inside any bbox
      top10_inside : fraction of the top-10% saliency voxels inside any bbox
      n_boxes_used : how many bboxes were valid
    """
    if not bboxes_voxel:
        return {"argmax_inside": float("nan"), "mass_inside": float("nan"),
                "top10_inside": float("nan"), "n_boxes_used": 0}

    # Use the saliency grid directly (T=Z?, H=Y, W=X depends on encoder).
    # CTViT precompute_features.py stacks features over (T=axial=Z, H=Y, W=X)
    # in m3dlamed convention; bboxes are (x1,y1,z1,x2,y2,z2). We map each
    # bbox onto our (T,H,W) grid via fractional coordinates.
    X, Y, Z = vol_shape_voxel
    T, H, W = saliency.shape
    mask = np.zeros((T, H, W), dtype=bool)
    used = 0
    for (x1, y1, z1, x2, y2, z2) in bboxes_voxel:
        # clamp + sanity
        x1, x2 = max(0, min(x1, x2)), min(X, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(Y, max(y1, y2))
        z1, z2 = max(0, min(z1, z2)), min(Z, max(z1, z2))
        if x2 <= x1 or y2 <= y1 or z2 <= z1:
            continue
        # Fractional -> grid indices (T<->Z, H<->Y, W<->X)
        t1, t2 = int(np.floor(T * z1 / Z)), int(np.ceil(T * z2 / Z))
        h1, h2 = int(np.floor(H * y1 / Y)), int(np.ceil(H * y2 / Y))
        w1, w2 = int(np.floor(W * x1 / X)), int(np.ceil(W * x2 / X))
        t1, t2 = max(0, t1), min(T, max(t2, t1 + 1))
        h1, h2 = max(0, h1), min(H, max(h2, h1 + 1))
        w1, w2 = max(0, w1), min(W, max(w2, w1 + 1))
        mask[t1:t2, h1:h2, w1:w2] = True
        used += 1

    if used == 0 or not mask.any():
        return {"argmax_inside": float("nan"), "mass_inside": float("nan"),
                "top10_inside": float("nan"), "n_boxes_used": 0}

    sal = saliency.astype(np.float64)
    # Argmax inside
    argmax_flat = int(np.argmax(sal))
    argmax_inside = float(mask.reshape(-1)[argmax_flat])
    # Mass inside
    total = float(sal.sum())
    inside_mass = float(sal[mask].sum())
    mass_inside = inside_mass / total if total > 1e-12 else float("nan")
    # Top-10% inside
    thresh = np.quantile(sal, 0.90)
    top_mask = sal >= thresh
    top_inside = float((top_mask & mask).sum() / max(1, top_mask.sum()))
    return {
        "argmax_inside": argmax_inside,
        "mass_inside": mass_inside,
        "top10_inside": top_inside,
        "n_boxes_used": used,
    }


# ===========================================================================
# Cross-seed stability
# ===========================================================================
def _spearman_rank(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two 1-D arrays."""
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    denom = (np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom < 1e-12:
        return float("nan")
    return float((ra * rb).sum() / denom)


def saliency_spearman(maps: Sequence[np.ndarray]) -> float:
    """Mean pairwise Spearman rank correlation of flattened (T,H,W) maps."""
    flats = [m.reshape(-1) for m in maps if m is not None]
    if len(flats) < 2:
        return float("nan")
    rs = []
    for i in range(len(flats)):
        for j in range(i + 1, len(flats)):
            rs.append(_spearman_rank(flats[i], flats[j]))
    rs = [r for r in rs if not np.isnan(r)]
    return float(np.mean(rs)) if rs else float("nan")


# ===========================================================================
# Visualization helpers
# ===========================================================================
def _normalise01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < eps:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _ct_window(slice2d: np.ndarray) -> np.ndarray:
    s = (slice2d.clip(-1.0, 1.0) + 1.0) * 0.5
    return s


def render_snapshot(out_path: Path, method_name: str, tag: str,
                    probes: List["_Probe"], saliencies: List[np.ndarray],
                    target_dhw: Tuple[int, int, int] = VIZ_DHW,
                    alpha: float = 0.45):
    n_probes = len(probes)
    cols = 3
    fig, axes = plt.subplots(n_probes, cols, figsize=(cols * 3.0, n_probes * 3.0), squeeze=False)
    for r, (probe, sal) in enumerate(zip(probes, saliencies)):
        sal_up = _upsample_to_volume(sal, target_dhw)
        sal_up = _normalise01(sal_up)
        for c, frac in enumerate((0.3, 0.5, 0.7)):
            ax = axes[r][c]
            z = int(target_dhw[0] * frac)
            ax.imshow(_ct_window(probe.viz_volume[z]), cmap="gray", vmin=0.0, vmax=1.0)
            ax.imshow(sal_up[z], cmap="jet", alpha=alpha, vmin=0.0, vmax=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{probe.name}\n[{probe.target_class_name}]", fontsize=7)
            if r == 0:
                ax.set_title(f"z={frac:.1f}D", fontsize=8)
    fig.suptitle(f"{method_name} | {tag}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Probe data structure + logger
# ===========================================================================
@dataclass
class _Probe:
    name: str
    feats: torch.Tensor                 # (T,H,W,C) on CPU
    label: np.ndarray                   # (num_classes,)
    target_class: int                   # the class this probe attributes to
    target_class_name: str
    viz_volume: np.ndarray              # (D,H,W) preview CT for overlay
    vol_shape_voxel: Optional[Tuple[int, int, int]] = None    # (X,Y,Z) for pointing game
    gt_bboxes: List[Tuple[int, int, int, int, int, int]] = None   # for pointing game


class TrainingXAILogger:
    """Periodic + final saliency snapshots, faithfulness metrics, pointing game.

    Layout
    ------
        out_dir/
          headattn/    init.png  epoch_000.png  ... final.png
          gradcam/     (same)
          ig/          final.png + final_<probe>.npy
          occlusion/   final.png + final_<probe>.npy
          faithfulness.json
    """

    def __init__(
        self,
        val_dataset: Dataset,
        category_names: Sequence[str],
        grid: Tuple[int, int, int],
        out_dir: Path,
        device: torch.device,
        num_probes: int = 4,
        baseline: Optional[torch.Tensor] = None,                # (C,) feature mean
        pointing_gt: Optional[Dict[str, Dict[int, list]]] = None,  # {volume_name: {cls: [bboxes]}}
        vol_shape_lookup: Optional[Dict[str, Tuple[int, int, int]]] = None,
        ig_steps: int = 32,
        faithfulness_steps: int = 20,
    ):
        self.categories = list(category_names)
        self.grid = grid
        self.out_dir = Path(out_dir)
        self.device = device
        self.num_probes = num_probes
        self.baseline = baseline
        self.pointing_gt = pointing_gt or {}
        self.vol_shape_lookup = vol_shape_lookup or {}
        self.ig_steps = ig_steps
        self.faithfulness_steps = faithfulness_steps
        self.probes = self._select_probes(val_dataset)
        if not self.probes:
            raise RuntimeError("No suitable probes found in val_dataset.")
        print(f"[xai] selected {len(self.probes)} probes ((volume, class) pairs):")
        for p in self.probes:
            n_box = 0 if p.gt_bboxes is None else len(p.gt_bboxes)
            print(f"        {p.name}  -> [{p.target_class_name}]  gt_bboxes={n_box}")

    def _select_probes(self, ds: Dataset) -> List[_Probe]:
        """Prefer (volume, class) pairs that span DISTINCT classes."""
        candidates: List[_Probe] = []
        seen_classes: Dict[int, int] = {}
        # First pass: for each volume, enumerate every positive class
        for i in range(len(ds)):
            x, y, name = ds[i]
            y_np = y.numpy()
            pos = np.where(y_np > 0.5)[0].tolist()
            if not pos:
                continue
            try:
                viz = _preview_volume(name)
            except Exception as e:
                print(f"[xai] preview failed for {name}: {e}; skipping")
                continue
            vol_shape = self.vol_shape_lookup.get(name)
            gt_per_class = self.pointing_gt.get(name, {})
            for c in pos:
                bboxes = gt_per_class.get(c, [])
                candidates.append(_Probe(
                    name=name, feats=x.contiguous(), label=y_np,
                    target_class=int(c),
                    target_class_name=self.categories[c],
                    viz_volume=viz,
                    vol_shape_voxel=vol_shape,
                    gt_bboxes=bboxes,
                ))
            if len(candidates) > 8 * self.num_probes:
                break

        # Greedy: prefer probes with GT bboxes, then maximise class diversity
        def _key(p: _Probe):
            has_gt = 1 if p.gt_bboxes else 0
            return (-has_gt, seen_classes.get(p.target_class, 0))

        chosen: List[_Probe] = []
        remaining = list(candidates)
        while remaining and len(chosen) < self.num_probes:
            remaining.sort(key=_key)
            pick = remaining.pop(0)
            chosen.append(pick)
            seen_classes[pick.target_class] = seen_classes.get(pick.target_class, 0) + 1
        return chosen

    def _stack_feats(self) -> torch.Tensor:
        return torch.stack([p.feats for p in self.probes], dim=0).to(self.device)

    # -------- Main API --------
    def snapshot(self, head: nn.Module, tag: str):
        feats = self._stack_feats()
        # headattn is class-agnostic; same map regardless of probe class.
        ha = head_attention(head, feats, grid=self.grid).cpu().numpy()
        render_snapshot(self.out_dir / "headattn" / f"{tag}.png",
                        "Head attention (class-agnostic)", tag, self.probes, list(ha))
        gcs = []
        for i, probe in enumerate(self.probes):
            g = gradcam_features(head, feats[i:i+1], probe.target_class, grid=self.grid)
            gcs.append(g[0].cpu().numpy())
        render_snapshot(self.out_dir / "gradcam" / f"{tag}.png",
                        "Grad-CAM (features)", tag, self.probes, gcs)
        print(f"[xai] snapshot {tag}: headattn + gradcam saved -> {self.out_dir}")

    def final_snapshot(self, head: nn.Module) -> Dict[str, Dict]:
        """Heavy methods + faithfulness + pointing game. Returns a dict that
        the caller can dump to JSON or aggregate across seeds.

        Also saves raw saliency maps as .npy for cross-seed analysis.
        """
        feats = self._stack_feats()
        n = len(self.probes)

        # Compute all four saliency maps per probe
        maps: Dict[str, List[np.ndarray]] = {"headattn": [], "gradcam": [], "ig": [], "occlusion": []}
        ha = head_attention(head, feats, grid=self.grid).cpu().numpy()
        for i in range(n):
            maps["headattn"].append(ha[i])
        for i, probe in enumerate(self.probes):
            g = gradcam_features(head, feats[i:i+1], probe.target_class, grid=self.grid)
            maps["gradcam"].append(g[0].cpu().numpy())
            ig = integrated_gradients_features(head, feats[i:i+1], probe.target_class,
                                               steps=self.ig_steps, grid=self.grid,
                                               baseline=self.baseline)
            maps["ig"].append(ig[0].cpu().numpy())
            o = occlusion_features(head, feats[i:i+1], probe.target_class,
                                   grid=self.grid, baseline=self.baseline)
            maps["occlusion"].append(o[0].cpu().numpy())

        # Render + save raw
        for method, sals in maps.items():
            render_snapshot(self.out_dir / method / "final.png",
                            method, "final", self.probes, sals)
            raw_dir = self.out_dir / method / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            for probe, sal in zip(self.probes, sals):
                stem = Path(probe.name).stem
                np.save(raw_dir / f"{stem}__cls{probe.target_class}.npy", sal.astype(np.float32))

        # Faithfulness + pointing game per (probe, method)
        results: Dict[str, Dict] = {}
        for i, probe in enumerate(self.probes):
            key = f"{Path(probe.name).stem}__cls{probe.target_class}"
            results[key] = {
                "target_class": probe.target_class,
                "target_class_name": probe.target_class_name,
                "methods": {},
            }
            for method, sals in maps.items():
                sal_np = sals[i]
                sal_t = torch.from_numpy(sal_np).to(self.device)
                m = {}
                try:
                    m.update(deletion_auc(head, feats[i:i+1], sal_t, probe.target_class,
                                          baseline=self.baseline, n_steps=self.faithfulness_steps))
                    m.update(insertion_auc(head, feats[i:i+1], sal_t, probe.target_class,
                                           baseline=self.baseline, n_steps=self.faithfulness_steps))
                except Exception as e:
                    m["faithfulness_error"] = f"{type(e).__name__}: {e}"
                if probe.gt_bboxes and probe.vol_shape_voxel:
                    try:
                        m["pointing_game_region"] = pointing_game(
                            sal_np, probe.gt_bboxes, probe.vol_shape_voxel, grid=self.grid
                        )
                    except Exception as e:
                        m["pointing_game_error"] = f"{type(e).__name__}: {e}"
                results[key]["methods"][method] = m

        # Write JSON
        out_json = self.out_dir / "faithfulness.json"
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[xai] faithfulness + pointing-game saved -> {out_json}")
        return results
