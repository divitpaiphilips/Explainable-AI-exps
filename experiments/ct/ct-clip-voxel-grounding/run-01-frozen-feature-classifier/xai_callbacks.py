"""
xai_callbacks.py
================

Saliency methods for the frozen-encoder + trainable-head 3D classifier.

Because the CTViT encoder is frozen, attention rollout / Chefer relevance on
the encoder's blocks DO NOT change during training. The meaningful
class-evolving saliency lives in the head, applied to the spatial feature
grid (T, H, W) = (24, 24, 24).

Methods
-------
* `head_attention(head, feats)`      class-agnostic; the attentive-pool
                                     softmax weights, reshaped to (T,H,W).
                                     Evolves as the head learns.
* `gradcam_features(head, feats, c)` class-specific; gradient of class-c
                                     logit w.r.t. spatial features.
* `integrated_gradients_features(head, feats, c, steps)`
                                     IG with zero-feature baseline.
* `occlusion_features(head, feats, c, cube, stride)`
                                     zero out a cube of features, measure
                                     drop in class-c logit.

Visualization
-------------
Each saliency map is (T=24, H=24, W=24). It is upsampled to a stand-in CT
volume (96 x 192 x 192) for overlay. The "background" volume is a small
preview re-loaded from disk via the m3dlamed CT IO helper, downloaded once
per probe and cached locally.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Matplotlib only for the snapshot images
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


# Visualization volume size (downscaled CT for fast overlay)
VIZ_DHW = (96, 192, 192)


def _preview_volume(name: str, target_dhw: Tuple[int, int, int] = VIZ_DHW) -> np.ndarray:
    """Load CT, clip HU to [-1000, 1000], center-crop/pad to target. Returns (D, H, W) fp32 in ~[-1, 1]."""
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
    """Returns (B, T, H, W) attention from the head's attentive pool.

    Class-agnostic: same map regardless of the class of interest.
    """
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
    """Grad-CAM-style: Σ_c relu(∂y / ∂f_c) * f_c , summed across channels.

    Returns (B, T, H, W) with non-negative values normalised per-sample.
    """
    head.eval()
    feats = feats.detach().clone().requires_grad_(True)
    logits = head(feats)
    # Sum over batch so we get one .backward() that fills per-sample grads.
    target = logits[:, target_class].sum()
    grads = torch.autograd.grad(target, feats, retain_graph=False, create_graph=False)[0]
    # feats: (B, T, H, W, C). Channel weight = mean grad over space, like GradCAM.
    weights = grads.mean(dim=(1, 2, 3), keepdim=True)           # (B, 1, 1, 1, C)
    cam = F.relu((weights * feats).sum(dim=-1))                  # (B, T, H, W)
    return cam.detach()


def integrated_gradients_features(head: nn.Module, feats: torch.Tensor, target_class: int,
                                  steps: int = 16,
                                  grid: Tuple[int, int, int] = (24, 24, 24)) -> torch.Tensor:
    """Integrated gradients in feature space; zero-feature baseline.

    Returns (B, T, H, W) absolute attribution.
    """
    head.eval()
    feats = feats.detach()
    baseline = torch.zeros_like(feats)
    diff = feats - baseline
    accum = torch.zeros_like(feats)
    for s in range(steps):
        a = (s + 0.5) / steps                                    # midpoint
        x = (baseline + a * diff).requires_grad_(True)
        logits = head(x)
        target = logits[:, target_class].sum()
        g = torch.autograd.grad(target, x)[0]
        accum = accum + g
    ig = (diff * accum / steps)                                  # (B, T, H, W, C)
    return ig.abs().sum(dim=-1).detach()                         # (B, T, H, W)


def occlusion_features(head: nn.Module, feats: torch.Tensor, target_class: int,
                       cube: Tuple[int, int, int] = (4, 4, 4),
                       stride: Tuple[int, int, int] = (4, 4, 4),
                       grid: Tuple[int, int, int] = (24, 24, 24)) -> torch.Tensor:
    """Slide a zero cube over the (T,H,W) grid; record drop in class logit.

    cube/stride default = (4,4,4)/(4,4,4) over a 24^3 grid -> 216 forwards.
    Returns (B, T, H, W) with positive drops (clamped).
    """
    head.eval()
    feats = feats.detach()
    B = feats.shape[0]
    with torch.no_grad():
        base_logits = head(feats)                                # (B, num_classes)
        base = base_logits[:, target_class]                      # (B,)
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
                    perturbed[:, tt:t1, hh:h1, ww:w1, :] = 0.0
                    logits = head(perturbed)
                    drop = (base - logits[:, target_class]).clamp(min=0.0)  # (B,)
                    sal[:, tt:t1, hh:h1, ww:w1] += drop.view(B, 1, 1, 1)
                    counts[:, tt:t1, hh:h1, ww:w1] += 1.0
    return (sal / counts.clamp(min=1.0)).detach()


# ===========================================================================
# Visualization helpers
# ===========================================================================
def _normalise01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < eps:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _upsample_to_volume(saliency: np.ndarray, target_dhw: Tuple[int, int, int]) -> np.ndarray:
    """saliency: (T, H, W). Trilinear upsample to target_dhw."""
    t = torch.from_numpy(saliency.astype(np.float32))[None, None]   # (1,1,T,H,W)
    up = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    return up[0, 0].numpy()


def _ct_window(slice2d: np.ndarray) -> np.ndarray:
    """slice2d in ~[-1,1] (HU/1000) -> normalised gray for display."""
    s = (slice2d.clip(-1.0, 1.0) + 1.0) * 0.5
    return s


def _overlay_grid(volume: np.ndarray, sal_volume: np.ndarray, slice_fracs=(0.3, 0.5, 0.7)) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Returns list of (gray_slice, heatmap_slice) for axial slices."""
    D = volume.shape[0]
    out = []
    for f in slice_fracs:
        z = int(D * f)
        out.append((_ct_window(volume[z]), _normalise01(sal_volume[z])))
    return out


def render_snapshot(
    out_path: Path,
    method_name: str,
    tag: str,
    probes: List["_Probe"],
    saliencies: List[np.ndarray],          # one (T,H,W) per probe
    target_dhw: Tuple[int, int, int] = VIZ_DHW,
    alpha: float = 0.45,
):
    """Saves a single PNG: rows = probes, cols = axial slices @ 30/50/70%."""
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
                ax.set_ylabel(f"{probe.name}\n{probe.label_str}", fontsize=7)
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
    feats: torch.Tensor          # (T,H,W,C) on CPU
    label: np.ndarray            # (num_classes,)
    target_class: int            # which class to attribute (a positive class)
    label_str: str
    viz_volume: np.ndarray       # (D,H,W) preview CT for overlay


class TrainingXAILogger:
    """Periodically dumps saliency snapshots into one folder per method.

    Layout
    ------
        out_dir/
          headattn/    init.png  epoch_000.png  epoch_002.png ... final.png
          gradcam/     (same)
          ig/          final.png   (slow -> only at the end)
          occlusion/   final.png   (slow -> only at the end)
    """

    def __init__(
        self,
        val_dataset: Dataset,
        category_names: Sequence[str],
        grid: Tuple[int, int, int],
        out_dir: Path,
        device: torch.device,
        num_probes: int = 4,
    ):
        self.categories = list(category_names)
        self.grid = grid
        self.out_dir = Path(out_dir)
        self.device = device
        self.num_probes = num_probes
        self.probes = self._select_probes(val_dataset)
        if not self.probes:
            raise RuntimeError("No suitable probes found in val_dataset (need at least one positive label).")
        print(f"[xai] selected {len(self.probes)} probes:")
        for p in self.probes:
            print(f"        {p.name}  target={self.categories[p.target_class]}  labels={p.label_str}")

    def _select_probes(self, ds: Dataset) -> List[_Probe]:
        chosen: List[_Probe] = []
        # Cap how many val items we try; with ~30% positive rate per class, 64 is
        # plenty for 4 probes. Avoids ever scanning the whole 632-vol val set.
        max_scan = min(len(ds), max(64, 8 * self.num_probes))
        for i in range(max_scan):
            if len(chosen) >= self.num_probes:
                break
            try:
                x, y, name = ds[i]                               # x: (T,H,W,C), y: (num_classes,)
            except Exception as e:
                print(f"[xai] load failed for ds[{i}]: {e}; skipping")
                continue
            y_np = y.numpy()
            pos = np.where(y_np > 0.5)[0]
            if pos.size == 0:
                continue
            target = int(pos[0])
            label_str = ",".join(self.categories[k] for k in pos.tolist())
            print(f"[xai] downloading preview CT for probe {len(chosen)+1}/{self.num_probes}: {name}", flush=True)
            try:
                viz = _preview_volume(name)
            except Exception as e:
                print(f"[xai] preview failed for {name}: {type(e).__name__}: {e}; skipping probe", flush=True)
                continue
            chosen.append(_Probe(
                name=name, feats=x.contiguous(), label=y_np,
                target_class=target, label_str=label_str, viz_volume=viz,
            ))
        return chosen

    def _stack_feats(self) -> torch.Tensor:
        # (n_probes, T, H, W, C) on device
        return torch.stack([p.feats for p in self.probes], dim=0).to(self.device)

    def _per_probe_targets(self) -> torch.Tensor:
        return torch.tensor([p.target_class for p in self.probes], dtype=torch.long, device=self.device)

    # -------- Main API --------
    def snapshot(self, head: nn.Module, tag: str):
        """Cheap saliencies during training (head_attention + gradcam)."""
        feats = self._stack_feats()
        # Class-agnostic head attention (one forward, batched)
        ha = head_attention(head, feats, grid=self.grid).cpu().numpy()  # (n,T,H,W)
        render_snapshot(self.out_dir / "headattn" / f"{tag}.png",
                        "Head attention", tag, self.probes, list(ha))

        # Class-specific Grad-CAM (one .backward per probe, since each has its own target_class)
        gcs = []
        for i, probe in enumerate(self.probes):
            g = gradcam_features(head, feats[i:i+1], probe.target_class, grid=self.grid)
            gcs.append(g[0].cpu().numpy())
        render_snapshot(self.out_dir / "gradcam" / f"{tag}.png",
                        "Grad-CAM (features)", tag, self.probes, gcs)
        print(f"[xai] snapshot {tag}: headattn + gradcam saved -> {self.out_dir}")

    def final_snapshot(self, head: nn.Module):
        """Expensive saliencies: IG + Occlusion (one PNG each)."""
        feats = self._stack_feats()
        # IG
        igs = []
        for i, probe in enumerate(self.probes):
            ig = integrated_gradients_features(head, feats[i:i+1], probe.target_class, grid=self.grid)
            igs.append(ig[0].cpu().numpy())
        render_snapshot(self.out_dir / "ig" / "final.png",
                        "Integrated Gradients (features)", "final",
                        self.probes, igs)
        print(f"[xai] final IG saved -> {self.out_dir/'ig'/'final.png'}")

        # Occlusion (4x4x4 cubes over 24x24x24 grid -> 216 forwards per probe)
        occs = []
        for i, probe in enumerate(self.probes):
            o = occlusion_features(head, feats[i:i+1], probe.target_class, grid=self.grid)
            occs.append(o[0].cpu().numpy())
        render_snapshot(self.out_dir / "occlusion" / "final.png",
                        "Occlusion (features)", "final",
                        self.probes, occs)
        print(f"[xai] final occlusion saved -> {self.out_dir/'occlusion'/'final.png'}")
