"""
Swin UNETR encoder + classification head for BraTS 2020 glioma GRADE
classification (HGG vs LGG) with explainability (XAI) during training and on
test cases.

WHY THIS DESIGN
---------------
* Model    : we reuse the MONAI Swin UNETR *encoder* (swinViT) — the exact same
             3D transformer backbone from the segmentation work — and bolt a
             small global-pool + linear classification head on the deepest
             encoder feature. The encoder is initialised from the official
             BraTS21 pretrained fold-1 weights (Dice 0.9059), so it already
             "knows" tumor appearance. This gives strong features on a small
             dataset (369 volumes) and lets every XAI primitive from the
             segmentation pipeline transfer directly.
* Data     : the Kaggle `awsaf49/brats2020-training-data` zip stores each volume
             as 155 per-slice .h5 files. This is ONLY a storage format. We
             reconstruct full 3D volumes (stack the 155 slices), brain-crop and
             resample to 96^3, and cache them. The model always sees a whole 3D
             volume — no slice-wise processing, full spatial context preserved.
* Labels   : grade comes ONLY from name_mapping.csv (volume_N -> row N ->
             Grade). HGG=1, LGG=0. ~293 HGG vs 76 LGG -> class-weighted loss +
             stratified splits.
* XAI       : Grad-CAM, Integrated Gradients, Occlusion and Attention, each
             adapted to explain the predicted CLASS logit (instead of a seg
             region). Grounding is evaluated against the known whole-tumor mask
             (AUC / AUPRC / pointing-game / mass-inside-tumor) — i.e. "does the
             grade decision come from looking at the tumor?".
* XAI cadence:
    - DURING TRAINING: 3 fixed probe volumes are explained every few epochs and
      rendered as a per-method time-lapse (columns = epochs) so we can watch the
      model's attention become grounded as it learns — exactly like the seg
      training time-lapse.
    - ON TEST: 4 held-out volumes get a full per-method figure (columns = the
      most-tumor axial slices) plus grounding metrics.

Memory safety (16 GB GPUs): everything runs at 96^3, XAI temporarily disables
gradient checkpointing then always restores it (try/finally), intermediates are
freed between methods, and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

Example
-------
    conda activate 3dxai
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python "swinunetr+classificationhead.py" --epochs 40
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import io
import csv
import json
import zipfile
import argparse
import importlib.util
from glob import glob

import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, f1_score

from monai.networks.nets import SwinUNETR


# ---------------------------------------------------------------------------
# Reuse the validated XAI primitives from the segmentation script. We import it
# as a module so we can call its helpers (_norm01, _window, _best_slices,
# tumor_crop_bounds, xai_localization_metrics, set_checkpointing, the Swin
# attention reassembly, the colour maps, ensure_checkpoint, ...).
# ---------------------------------------------------------------------------
_BASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "seg", "swinunetr.py")
_spec = importlib.util.spec_from_file_location("seg_base", _BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

# MONAI 1.3 + NumPy 2.x compatibility shim (2**32 overflows uint32 seeds).
import monai.transforms.transform as _mt  # noqa: E402
import monai.transforms.compose as _mc    # noqa: E402
_SAFE_MAX_SEED = int(np.iinfo(np.uint32).max)
_mt.MAX_SEED = _SAFE_MAX_SEED
_mc.MAX_SEED = _SAFE_MAX_SEED


# ===========================================================================
# Constants
# ===========================================================================
CLASS_NAMES = ["LGG", "HGG"]            # index 0 = LGG, 1 = HGG
# h5 'image' channel order for this Kaggle dataset is [flair, t1, t1ce, t2].
# The pretrained Swin UNETR expects [flair, t1ce, t1, t2]; reorder accordingly.
CHANNEL_REORDER = [0, 2, 1, 3]
MODALITIES = ["flair", "t1ce", "t1", "t2"]   # order AFTER reorder
DISPLAY_MOD = "t1ce"                          # background for the overlays

METHOD_CMAP = base.METHOD_CMAP
METHOD_LABEL = base.METHOD_LABEL

# Inside-zip path prefix for the per-slice h5 files / csvs.
ZIP_DATA_PREFIX = "BraTS2020_training_data/content/data"


def parse_args():
    p = argparse.ArgumentParser(
        description="Swin UNETR encoder + head: BraTS2020 HGG/LGG grade "
                    "classification with training-time and test-time XAI.")
    # ---- data ----
    p.add_argument("--zip_path",
                   default="local/brainmridataset/brats2020-training-data.zip",
                   help="Path to the awsaf49 BraTS2020 training-data zip.")
    p.add_argument("--cache_dir",
                   default="local/3dxai-mr/classification/cache96",
                   help="Where the preprocessed 96^3 volumes (.npz) are cached.")
    p.add_argument("--output_dir",
                   default="local/3dxai-mr/classification/outputs",
                   help="Root output dir (figures, metrics, checkpoints).")
    p.add_argument("--roi", type=int, default=96,
                   help="Cubic side the volumes are resampled to (and model input).")
    p.add_argument("--max_volumes", type=int, default=0,
                   help="If >0, only preprocess/use this many volumes (debug).")
    p.add_argument("--force_preprocess", action="store_true",
                   help="Rebuild the cache even if it already exists.")
    # ---- model / init ----
    p.add_argument("--feature_size", type=int, default=48)
    p.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    p.add_argument("--fold", type=int, default=1, choices=[0, 1, 2, 3, 4])
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--freeze_encoder", action="store_true",
                   help="Freeze the Swin encoder and train only the head.")
    # ---- training ----
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--device", default="cuda:0")
    # ---- XAI ----
    p.add_argument("--xai_methods", nargs="*",
                   default=["gradcam", "ig", "occlusion", "attention"],
                   choices=["gradcam", "ig", "occlusion", "attention"])
    p.add_argument("--xai_every", type=int, default=5,
                   help="Run the training-time probe XAI every N epochs (and at 0).")
    p.add_argument("--num_probes", type=int, default=3,
                   help="How many training volumes to track as XAI probes.")
    p.add_argument("--probe_cases", nargs="*", default=None,
                   help="Explicit probe volume ids (e.g. 001 045). Overrides auto.")
    p.add_argument("--num_test_xai", type=int, default=4,
                   help="How many test volumes to run full XAI on.")
    p.add_argument("--test_xai_cases", nargs="*", default=None,
                   help="Explicit test volume ids for XAI. Overrides auto.")
    p.add_argument("--cam_layer", default="swinViT.layers2.0",
                   help="Encoder module whose feature map drives Grad-CAM.")
    p.add_argument("--ig_steps", type=int, default=16)
    p.add_argument("--occ_size", type=int, default=16)
    p.add_argument("--occ_stride", type=int, default=16)
    p.add_argument("--xai_slices", type=int, default=4,
                   help="Axial slices shown per test XAI figure.")
    p.add_argument("--skip_train", action="store_true",
                   help="Load best checkpoint and only run test XAI.")
    return p.parse_args()


# ===========================================================================
# Preprocessing: per-slice h5 -> cached 96^3 volumes
# ===========================================================================
def _zip_name(vol, sl):
    return f"{ZIP_DATA_PREFIX}/volume_{vol}_slice_{sl}.h5"


def load_grade_labels(zf):
    """Return {volume_int: label} from name_mapping.csv (volume_N -> row N)."""
    raw = zf.read(f"{ZIP_DATA_PREFIX}/name_mapping.csv").decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    labels = {}
    for i, r in enumerate(rows, start=1):       # row i  <->  volume_i
        grade = r["Grade"].strip().upper()
        labels[i] = 1 if grade == "HGG" else 0
    return labels


def reconstruct_volume(zf, vol, n_slices=155):
    """Stack the 155 per-slice h5 files into full 3D image + whole-tumor mask.

    Returns image (4, H, W, D) float32 in pretrained channel order, and a
    boolean whole-tumor mask (H, W, D).
    """
    imgs, masks = [], []
    for sl in range(n_slices):
        with h5py.File(io.BytesIO(zf.read(_zip_name(vol, sl))), "r") as h:
            imgs.append(np.asarray(h["image"], dtype=np.float32))   # (H,W,4)
            masks.append(np.asarray(h["mask"], dtype=np.uint8))     # (H,W,3)
    img = np.stack(imgs, axis=2)                # (H, W, D, 4)
    msk = np.stack(masks, axis=2)               # (H, W, D, 3)
    img = np.transpose(img, (3, 0, 1, 2))       # (4, H, W, D)
    img = img[CHANNEL_REORDER]                  # -> [flair, t1ce, t1, t2]
    wt = msk.any(axis=-1)                       # whole-tumor (H, W, D) bool
    return img, wt


def _resample(vol_chw_d, size, mode):
    """Resample (C,H,W,D) or (H,W,D) to (size,size,size)."""
    t = torch.from_numpy(np.ascontiguousarray(vol_chw_d)).float()
    if t.ndim == 3:
        t = t[None, None]                       # (1,1,H,W,D)
        out = F.interpolate(t, size=(size,) * 3, mode=mode,
                            align_corners=False if mode == "trilinear" else None)
        return out[0, 0]
    t = t[None]                                 # (1,C,H,W,D)
    out = F.interpolate(t, size=(size,) * 3, mode=mode,
                        align_corners=False if mode == "trilinear" else None)
    return out[0]


def preprocess_one(img, wt, size):
    """Brain-crop, resample to size^3, z-score per modality. Returns
    image f16 (4,s,s,s), tumor u8 (s,s,s), brain u8 (s,s,s)."""
    brain_full = img.sum(0) > 0
    if brain_full.any():
        idx = np.argwhere(brain_full)
        lo = idx.min(0)
        hi = idx.max(0) + 1
        sl = tuple(slice(lo[a], hi[a]) for a in range(3))
        img = img[:, sl[0], sl[1], sl[2]]
        wt = wt[sl[0], sl[1], sl[2]]

    img_r = _resample(img, size, "trilinear").numpy()              # (4,s,s,s)
    wt_r = _resample(wt.astype(np.float32), size, "nearest").numpy() > 0.5
    brain_r = (img_r.sum(0) > 0)

    out = np.zeros_like(img_r, dtype=np.float32)
    for c in range(img_r.shape[0]):
        vals = img_r[c][brain_r]
        if vals.size > 0 and vals.std() > 0:
            out[c] = (img_r[c] - vals.mean()) / (vals.std() + 1e-8)
    out[:, ~brain_r] = 0.0
    return (out.astype(np.float16),
            wt_r.astype(np.uint8),
            brain_r.astype(np.uint8))


def ensure_cache(args):
    """Build the 96^3 npz cache from the zip if missing. Returns {vol_id: label}."""
    os.makedirs(args.cache_dir, exist_ok=True)
    label_path = os.path.join(args.cache_dir, "labels.json")

    if (not args.force_preprocess and os.path.isfile(label_path)
            and glob(os.path.join(args.cache_dir, "vol_*.npz"))):
        with open(label_path) as fh:
            return {k: int(v) for k, v in json.load(fh).items()}

    print(f"[prep] building cache at {args.cache_dir} from {args.zip_path}")
    labels_out = {}
    with zipfile.ZipFile(args.zip_path) as zf:
        grade = load_grade_labels(zf)
        vols = sorted(grade.keys())
        if args.max_volumes > 0:
            vols = vols[:args.max_volumes]
        for n, vol in enumerate(vols, start=1):
            vid = f"{vol:03d}"
            npz = os.path.join(args.cache_dir, f"vol_{vid}.npz")
            if os.path.isfile(npz) and not args.force_preprocess:
                labels_out[vid] = grade[vol]
                continue
            img, wt = reconstruct_volume(zf, vol)
            image, tumor, brain = preprocess_one(img, wt, args.roi)
            np.savez_compressed(npz, image=image, tumor=tumor, brain=brain,
                                label=grade[vol])
            labels_out[vid] = grade[vol]
            if n % 20 == 0 or n == len(vols):
                print(f"[prep]  {n}/{len(vols)} volumes cached "
                      f"(last vol_{vid}, label={CLASS_NAMES[grade[vol]]})")
    with open(label_path, "w") as fh:
        json.dump(labels_out, fh, indent=2)
    return labels_out


def reconstruct_display(zip_path, vid):
    """Reconstruct the FULL-resolution brain-cropped display anatomy + tumor mask.

    This applies the SAME brain crop as `preprocess_one` but WITHOUT the 96^3
    resize, so the XAI figures render on crisp native-resolution anatomy
    (~134x165x144) instead of the blurry 96^3 z-scored cube. Heatmaps are
    later upsampled to this shape for display only — the XAI math and grounding
    metrics still run at 96^3 and are unaffected.
    """
    vol = int(vid)
    with zipfile.ZipFile(zip_path) as zf:
        img, wt = reconstruct_volume(zf, vol)          # (4,H,W,D), (H,W,D)
    brain_full = img.sum(0) > 0
    if brain_full.any():
        idx = np.argwhere(brain_full)
        lo = idx.min(0)
        hi = idx.max(0) + 1
        sl = tuple(slice(lo[a], hi[a]) for a in range(3))
        img = img[:, sl[0], sl[1], sl[2]]
        wt = wt[sl[0], sl[1], sl[2]]
    anat = img[MODALITIES.index(DISPLAY_MOD)].astype(np.float32)
    brain = img.sum(0) > 0
    return {"anat": anat, "tumor": wt.astype(bool), "brain": brain}


def load_case(args, vid):
    """Load a cached volume. Returns dict with torch image (1,4,s,s,s) and the
    tumor/brain bool masks (96^3) plus a full-resolution display block for the
    figures."""
    d = np.load(os.path.join(args.cache_dir, f"vol_{vid}.npz"))
    image = torch.from_numpy(d["image"].astype(np.float32)).unsqueeze(0)
    tumor = d["tumor"].astype(bool)
    brain = d["brain"].astype(bool)
    label = int(d["label"])
    anat = d["image"][MODALITIES.index(DISPLAY_MOD)].astype(np.float32)
    disp = reconstruct_display(args.zip_path, vid)
    return {"vid": vid, "image": image, "tumor": tumor, "brain": brain,
            "label": label, "anat": anat, "disp": disp}


# ===========================================================================
# Dataset
# ===========================================================================
class ClsDataset(torch.utils.data.Dataset):
    def __init__(self, vids, labels, cache_dir, train=False):
        self.vids = vids
        self.labels = labels
        self.cache_dir = cache_dir
        self.train = train

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, i):
        vid = self.vids[i]
        d = np.load(os.path.join(self.cache_dir, f"vol_{vid}.npz"))
        img = torch.from_numpy(d["image"].astype(np.float32))      # (4,s,s,s)
        if self.train:
            # Random axis flips (spatial dims 1,2,3).
            for ax in (1, 2, 3):
                if torch.rand(1).item() < 0.5:
                    img = torch.flip(img, dims=[ax])
            # Multiplicative intensity scale keeps the zero background at zero.
            img = img * (1.0 + (torch.rand(1).item() - 0.5) * 0.2)
        return img, int(d["label"])


# ===========================================================================
# Model: Swin UNETR encoder (swinViT) + classification head
# ===========================================================================
class SwinClassifier(nn.Module):
    """Pretrained Swin encoder + global-pool linear head.

    forward returns class logits (B, num_classes). The deepest encoder feature
    (16*feature_size channels) is global-average-pooled. The intermediate
    encoder stages remain hookable for Grad-CAM / attention XAI.
    """
    def __init__(self, swin_unetr, feature_size=48, num_classes=2, dropout=0.3):
        super().__init__()
        self.swinViT = swin_unetr.swinViT      # reuse the pretrained encoder
        bottleneck = 16 * feature_size
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(bottleneck, num_classes)

    def forward(self, x):
        hidden = self.swinViT(x)               # list of 5 feature maps
        feat = hidden[4]                       # (B, 16*fs, s/32, s/32, s/32)
        pooled = self.drop(torch.flatten(self.pool(feat), 1))
        return self.fc(pooled)


def build_model(args, device):
    backbone = SwinUNETR(
        img_size=(args.roi,) * 3,
        in_channels=4,
        out_channels=3,
        feature_size=args.feature_size,
        use_checkpoint=True,
    )
    if args.init == "pretrained":
        class _A:
            checkpoint = None
            fold = args.fold
        ckpt_path = base.ensure_checkpoint(_A)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = backbone.load_state_dict(state, strict=False)
        print(f"[model] encoder initialised from pretrained fold{args.fold} "
              f"({len(missing)} missing / {len(unexpected)} unexpected keys)")
    else:
        print("[model] encoder initialised from SCRATCH")

    model = SwinClassifier(backbone, feature_size=args.feature_size,
                           num_classes=len(CLASS_NAMES), dropout=args.dropout)
    if args.freeze_encoder:
        for prm in model.swinViT.parameters():
            prm.requires_grad_(False)
        print("[model] Swin encoder FROZEN (training head only)")
    return model.to(device)


# ===========================================================================
# XAI methods (adapted to explain a CLASS logit)
# ===========================================================================
def _brain_bounds(brain):
    idx = np.argwhere(brain)
    if idx.size == 0:
        s = brain.shape
        return tuple((0, s[a]) for a in range(3))
    lo = idx.min(0)
    hi = idx.max(0) + 1
    return tuple((int(lo[a]), int(hi[a])) for a in range(3))


def grad_cam_cls(model, x, target, layer_module):
    """3D Grad-CAM for the target class at an encoder feature map."""
    store = {}
    fh = layer_module.register_forward_hook(
        lambda m, i, o: store.__setitem__("a", o))
    bh = layer_module.register_full_backward_hook(
        lambda m, gi, go: store.__setitem__("g", go[0]))
    model.zero_grad(set_to_none=True)
    logits = model(x)
    logits[0, target].backward()
    fh.remove(); bh.remove()
    A, G = store["a"], store["g"]               # (1, K, d, d, d)
    weights = G.mean(dim=(2, 3, 4), keepdim=True)
    cam = torch.relu((weights * A).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear",
                        align_corners=False)
    return base._norm01(cam[0, 0].detach()).cpu().numpy()


def integrated_gradients_cls(model, x, target, steps):
    """Integrated gradients of the target-class logit to the 4-channel input."""
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for i in range(1, steps + 1):
        xi = (baseline + (i / steps) * (x - baseline)).clone().requires_grad_(True)
        S = model(xi)[0, target]
        total += torch.autograd.grad(S, xi)[0]
    attr = ((x - baseline) * (total / steps))[0].clamp(min=0)
    return base._norm01(attr.sum(0).detach()).cpu().numpy()


def occlusion_cls(model, x, target, occ, stride, bounds):
    """Slide a zero occluder over the brain; record the drop in the target-class
    softmax probability -> faithfulness heatmap.

    The prob-drops are stored on a COARSE grid (one value per occluder centre)
    and trilinear-upsampled to the full volume, exactly like Grad-CAM upsamples
    a coarse feature map. This yields a smooth heatmap instead of the blocky
    16^3 squares that painting each occluder footprint directly would give.
    """
    device = x.device
    with torch.no_grad():
        base_p = torch.softmax(model(x), dim=1)[0, target]
    (zlo, zhi), (ylo, yhi), (xlo, xhi) = bounds
    zs = list(range(zlo, max(zlo + 1, zhi), stride))
    ys = list(range(ylo, max(ylo + 1, yhi), stride))
    xs = list(range(xlo, max(xlo + 1, xhi), stride))
    grid = torch.zeros(len(zs), len(ys), len(xs), device=device)
    for iz, z in enumerate(zs):
        for iy, y in enumerate(ys):
            for ix, xx in enumerate(xs):
                x2 = x.clone()
                x2[:, :, z:z + occ, y:y + occ, xx:xx + occ] = 0
                with torch.no_grad():
                    p = torch.softmax(model(x2), dim=1)[0, target]
                grid[iz, iy, ix] = (base_p - p).clamp(min=0)
    # Smoothly interpolate the coarse drop grid back over the brain bounding box.
    full = torch.zeros(x.shape[2:], device=device)
    box = F.interpolate(grid[None, None],
                        size=(zhi - zlo, yhi - ylo, xhi - xlo),
                        mode="trilinear", align_corners=True)[0, 0]
    full[zlo:zhi, ylo:yhi, xlo:xhi] = box
    return base._norm01(full).cpu().numpy()


def attention_cls(model, x, target):
    """Gradient-weighted (Chefer-style) Swin attention for the target class,
    aggregated over the four encoder stages."""
    mods = dict(model.swinViT.named_modules())
    captured, handles = {}, []
    stages = list(base.SWIN_DOWNSAMPLE)
    for stage in stages:
        sm = mods[f"{stage}.0.blocks.0.attn.softmax"]
        handles.append(sm.register_forward_hook(
            lambda m, i, o, s=stage: captured.__setitem__(s, o)))
    model.zero_grad(set_to_none=True)
    logits = model(x)
    S = logits[0, target]
    attn = [captured[s] for s in stages]
    grads = torch.autograd.grad(S, attn, retain_graph=False)
    for h in handles:
        h.remove()

    in_side = x.shape[2]
    maps = []
    for stage, A, Gr in zip(stages, attn, grads):
        grid = in_side // base.SWIN_DOWNSAMPLE[stage]
        nwin = round(A.shape[0] ** (1 / 3))
        ws = round(A.shape[-1] ** (1 / 3))
        rel = (A * Gr).clamp(min=0).mean(dim=1)
        tok = rel.mean(dim=1)
        vol = base._reassemble_windows(tok.detach(), grid, nwin, ws)
        vol = F.interpolate(vol[None, None], size=x.shape[2:],
                            mode="trilinear", align_corners=False)[0, 0]
        maps.append(base._norm01(vol))
    return base._norm01(torch.stack(maps).mean(0)).cpu().numpy()


@torch.no_grad()
def predict(model, x):
    """Return (pred_class, prob_vector) for a single volume on the model."""
    model.eval()
    probs = torch.softmax(model(x), dim=1)[0]
    return int(probs.argmax().item()), probs.detach().cpu().numpy()


def compute_xai(model, case, args, device, methods):
    """Run the requested XAI methods on one case (already on `device` ready).

    Returns (heats, target, pred, probs, grounding) where heats[method] is a
    full 96^3 heatmap and grounding[method] is the localization-vs-tumor dict.
    The explained target is the model's PREDICTED class.
    """
    x = case["image"].to(device)
    target, probs = predict(model, x)

    cam_module = dict(model.named_modules())[args.cam_layer]
    bounds = _brain_bounds(case["brain"])
    heats, grounding = {}, {}

    def free():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "gradcam" in methods:
        heats["gradcam"] = grad_cam_cls(model, x, target, cam_module)
        model.zero_grad(set_to_none=True); free()
    if "ig" in methods:
        heats["ig"] = integrated_gradients_cls(model, x, target, args.ig_steps)
        free()
    if "occlusion" in methods:
        heats["occlusion"] = occlusion_cls(model, x, target, args.occ_size,
                                            args.occ_stride, bounds)
        free()
    if "attention" in methods:
        heats["attention"] = attention_cls(model, x, target)
        model.zero_grad(set_to_none=True); free()

    for m, h in heats.items():
        grounding[m] = base.xai_localization_metrics(h, case["tumor"], case["brain"])

    del x
    free()
    return heats, target, probs, grounding


# ===========================================================================
# Visualization
# ===========================================================================
def _upsample_to(heat, shape):
    """Trilinear-upsample a 3D heatmap to `shape` (for display only)."""
    t = torch.from_numpy(np.ascontiguousarray(heat)).float()[None, None]
    out = F.interpolate(t, size=tuple(int(s) for s in shape),
                        mode="trilinear", align_corners=False)
    return out[0, 0].numpy()


def _robust01(heat, brain, pct=99.0):
    """Normalize by the `pct`-percentile of positive in-brain values.

    Global max normalization gets crushed by a single hot outlier voxel, which
    is what made IG look "all blue" and occlusion "all dark". Using a high
    percentile keeps the meaningful signal visible.
    """
    vals = heat[brain & (heat > 0)]
    if vals.size == 0:
        return np.zeros_like(heat, dtype=np.float32)
    hi = float(np.percentile(vals, pct))
    if hi <= 0:
        hi = float(vals.max())
    return np.clip(heat / (hi + 1e-8), 0, 1).astype(np.float32)


def _prep_heat_display(heat96, disp):
    """Upsample a 96^3 heatmap to the display anatomy, robust-normalize, and
    zero outside the brain so only meaningful signal is shown."""
    up = _upsample_to(heat96, disp["anat"].shape)
    up = _robust01(up, disp["brain"])
    up[~disp["brain"]] = 0.0
    return up


def _heat_rgba(heat2d, cmap_name, thresh=0.08, amax=0.7):
    """Map a normalized 2D heatmap to RGBA with intensity-proportional alpha.

    A flat alpha tints near-zero regions with the colormap floor colour (the
    "weird hue over the whole image"). Making alpha proportional to intensity
    and fully transparent below `thresh` keeps the background clean grayscale
    and shows only the focused hot region.
    """
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(np.clip(heat2d, 0, 1))
    alpha = np.clip((heat2d - thresh) / (1.0 - thresh), 0, 1) * amax
    alpha[heat2d < thresh] = 0.0
    rgba[..., 3] = alpha
    return rgba.astype(np.float32)


def save_test_xai_figure(case, heats, target, probs, out_path, n_slices,
                         methods):
    """Per-case test figure: row 0 = tumor GT, rows below = XAI methods;
    columns = the most-tumor axial slices. Matches the segmentation style."""
    disp = case["disp"]
    anat = disp["anat"]
    tumor = disp["tumor"]
    slices = base._best_slices(tumor, n_slices)
    n_rows = 1 + len(methods)
    n_cols = len(slices)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False)

    disp_heats = {m: _prep_heat_display(heats[m], disp) for m in methods}

    for j, z in enumerate(slices):
        bg = np.rot90(base._window(anat[:, :, z]))
        axes[0][j].imshow(bg, cmap="gray", interpolation="bilinear")
        ov = np.zeros((*tumor[:, :, z].shape, 4), dtype=np.float32)
        ov[tumor[:, :, z]] = [0.9, 0.1, 0.1, 0.45]
        axes[0][j].imshow(np.rot90(ov), interpolation="nearest")
        axes[0][j].set_title(f"z={z}", fontsize=10)
        for r, meth in enumerate(methods, start=1):
            axes[r][j].imshow(bg, cmap="gray", interpolation="bilinear")
            rgba = _heat_rgba(disp_heats[meth][:, :, z],
                              METHOD_CMAP.get(meth, "jet"))
            axes[r][j].imshow(np.rot90(rgba), interpolation="bilinear")
            if tumor[:, :, z].any():
                axes[r][j].contour(np.rot90(tumor[:, :, z]).astype(float),
                                   levels=[0.5], colors="w", linewidths=0.7)

    row_titles = ["Tumor (GT)"] + [METHOD_LABEL.get(m, m) for m in methods]
    for r in range(n_rows):
        axes[r][0].set_ylabel(row_titles[r], fontsize=12, rotation=90, labelpad=12)
        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])

    pred_name = CLASS_NAMES[target]
    true_name = CLASS_NAMES[case["label"]]
    ok = "OK" if target == case["label"] else "WRONG"
    fig.suptitle(f"vol_{case['vid']}   pred={pred_name} ({probs[target]:.2f})   "
                 f"true={true_name}   [{ok}]   — where the model looks to decide grade",
                 fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


class ProbeState:
    """A fixed training volume tracked across epochs for the XAI time-lapse."""
    def __init__(self, case, methods):
        self.case = case
        self.vid = case["vid"]
        self.disp = case["disp"]
        self.z = base._best_slices(self.disp["tumor"], 1)[0]   # fixed display slice
        self.timelapse = {m: {} for m in methods}          # method -> {epoch: 2D heat}
        self.pred = {}                                     # epoch -> (cls, conf)
        self.metrics = {}                                  # epoch -> method -> dict


def save_probe_timelapse(probe, args, out_path, methods):
    """Per-probe drift grid: rows = tumor GT + methods, cols = epochs."""
    z = probe.z
    anat = probe.disp["anat"]
    tumor = probe.disp["tumor"]
    epochs = sorted({e for m in methods for e in probe.timelapse[m]})
    if not epochs:
        return
    n_rows = 1 + len(methods)
    n_cols = len(epochs)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False)

    bg = np.rot90(base._window(anat[:, :, z]))
    gt2d = tumor[:, :, z]
    gt_rot = np.rot90(gt2d.astype(float))
    gt_ov = np.zeros((*gt2d.shape, 4), dtype=np.float32)
    gt_ov[gt2d] = [0.9, 0.1, 0.1, 0.45]
    gt_ov_rot = np.rot90(gt_ov)

    for j, ep in enumerate(epochs):
        axes[0][j].imshow(bg, cmap="gray", interpolation="bilinear")
        axes[0][j].imshow(gt_ov_rot, interpolation="nearest")
        cls, conf = probe.pred.get(ep, (None, 0.0))
        tag = f"epoch {ep}"
        if cls is not None:
            tag += f"\npred={CLASS_NAMES[cls]} ({conf:.2f})"
        axes[0][j].set_title(tag, fontsize=11)
        for r, meth in enumerate(methods, start=1):
            axes[r][j].imshow(bg, cmap="gray", interpolation="bilinear")
            heat = probe.timelapse[meth].get(ep)
            if heat is not None:
                rgba = _heat_rgba(heat, METHOD_CMAP.get(meth, "jet"))
                axes[r][j].imshow(np.rot90(rgba), interpolation="bilinear")
            if gt2d.any():
                axes[r][j].contour(gt_rot, levels=[0.5], colors="w", linewidths=0.7)

    row_titles = ["Tumor (GT)"] + [METHOD_LABEL.get(m, m) for m in methods]
    for r in range(n_rows):
        axes[r][0].set_ylabel(row_titles[r], fontsize=12, rotation=90, labelpad=12)
        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])

    true_name = CLASS_NAMES[probe.case["label"]]
    fig.suptitle(f"vol_{probe.vid}  (true={true_name})   XAI grounding drift over "
                 f"training (slice z={z})", fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run_probe(model, probe, epoch, args, device):
    """Compute the probe's XAI at this epoch, store the fixed-slice maps + the
    grounding metrics, and re-render the time-lapse. Memory-safe: checkpointing
    is disabled only here and ALWAYS restored in `finally`."""
    def free():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    model.eval()
    base.set_checkpointing(model, False)
    model.zero_grad(set_to_none=True)
    free()
    try:
        heats, target, probs, grounding = compute_xai(
            model, probe.case, args, device, args.xai_methods)
        z = probe.z
        for m in args.xai_methods:
            probe.timelapse[m][epoch] = _prep_heat_display(heats[m], probe.disp)[:, :, z]
        probe.pred[epoch] = (target, float(probs[target]))
        probe.metrics[epoch] = grounding

        case_dir = os.path.join(args.output_dir, "train_xai", f"vol_{probe.vid}")
        os.makedirs(case_dir, exist_ok=True)
        save_probe_timelapse(probe, args, os.path.join(case_dir, "timelapse.png"),
                             args.xai_methods)
        with open(os.path.join(case_dir, "grounding_by_epoch.json"), "w") as fh:
            json.dump(probe.metrics, fh, indent=2)
        gm = grounding.get("occlusion", grounding[args.xai_methods[0]])
        print(f"[xai]  epoch {epoch:3d}  probe vol_{probe.vid}: "
              f"pred={CLASS_NAMES[target]}({probs[target]:.2f}) "
              f"occ_AUC={gm['auc']:.3f} mass={gm['mass_inside_gt']:.3f}")
    finally:
        model.zero_grad(set_to_none=True)
        base.set_checkpointing(model, True)
        model.train()
        free()


# ===========================================================================
# Splits / evaluation
# ===========================================================================
def stratified_split(labels, val_frac, test_frac, seed):
    """Deterministic stratified train/val/test split of {vid: label}."""
    rng = np.random.default_rng(seed)
    by_cls = {0: [], 1: []}
    for vid, y in sorted(labels.items()):
        by_cls[y].append(vid)
    train, val, test = [], [], []
    for y, vids in by_cls.items():
        vids = list(vids)
        rng.shuffle(vids)
        n = len(vids)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        test += vids[:n_test]
        val += vids[n_test:n_test + n_val]
        train += vids[n_test + n_val:]
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


@torch.no_grad()
def evaluate(model, vids, labels, args, device):
    """Compute accuracy / F1 / AUC / confusion matrix over a split."""
    model.eval()
    ys, preds, scores = [], [], []
    for vid in vids:
        d = np.load(os.path.join(args.cache_dir, f"vol_{vid}.npz"))
        x = torch.from_numpy(d["image"].astype(np.float32)).unsqueeze(0).to(device)
        prob = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        ys.append(int(d["label"]))
        preds.append(int(prob.argmax()))
        scores.append(float(prob[1]))            # P(HGG)
        del x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ys = np.array(ys); preds = np.array(preds); scores = np.array(scores)
    out = {
        "accuracy": float(accuracy_score(ys, preds)),
        "f1": float(f1_score(ys, preds, zero_division=0)),
        "auc": float(roc_auc_score(ys, scores)) if len(set(ys)) > 1 else float("nan"),
        "confusion": confusion_matrix(ys, preds, labels=[0, 1]).tolist(),
        "n": int(len(ys)),
    }
    return out


def save_curves(history, out_path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = [h["epoch"] for h in history]
    ax[0].plot(ep, [h["train_loss"] for h in history], "-o", ms=3)
    ax[0].set_title("train loss"); ax[0].set_xlabel("epoch"); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [h["val_acc"] for h in history], "-o", ms=3, label="val acc")
    ax[1].plot(ep, [h["val_auc"] for h in history], "-s", ms=3, label="val AUC")
    ax[1].set_title("validation"); ax[1].set_xlabel("epoch")
    ax[1].set_ylim(0, 1.02); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- data ----
    labels = ensure_cache(args)
    if args.max_volumes > 0:
        labels = {k: v for k, v in labels.items()
                  if int(k) <= args.max_volumes}
    n_hgg = sum(v == 1 for v in labels.values())
    n_lgg = sum(v == 0 for v in labels.values())
    print(f"[data] {len(labels)} volumes  HGG={n_hgg}  LGG={n_lgg}")

    train_ids, val_ids, test_ids = stratified_split(
        labels, args.val_frac, args.test_frac, args.seed)
    print(f"[data] split  train={len(train_ids)}  val={len(val_ids)}  "
          f"test={len(test_ids)}")

    # ---- model ----
    model = build_model(args, device)
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best.pt")

    # ---- probes (training-time XAI) ----
    if args.probe_cases:
        probe_ids = args.probe_cases
    else:
        # Pick a mix of classes for variety, deterministically.
        hgg = [v for v in train_ids if labels[v] == 1]
        lgg = [v for v in train_ids if labels[v] == 0]
        probe_ids = (lgg[:1] + hgg[:args.num_probes - 1])[:args.num_probes]
    probes = [ProbeState(load_case(args, vid), args.xai_methods)
              for vid in probe_ids]
    print(f"[xai] training probes: {[p.vid for p in probes]}")

    if args.skip_train and os.path.isfile(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        print(f"[train] skipped; loaded {best_path}")
    else:
        # Class-weighted loss for the 3.9:1 imbalance.
        w = torch.tensor([1.0 / max(n_lgg, 1), 1.0 / max(n_hgg, 1)],
                         dtype=torch.float32, device=device)
        w = w / w.sum() * 2.0
        criterion = nn.CrossEntropyLoss(weight=w)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr,
                                      weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        train_ds = ClsDataset(train_ids, labels, args.cache_dir, train=True)
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
            drop_last=False)

        history = []
        best_auc = -1.0

        # Probe BEFORE any training (epoch 0) -> the pretrained-encoder baseline.
        for pr in probes:
            run_probe(model, pr, 0, args, device)

        for epoch in range(1, args.epochs + 1):
            model.train()
            base.set_checkpointing(model, True)
            running = 0.0
            for img, y in train_loader:
                img = img.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(img)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += loss.item() * img.size(0)
                del img, y, logits, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            train_loss = running / len(train_ds)

            val = evaluate(model, val_ids, labels, args, device)
            history.append({"epoch": epoch, "train_loss": train_loss,
                            "val_acc": val["accuracy"], "val_auc": val["auc"],
                            "val_f1": val["f1"]})
            print(f"[train] epoch {epoch:3d}/{args.epochs}  loss={train_loss:.4f}  "
                  f"val_acc={val['accuracy']:.3f}  val_auc={val['auc']:.3f}  "
                  f"val_f1={val['f1']:.3f}")

            cur = val["auc"] if not np.isnan(val["auc"]) else val["accuracy"]
            if cur > best_auc:
                best_auc = cur
                torch.save(model.state_dict(), best_path)

            if epoch % args.xai_every == 0 or epoch == args.epochs:
                for pr in probes:
                    run_probe(model, pr, epoch, args, device)

        save_curves(history, os.path.join(args.output_dir, "training_curves.png"))
        with open(os.path.join(args.output_dir, "training_history.json"), "w") as fh:
            json.dump(history, fh, indent=2)
        # Reload best for test.
        if os.path.isfile(best_path):
            model.load_state_dict(torch.load(best_path, map_location=device))
            print(f"[train] loaded best checkpoint (val score {best_auc:.3f})")

    # ---- final test evaluation ----
    test_metrics = evaluate(model, test_ids, labels, args, device)
    print(f"[test] acc={test_metrics['accuracy']:.3f}  auc={test_metrics['auc']:.3f}"
          f"  f1={test_metrics['f1']:.3f}  confusion(LGG,HGG)={test_metrics['confusion']}")
    with open(os.path.join(args.output_dir, "test_metrics.json"), "w") as fh:
        json.dump(test_metrics, fh, indent=2)

    # ---- test-time XAI on N held-out volumes ----
    if args.test_xai_cases:
        xai_ids = args.test_xai_cases
    else:
        hgg = [v for v in test_ids if labels[v] == 1]
        lgg = [v for v in test_ids if labels[v] == 0]
        xai_ids = (hgg[:max(1, args.num_test_xai - 1)] + lgg[:1])[:args.num_test_xai]
    print(f"[xai] test XAI volumes: {xai_ids}")

    test_dir = os.path.join(args.output_dir, "test_xai")
    os.makedirs(test_dir, exist_ok=True)
    model.eval()
    base.set_checkpointing(model, False)
    test_grounding = {}
    try:
        for vid in xai_ids:
            case = load_case(args, vid)
            model.zero_grad(set_to_none=True)
            heats, target, probs, grounding = compute_xai(
                model, case, args, device, args.xai_methods)
            out_png = os.path.join(test_dir, f"vol_{vid}.png")
            save_test_xai_figure(case, heats, target, probs, out_png,
                                 args.xai_slices, args.xai_methods)
            test_grounding[vid] = {
                "pred": CLASS_NAMES[target], "true": CLASS_NAMES[case["label"]],
                "conf": float(probs[target]), "grounding": grounding,
            }
            print(f"[xai]  vol_{vid}: pred={CLASS_NAMES[target]} "
                  f"true={CLASS_NAMES[case['label']]} -> {out_png}")
            for m, g in grounding.items():
                print(f"        {m:9s} AUC={g['auc']:.3f} AUPRC={g['auprc']:.3f} "
                      f"PG={g['pointing_hit']:.0f} mass={g['mass_inside_gt']:.3f}")
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        base.set_checkpointing(model, True)

    with open(os.path.join(test_dir, "grounding.json"), "w") as fh:
        json.dump(test_grounding, fh, indent=2)
    print(f"[done] outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
