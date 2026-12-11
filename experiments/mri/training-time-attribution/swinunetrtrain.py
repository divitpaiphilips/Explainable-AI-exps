"""
Train Swin UNETR on BraTS 2021 from scratch and record an XAI *time-lapse*:
how the model's attention/saliency drifts onto the tumor as training proceeds.

Idea
----
A pretrained model already "looks" in the right place, so you can't see learning
happen. Here we (optionally) start from RANDOM weights and actually train:

    predict mask  ->  Dice loss vs ground truth  ->  backprop  ->  update weights

repeated over epochs. Every `--xai_every` epochs we freeze a fixed *probe* case
and run all four XAI methods (Grad-CAM, Integrated Gradients, Occlusion,
Attention) on it, storing the heatmap on one fixed slice. Stacking those
snapshots side-by-side gives, per finding (TC/WT/ET), a single figure:

    rows  = [Ground truth, Grad-CAM, Integrated Grad., Occlusion, Attention]
    cols  = epochs (0, k, 2k, ...)

so you read each method's row left->right and literally watch the activation
drift onto the true tumor region.

All the XAI primitives are imported from the inference script (seg/swinunetr.py)
so behaviour is identical to the previous run; this file only adds the training
loop and the per-epoch time-lapse rendering.

Example
-------
    conda activate 3dxai
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python swinunetrtrain.py --epochs 50 --xai_every 5 --num_train_cases 40
"""

import argparse
import importlib.util
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nibabel as nib
from monai import transforms
from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.networks.nets import SwinUNETR

# Compatibility shim: MONAI 1.3 sets MAX_SEED = 2**32, but NumPy 2.x rejects that
# as an out-of-bounds uint32 high value when propagating random state to random
# transforms. Cap it to the largest valid uint32 so RandFlipd/RandScaleIntensityd
# etc. can be composed.
import monai.transforms.transform as _mt
import monai.transforms.compose as _mc
_SAFE_MAX_SEED = np.iinfo(np.uint32).max  # 2**32 - 1
_mt.MAX_SEED = _SAFE_MAX_SEED
_mc.MAX_SEED = _SAFE_MAX_SEED


# ---------------------------------------------------------------------------
# Import the validated XAI primitives from the inference script (seg/swinunetr.py)
# so the heatmaps are computed exactly the same way as the previous run.
# ---------------------------------------------------------------------------
_BASE_PATH = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "seg", "swinunetr.py")
)
_spec = importlib.util.spec_from_file_location("swinunetr_base", _BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

MODALITIES = base.MODALITIES
CLASS_NAMES = base.CLASS_NAMES
CHANNEL_OF = base.CHANNEL_OF
METHOD_CMAP = base.METHOD_CMAP
METHOD_LABEL = base.METHOD_LABEL


def parse_args():
    p = argparse.ArgumentParser(description="Train Swin UNETR + XAI time-lapse on BraTS21")
    p.add_argument("--data_dir", default="local/brainmridataset/brats2021",
                   help="Folder containing BraTS2021_XXXXX/ case subfolders.")
    p.add_argument("--output_dir",
                   default="local/3dxai-mr/seg-train/outputs",
                   help="Root output dir (per-probe-case subfolders, like before).")
    p.add_argument("--ckpt_dir",
                   default="local/3dxai-mr/seg-train/checkpoints",
                   help="Where to save training checkpoints.")
    # ---- training ----
    p.add_argument("--init", choices=["scratch", "pretrained"], default="scratch",
                   help="scratch = random weights (drift is visible); pretrained "
                        "= start from fold weights (little drift, fine-tuning).")
    p.add_argument("--fold", type=int, default=1, choices=[0, 1, 2, 3, 4],
                   help="Pretrained fold to start from when --init pretrained.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--num_train_cases", type=int, default=40,
                   help="How many cases to train on (subset for a feasible demo).")
    p.add_argument("--probe_cases", nargs="*", default=None,
                   help="Explicit probe case ids for the time-lapse. Default: pick "
                        "1 case held out from training.")
    p.add_argument("--num_probes", type=int, default=1,
                   help="How many probe cases if --probe_cases not given.")
    p.add_argument("--roi", type=int, nargs=3, default=[96, 96, 96],
                   help="Train random-crop / sliding-window ROI (must be /32).")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--feature_size", type=int, default=48)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--sw_batch_size", type=int, default=1)
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    # ---- XAI time-lapse ----
    p.add_argument("--xai_every", type=int, default=5,
                   help="Run the XAI probe every this many epochs (e.g. 2 or 5).")
    p.add_argument("--xai_methods", nargs="*",
                   default=["gradcam", "ig", "occlusion", "attention"],
                   choices=["gradcam", "ig", "occlusion", "attention"])
    p.add_argument("--xai_findings", nargs="*", default=["TC", "WT", "ET"],
                   choices=["TC", "WT", "ET"])
    p.add_argument("--xai_modality", default="t1ce",
                   choices=["flair", "t1ce", "t1", "t2"],
                   help="Background MRI for the heatmap overlays.")
    p.add_argument("--xai_crop", type=int, default=96,
                   help="Cubic ROI (/32) cropped around the tumor for XAI.")
    p.add_argument("--ig_steps", type=int, default=16,
                   help="Integrated-gradients steps (lower = faster per epoch).")
    p.add_argument("--cam_layer", default="decoder2",
                   help="Decoder block to hook for Seg-Grad-CAM.")
    p.add_argument("--occ_size", type=int, default=16)
    p.add_argument("--occ_stride", type=int, default=12)
    return p.parse_args()


# ===========================================================================
# Data
# ===========================================================================
def list_cases(data_dir):
    from glob import glob
    return sorted(
        os.path.basename(d) for d in glob(os.path.join(data_dir, "BraTS2021_*"))
        if os.path.isdir(d)
    )


def build_datalist(case_ids, data_dir):
    datalist = []
    for cid in case_ids:
        case_dir = os.path.join(data_dir, cid)
        images = [os.path.join(case_dir, f"{cid}_{m}.nii.gz") for m in MODALITIES]
        label = os.path.join(case_dir, f"{cid}_seg.nii.gz")
        if os.path.isfile(label):
            datalist.append({"image": images, "label": label, "id": cid})
    return datalist


def train_transform(roi):
    """Standard BraTS Swin UNETR training augmentation -> random ROI crop."""
    return transforms.Compose([
        transforms.LoadImaged(keys=["image", "label"]),
        transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
        transforms.CropForegroundd(keys=["image", "label"], source_key="image",
                                   k_divisible=roi, allow_smaller=True),
        transforms.RandSpatialCropd(keys=["image", "label"], roi_size=roi,
                                    random_size=False),
        transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
    ])


def probe_transform():
    """Whole-volume load + normalize for the fixed probe case (no cropping)."""
    return transforms.Compose([
        transforms.LoadImaged(keys=["image", "label"]),
        transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
        transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])


# ===========================================================================
# Model
# ===========================================================================
def build_model(args, device):
    model = SwinUNETR(
        img_size=tuple(args.roi),
        in_channels=4,
        out_channels=3,
        feature_size=args.feature_size,
        use_checkpoint=True,
    ).to(device)

    if args.init == "pretrained":
        class _A:  # tiny shim so we can reuse base.ensure_checkpoint
            checkpoint = None
            fold = args.fold
        ckpt_path = base.ensure_checkpoint(_A)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        print(f"[model] initialised from pretrained fold{args.fold}")
    else:
        print("[model] initialised from SCRATCH (random weights)")
    return model


# ===========================================================================
# Probe / XAI time-lapse
# ===========================================================================
class ProbeState:
    """Everything needed to run the XAI probe at every checkpoint epoch."""
    def __init__(self, cid, full_image, seg_full, anat, args, device):
        self.cid = cid
        self.full_image = full_image            # (1, 4, H, W, D) normalized, on CPU
        self.anat = anat                        # (H, W, D) display background
        self.vol_shape = tuple(full_image.shape[2:])
        self.gt_regions_full = base.gt_region_masks(seg_full)   # finding -> bool vol
        # One FIXED axial slice per finding = its most-tumor slice (constant across
        # epochs so the columns are directly comparable).
        self.fixed_z = {}
        for f in args.xai_findings:
            reg = self.gt_regions_full[f]
            self.fixed_z[f] = (base._best_slices(reg, 1)[0] if reg.any()
                               else self.vol_shape[2] // 2)
        # timelapse[finding][method] = {epoch: 2D heat slice}; GT slice is static.
        self.timelapse = {f: {m: {} for m in args.xai_methods}
                          for f in args.xai_findings}
        self.metrics = {}                       # epoch -> finding -> method -> dict


def prepare_probe(cid, args, device):
    dl = build_datalist([cid], args.data_dir)
    ds = Dataset(data=dl, transform=probe_transform())
    sample = ds[0]
    image = sample["image"].unsqueeze(0).float()            # (1,4,H,W,D) CPU
    seg_full = np.asanyarray(
        nib.load(os.path.join(args.data_dir, cid, f"{cid}_seg.nii.gz")).dataobj
    ).astype(np.int16)
    anat = np.asanyarray(
        nib.load(os.path.join(args.data_dir, cid, f"{cid}_{args.xai_modality}.nii.gz")).dataobj
    ).astype(np.float32)
    return ProbeState(cid, image, seg_full, anat, args, device)


def run_probe_xai(model, probe, epoch, args, device):
    """Compute all requested XAI heatmaps for the probe at this epoch; store the
    fixed-slice 2D maps for the time-lapse and the localization metrics.

    Memory contract: gradient checkpointing is disabled here (XAI needs a clean
    autograd graph) which raises peak VRAM, so we (a) free any leftover parameter
    gradients first, (b) run every method on a small tumor crop, deleting each
    intermediate and emptying the cache between methods, and (c) restore
    checkpointing + train mode in a `finally` so a failure can never leak the
    high-memory state into the next training epoch.
    """
    def free():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    model.eval()
    base.set_checkpointing(model, False)
    # Free any parameter .grad left over from the last optimizer step so it does
    # not sit on the GPU during the (checkpointing-off) XAI activation peak.
    model.zero_grad(set_to_none=True)
    free()

    image = None
    x = None
    try:
        image = probe.full_image.to(device)
        with torch.no_grad():
            full_logits = sliding_window_inference(
                inputs=image, roi_size=args.roi, sw_batch_size=args.sw_batch_size,
                predictor=model, overlap=args.overlap,
            )
        full_seg = (torch.sigmoid(full_logits) > 0.5)[0].cpu().numpy()   # (3,H,W,D)
        union = full_seg.any(0)
        # If the (early) model predicts nothing, centre the crop on the GT tumor
        # so the probe still produces a meaningful heatmap.
        if not union.any():
            union = probe.gt_regions_full["WT"]
        del full_logits, full_seg
        free()

        vol_shape = probe.vol_shape
        size = args.xai_crop
        if any(vol_shape[i] < size for i in range(3)):
            size = min(vol_shape) - (min(vol_shape) % 32)
        sz, sy, sx = base.tumor_crop_bounds(union, size, vol_shape)
        crop = (slice(sz, sz + size), slice(sy, sy + size), slice(sx, sx + size))
        x = image[:, :, crop[0], crop[1], crop[2]].contiguous().to(device)

        brain_crop = probe.anat[crop[0], crop[1], crop[2]] > 0
        gt_regions_crop = {k: v[crop[0], crop[1], crop[2]]
                           for k, v in probe.gt_regions_full.items()}

        def embed_slice(crop_heat, z):
            """Crop heat -> full-volume slice z (2D)."""
            full = np.zeros(vol_shape, dtype=np.float32)
            full[crop[0], crop[1], crop[2]] = crop_heat
            return full[:, :, z]

        # Predicted masks on the crop drive the XAI target scalar.
        _, crop_masks = base.predict_crop(model, x)

        cam_module = dict(model.named_modules())[args.cam_layer]
        ep_metrics = {}

        for finding in args.xai_findings:
            c = CHANNEL_OF[finding]
            z = probe.fixed_z[finding]
            mask_np = crop_masks[c]
            if mask_np.sum() == 0:
                # Nothing predicted for this finding yet (early training). Record
                # a blank map so the column still appears in the time-lapse.
                for meth in args.xai_methods:
                    probe.timelapse[finding][meth][epoch] = np.zeros(
                        probe.anat[:, :, z].shape, dtype=np.float32)
                continue
            mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(device)

            def record(meth, crop_heat):
                probe.timelapse[finding][meth][epoch] = embed_slice(crop_heat, z)
                m = base.xai_localization_metrics(
                    crop_heat, gt_regions_crop[finding], brain_crop)
                ep_metrics.setdefault(finding, {})[meth] = m

            if "gradcam" in args.xai_methods:
                ch = base.seg_grad_cam(model, x, c, mask_t, cam_module)
                record("gradcam", ch); del ch
                model.zero_grad(set_to_none=True); free()
            if "ig" in args.xai_methods:
                spatial, per_mod = base.integrated_gradients(
                    model, x, c, mask_t, args.ig_steps)
                record("ig", spatial); del spatial, per_mod; free()
            if "occlusion" in args.xai_methods:
                ch = base.occlusion_sensitivity(
                    model, x, c, mask_np, args.occ_size, args.occ_stride)
                record("occlusion", ch); del ch; free()
            if "attention" in args.xai_methods:
                ch = base.attention_relevance(model, x, c, mask_t)
                record("attention", ch); del ch
                model.zero_grad(set_to_none=True); free()
            del mask_t; free()

        probe.metrics[epoch] = ep_metrics

        # Re-render the (growing) time-lapse figures and dump metrics.
        case_dir = os.path.join(args.output_dir, probe.cid)
        os.makedirs(case_dir, exist_ok=True)
        for finding in args.xai_findings:
            save_timelapse_figure(probe, finding, args,
                                  os.path.join(case_dir, f"{finding}.png"))
        with open(os.path.join(case_dir, "xai_metrics_by_epoch.json"), "w") as fh:
            json.dump(probe.metrics, fh, indent=2)
        print(f"[xai]  epoch {epoch}: probe {probe.cid} time-lapse updated "
              f"-> {case_dir}")
    finally:
        # Always restore the low-memory training state, even on error.
        del image, x
        model.zero_grad(set_to_none=True)
        base.set_checkpointing(model, True)
        model.train()
        free()


def save_timelapse_figure(probe, finding, args, out_path):
    """Per-finding drift grid: rows = GT + methods, cols = epochs."""
    methods = args.xai_methods
    z = probe.fixed_z[finding]
    # Epochs for which we have data (any method).
    epochs = sorted({e for m in methods for e in probe.timelapse[finding][m]})
    if not epochs:
        return
    n_rows = 1 + len(methods)
    n_cols = len(epochs)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False)

    bg = np.rot90(base._window(probe.anat[:, :, z]))
    gt2d = probe.gt_regions_full[finding][:, :, z]
    gt_rot = np.rot90(gt2d.astype(float))
    gt_ov = np.zeros((*gt2d.shape, 4), dtype=np.float32)
    gt_ov[gt2d] = [0.9, 0.1, 0.1, 0.45]
    gt_ov_rot = np.rot90(gt_ov)

    for j, ep in enumerate(epochs):
        # Row 0: ground truth (static; serves as the anchor under each epoch).
        axes[0][j].imshow(bg, cmap="gray")
        axes[0][j].imshow(gt_ov_rot)
        axes[0][j].set_title(f"epoch {ep}", fontsize=12)
        # XAI rows.
        for r, meth in enumerate(methods, start=1):
            axes[r][j].imshow(bg, cmap="gray")
            heat = probe.timelapse[finding][meth].get(ep)
            if heat is not None:
                axes[r][j].imshow(np.rot90(heat),
                                  cmap=METHOD_CMAP.get(meth, "jet"),
                                  alpha=0.5, vmin=0, vmax=1)
            if gt2d.any():
                axes[r][j].contour(gt_rot, levels=[0.5], colors="w", linewidths=0.7)

    row_titles = ["Ground truth"] + [METHOD_LABEL.get(m, m) for m in methods]
    for r in range(n_rows):
        axes[r][0].set_ylabel(row_titles[r], fontsize=12, rotation=90, labelpad=12)
        for c in range(n_cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])

    fig.suptitle(f"{probe.cid}   {finding}   XAI drift over training "
                 f"(slice z={z})", fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Training
# ===========================================================================
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- split cases: probe(s) held out from training ----
    all_cases = list_cases(args.data_dir)
    if not all_cases:
        raise FileNotFoundError(f"No BraTS2021_* folders in {args.data_dir}")
    if args.probe_cases:
        probe_ids = [c for c in args.probe_cases if c in set(all_cases)]
    else:
        probe_ids = all_cases[:args.num_probes]
    train_pool = [c for c in all_cases if c not in set(probe_ids)]
    train_ids = train_pool[:args.num_train_cases]
    print(f"[data] train on {len(train_ids)} cases; probe(s): {probe_ids}")

    train_ds = Dataset(data=build_datalist(train_ids, args.data_dir),
                       transform=train_transform(args.roi))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True)

    model = build_model(args, device)
    loss_fn = DiceLoss(sigmoid=True, smooth_nr=0.0, smooth_dr=1e-5,
                       squared_pred=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # ---- prepare probe(s) and capture the epoch-0 (untrained) snapshot ----
    probes = [prepare_probe(cid, args, device) for cid in probe_ids]
    for pr in probes:
        run_probe_xai(model, pr, 0, args, device)

    loss_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            image = batch["image"].to(device)
            label = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(image)
                loss = loss_fn(logits, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            del image, label, logits, loss
        scheduler.step()
        avg = running / max(len(train_loader), 1)
        loss_history.append(avg)
        print(f"[train] epoch {epoch}/{args.epochs}  dice_loss={avg:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        # XAI probe snapshot. Free training grads first so they don't occupy the
        # GPU during the (checkpointing-off) XAI activation peak.
        if epoch % args.xai_every == 0 or epoch == args.epochs:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for pr in probes:
                run_probe_xai(model, pr, epoch, args, device)
            torch.save({"epoch": epoch, "state_dict": model.state_dict()},
                       os.path.join(args.ckpt_dir, "last.pt"))

    # Final loss curve next to the time-lapse (non-image JSON too).
    with open(os.path.join(args.output_dir, "loss_history.json"), "w") as fh:
        json.dump({"dice_loss": loss_history}, fh, indent=2)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, marker="o", ms=3)
    ax.set_xlabel("epoch"); ax.set_ylabel("train Dice loss")
    ax.set_title("Training loss"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "loss_curve.png"), dpi=130)
    plt.close(fig)
    print(f"[done] outputs -> {args.output_dir}")


if __name__ == "__main__":
    main()
