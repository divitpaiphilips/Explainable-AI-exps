"""
3D Medical Image Explainability with MedGemma (Approach A: Multi-Slice Prompt)

Loads a 3D volume (NIfTI), selects key slices, feeds them as multiple images
into MedGemma in a single prompt, and generates one unified radiology report.
Then runs 2D GradCAM on each slice and stacks into a pseudo-3D saliency volume.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Volume loading
# ---------------------------------------------------------------------------

def load_volume(path: str) -> np.ndarray:
    """Load a 3D volume from NIfTI (.nii/.nii.gz) or .npy file.

    Returns:
        np.ndarray of shape (H, W, D) with values in [0, 1].
    """
    path = Path(path)
    if path.suffix == ".npy":
        vol = np.load(str(path))
    elif path.suffix in (".nii", ".gz"):
        import nibabel as nib
        vol = nib.load(str(path)).get_fdata()
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")

    # Squeeze channel dim if present (e.g. 1×H×W×D)
    if vol.ndim == 4 and vol.shape[0] == 1:
        vol = vol[0]
    if vol.ndim == 4 and vol.shape[-1] == 1:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")

    # Min-max normalize to [0, 1]
    vmin, vmax = vol.min(), vol.max()
    if vmax - vmin > 0:
        vol = (vol - vmin) / (vmax - vmin)
    else:
        vol = np.zeros_like(vol)

    return vol.astype(np.float32)


def select_slices(vol: np.ndarray, num_slices: int = 20, axis: int = 2) -> list[int]:
    """Select informative slices by content (non-zero voxel ratio).

    Args:
        vol: 3D array (H, W, D).
        num_slices: max number of slices to return.
        axis: slicing axis (0=sagittal, 1=coronal, 2=axial).

    Returns:
        Sorted list of slice indices.
    """
    depth = vol.shape[axis]
    # Score each slice by fraction of non-background voxels
    scores = []
    for i in range(depth):
        slc = np.take(vol, i, axis=axis)
        score = np.mean(slc > 0.05)  # threshold to ignore near-zero background
        scores.append((i, score))

    # Filter out near-empty slices
    threshold = 0.1
    candidates = [(i, s) for i, s in scores if s > threshold]
    if len(candidates) == 0:
        # Fallback: uniform sampling
        indices = np.linspace(0, depth - 1, num_slices, dtype=int).tolist()
        return sorted(set(indices))

    # Pick top-k by content, or uniformly subsample if too many
    if len(candidates) <= num_slices:
        return sorted([i for i, _ in candidates])

    # Uniform subsample from candidates to maintain spatial coverage
    candidate_indices = [i for i, _ in candidates]
    step = len(candidate_indices) / num_slices
    selected = [candidate_indices[int(j * step)] for j in range(num_slices)]
    return sorted(set(selected))


def slice_to_pil(vol: np.ndarray, idx: int, axis: int = 2) -> Image.Image:
    """Extract a 2D slice from a 3D volume and convert to PIL RGB Image."""
    slc = np.take(vol, idx, axis=axis)
    # Convert to uint8
    slc_uint8 = (np.clip(slc, 0, 1) * 255).astype(np.uint8)
    # Grayscale to RGB (MedGemma expects RGB)
    img = Image.fromarray(slc_uint8, mode="L").convert("RGB")
    return img


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_medgemma(model_id: str = "google/medgemma-4b-it", device: str = "cuda"):
    """Load MedGemma model and processor."""
    from transformers import AutoProcessor, AutoModelForImageTextToText

    torch_device = torch.device(device)
    dtype = torch.bfloat16 if torch_device.type == "cuda" else torch.float32

    logger.info(f"Loading MedGemma: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device,
        local_files_only=True,
        attn_implementation="eager",
    )
    model.eval()
    logger.info("Model loaded.")
    return model, processor, torch_device, dtype


# ---------------------------------------------------------------------------
# Report generation (Approach A: all slices in one prompt)
# ---------------------------------------------------------------------------

def generate_report(
    model,
    processor,
    slice_images: list[Image.Image],
    slice_indices: list[int],
    device: torch.device,
    dtype: torch.dtype,
    modality: str = "CT",
    body_part: str = "chest",
    max_new_tokens: int = 512,
    temperature: float = 0.2,
) -> str:
    """Feed multiple slices as a multi-image prompt, generate one report.

    Args:
        slice_images: List of PIL images (selected slices).
        slice_indices: Corresponding slice index numbers.
        modality: Imaging modality (CT, MRI).
        body_part: Anatomical region (chest, brain).
    """
    # Build content list: images interleaved with position context
    content = []
    for img, idx in zip(slice_images, slice_indices):
        content.append({"type": "image", "image": img})

    # Text prompt after all images
    slice_range = f"slices {slice_indices[0]} to {slice_indices[-1]}"
    prompt = (
        f"You are an expert radiologist. The above are {len(slice_images)} sequential "
        f"axial slices from a single {body_part} {modality} scan ({slice_range}, "
        f"ordered inferior to superior). These slices are from ONE patient and "
        f"represent ONE volume.\n\n"
        f"Analyze all slices together as a single study. Generate a structured "
        f"radiology report with the following sections:\n"
        f"1. TECHNIQUE: Briefly state the modality and orientation.\n"
        f"2. FINDINGS: Describe all abnormalities and normal structures observed "
        f"across the slices. Reference approximate slice positions when relevant.\n"
        f"3. IMPRESSION: Summarize the key findings and differential diagnoses.\n\n"
        f"Use standard radiology language. Be specific about locations, sizes, "
        f"and characteristics of any lesions."
    )
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device, dtype=dtype)

    input_len = inputs["input_ids"].shape[-1]
    logger.info(f"Input tokens: {input_len} ({len(slice_images)} images)")

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
        )

    report = processor.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()
    return report


# ---------------------------------------------------------------------------
# 2D GradCAM per slice → pseudo-3D saliency volume
# ---------------------------------------------------------------------------

def compute_gradcam_slice(
    model,
    processor,
    pil_image: Image.Image,
    prompt: str,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    """Compute a simple gradient-based saliency map for one slice.

    Uses input gradient magnitude as a lightweight alternative to full GradCAM
    (which requires hooking into specific layers that vary by model version).

    Returns:
        2D numpy array (H, W) normalized to [0, 1].
    """
    content = [
        {"type": "image", "image": pil_image},
        {"type": "text", "text": prompt},
    ]
    messages = [{"role": "user", "content": content}]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device, dtype=dtype)

    # Enable gradients on pixel values
    pixel_key = "pixel_values"
    if pixel_key not in inputs:
        logger.warning("No pixel_values in inputs; skipping saliency for this slice.")
        return np.zeros((pil_image.size[1], pil_image.size[0]), dtype=np.float32)

    pixel_values = inputs[pixel_key].detach().clone().requires_grad_(True)
    inputs[pixel_key] = pixel_values

    outputs = model(**inputs, return_dict=True)
    # Sum logits of the first generated position as the scalar target
    logits = outputs.logits[:, -1, :]  # last position
    target = logits.max(dim=-1).values.sum()
    target.backward()

    grad = pixel_values.grad  # (B, C, H, W)
    if grad is None:
        return np.zeros((pil_image.size[1], pil_image.size[0]), dtype=np.float32)

    # Aggregate: mean absolute gradient across channels
    saliency = grad.abs().mean(dim=1).squeeze(0).cpu().float().numpy()  # (H, W)

    # Normalize to [0, 1]
    smin, smax = saliency.min(), saliency.max()
    if smax - smin > 0:
        saliency = (saliency - smin) / (smax - smin)

    return saliency


def build_saliency_volume(
    model,
    processor,
    vol: np.ndarray,
    slice_indices: list[int],
    device: torch.device,
    dtype: torch.dtype,
    axis: int = 2,
) -> np.ndarray:
    """Compute per-slice saliency and assemble into a 3D volume.

    Returns:
        3D numpy array same shape as vol, with saliency values in [0, 1].
        Non-selected slices remain zero.
    """
    saliency_vol = np.zeros_like(vol, dtype=np.float32)
    prompt = "Describe the key findings in this medical image."

    for i, idx in enumerate(slice_indices):
        logger.info(f"  Saliency slice {i + 1}/{len(slice_indices)} (idx={idx})")
        pil_img = slice_to_pil(vol, idx, axis=axis)
        saliency_2d = compute_gradcam_slice(model, processor, pil_img, prompt, device, dtype)

        # Resize saliency to match slice spatial dims if needed
        slice_shape = np.take(vol, idx, axis=axis).shape
        if saliency_2d.shape != slice_shape:
            from PIL import Image as PILImage
            sal_img = PILImage.fromarray((saliency_2d * 255).astype(np.uint8))
            sal_img = sal_img.resize((slice_shape[1], slice_shape[0]), PILImage.BILINEAR)
            saliency_2d = np.array(sal_img).astype(np.float32) / 255.0

        # Place into volume
        if axis == 2:
            saliency_vol[:, :, idx] = saliency_2d
        elif axis == 1:
            saliency_vol[:, idx, :] = saliency_2d
        else:
            saliency_vol[idx, :, :] = saliency_2d

    return saliency_vol


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_saliency_overlay(
    vol: np.ndarray,
    saliency_vol: np.ndarray,
    slice_indices: list[int],
    output_dir: str,
    axis: int = 2,
    alpha: float = 0.4,
):
    """Save overlay images of saliency on top of the original slices."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for idx in slice_indices:
        slc = np.take(vol, idx, axis=axis)
        sal = np.take(saliency_vol, idx, axis=axis)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(slc, cmap="gray")
        axes[0].set_title(f"Slice {idx}")
        axes[0].axis("off")

        axes[1].imshow(sal, cmap="jet")
        axes[1].set_title("Saliency")
        axes[1].axis("off")

        axes[2].imshow(slc, cmap="gray")
        axes[2].imshow(sal, cmap="jet", alpha=alpha)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(out / f"slice_{idx:04d}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"Saved {len(slice_indices)} overlay images to {out}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    volume_path: str,
    output_dir: str = "./output",
    model_id: str = "google/medgemma-4b-it",
    device: str = "cuda",
    num_slices: int = 20,
    axis: int = 2,
    modality: str = "CT",
    body_part: str = "chest",
    skip_saliency: bool = False,
):
    """End-to-end pipeline: load volume → generate report → compute saliency."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load volume
    logger.info(f"Loading volume: {volume_path}")
    vol = load_volume(volume_path)
    logger.info(f"Volume shape: {vol.shape}")

    # 2. Select slices
    slice_indices = select_slices(vol, num_slices=num_slices, axis=axis)
    logger.info(f"Selected {len(slice_indices)} slices: {slice_indices}")

    # 3. Convert to PIL images
    slice_images = [slice_to_pil(vol, idx, axis=axis) for idx in slice_indices]

    # 4. Load model
    model, processor, torch_device, dtype = load_medgemma(model_id, device)

    # 5. Generate report
    logger.info("Generating report...")
    report = generate_report(
        model, processor, slice_images, slice_indices,
        torch_device, dtype, modality=modality, body_part=body_part,
    )
    report_path = out / "report.txt"
    report_path.write_text(report)
    logger.info(f"Report saved to {report_path}")
    print("\n" + "=" * 60)
    print("GENERATED REPORT")
    print("=" * 60)
    print(report)
    print("=" * 60 + "\n")

    # 6. Saliency
    if not skip_saliency:
        logger.info("Computing per-slice saliency...")
        saliency_vol = build_saliency_volume(
            model, processor, vol, slice_indices, torch_device, dtype, axis=axis,
        )
        # Save raw saliency volume
        np.save(str(out / "saliency_volume.npy"), saliency_vol)
        logger.info(f"Saliency volume saved: {out / 'saliency_volume.npy'}")

        # Save overlays
        save_saliency_overlay(vol, saliency_vol, slice_indices, str(out / "overlays"), axis=axis)

    logger.info("Pipeline complete.")
    return report, slice_indices


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D XAI with MedGemma (multi-slice)")
    parser.add_argument("volume", help="Path to 3D volume (.nii, .nii.gz, or .npy)")
    parser.add_argument("-o", "--output", default="./output", help="Output directory")
    parser.add_argument("-m", "--model", default="google/medgemma-4b-it", help="MedGemma model ID")
    parser.add_argument("-d", "--device", default="cuda", help="Device (cuda / cpu)")
    parser.add_argument("-n", "--num-slices", type=int, default=20, help="Number of slices to select")
    parser.add_argument("--axis", type=int, default=2, choices=[0, 1, 2],
                        help="Slicing axis: 0=sagittal, 1=coronal, 2=axial")
    parser.add_argument("--modality", default="CT", help="Imaging modality (CT, MRI)")
    parser.add_argument("--body-part", default="chest", help="Body part (chest, brain, abdomen)")
    parser.add_argument("--skip-saliency", action="store_true", help="Skip saliency computation")
    args = parser.parse_args()

    run_pipeline(
        volume_path=args.volume,
        output_dir=args.output,
        model_id=args.model,
        device=args.device,
        num_slices=args.num_slices,
        axis=args.axis,
        modality=args.modality,
        body_part=args.body_part,
        skip_saliency=args.skip_saliency,
    )
