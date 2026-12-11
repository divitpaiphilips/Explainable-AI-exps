#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA Single-Method Explainability Pipeline (ATTROLL only)
- Only runs on the three specified images.
- Keeps pipeline identical to the requested setup: ATTROLL only, NO anatomical mask.
- Outputs per image to OUT_ROOT/<image_id>/ with report.txt, summary.json, and attroll/ heatmaps.
"""
import os, re, json, shutil
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # Use physical GPU 1 (appears as cuda:0)
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR = DATA_ROOT / "images"
OUT_ROOT = Path("local/CXRLLaVAtest/xainewtest/vit/attroll/singlefinding")
MODEL_ID = "ECOFRI/CXR-LLAVA-v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# Fixed: only these three samples (filename + ground-truth report summary)
SAMPLES = [
    (
        "example-case-1.jpg",
        '"Cardiac silhouette is mildly enlarged." Lungs clear, no effusion/pneumothorax/devices.'
    ),
    (
        "example-case-2.jpg",
        '"Small effusion" at right base. Lungs otherwise clear, normal heart, no devices.'
    ),
    (
        "example-case-3.jpg",
        '"Mild pulmonary edema, small residual on the left." Normal heart, no consolidation/effusion/pneumothorax/devices.'
    ),
]
XAI_METHODS = ["attroll"]

# Image tokens: ViT with 512px / 16px patch = 32x32 = 1024 patches
NUM_IMAGE_TOKENS = 1024
GRID_SIZE = 32
IMAGE_TOKEN_INDEX = -200

# ================================================================
# CheXpert 14 Labels & Variations (unchanged; used for finding extraction)
# ================================================================
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]
LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding": ["no finding", "no acute", "unremarkable",
                   "normal", "clear lungs", "no abnormality",
                   "no significant"],
    "enlarged cardiomediastinum": ["enlarged cardiomediastinum",
                                   "mediastinal widening", "widened mediastinum",
                                   "mediastinal enlargement"],
    "cardiomegaly": ["cardiomegaly", "enlarged heart",
                     "cardiac enlargement", "heart enlargement",
                     "enlarged cardiac", "heart is enlarged",
                     "heart is prominent", "heart size is prominent",
                     "prominent heart", "mildly enlarged",
                     "moderately enlarged", "severely enlarged"],
    "lung opacity": ["lung opacity", "opacity", "opacities",
                     "opacification", "airspace opacity",
                     "ground glass"],
    "lung lesion": ["lung lesion", "lesion", "nodule", "nodules",
                    "mass", "tumor"],
    "edema": ["edema", "pulmonary edema",
              "interstitial edema", "vascular congestion",
              "congestion"],
    "consolidation": ["consolidation", "consolidations",
                      "consolidative"],
    "pneumonia": ["pneumonia", "infectious", "infection",
                  "infiltrate"],
    "atelectasis": ["atelectasis", "collapse", "volume loss"],
    "pneumothorax": ["pneumothorax", "pneumothoraces"],
    "pleural effusion": ["pleural effusion", "effusion", "effusions"],
    "pleural other": ["pleural other", "pleural thickening",
                      "pleural abnormality"],
    "fracture": ["fracture", "fractures", "rib fracture",
                 "broken"],
    "support devices": ["support devices", "device", "tube",
                        "catheter", "pacemaker", "line", "picc",
                        "ett", "endotracheal", "central line",
                        "chest tube", "tracheostomy"],
}
MEDICAL_FINDINGS: List[str] = []
FINDING_TO_LABEL: Dict[str, str] = {}
for _label, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        MEDICAL_FINDINGS.append(_v)
        FINDING_TO_LABEL[_v.lower()] = _label

# ================================================================
# Findings extraction (shared)
# ================================================================
NEGATION_CUES = [
    "no ", "no evidence of", "without", "negative for", "absence of",
    "not ", "ruled out", "denies", "no acute", "no focal", "no overt",
    "clear of", "free of", "nor ", "neither", "absent",
]

def _is_negated(text: str, start: int, end: int, window: int = 60) -> bool:
    s = max(0, start - window)
    ctx = text[s:start].lower()
    for d in ['. ', '.\n', '; ']:
        i = ctx.rfind(d)
        if i >= 0:
            ctx = ctx[i + len(d):]
            break
    return any(c in ctx for c in NEGATION_CUES)

def extract_findings(text: str) -> List[Tuple[str, int, int]]:
    findings, seen = [], set()
    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for m in pat.finditer(text):
            canon = FINDING_TO_LABEL[term.lower()]
            if canon == "no finding" or _is_negated(text, m.start(), m.end()):
                continue
            if canon in seen:
                continue
            seen.add(canon)
            findings.append((canon, m.start(), m.end()))
    if not findings:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b",
                  r"\bno significant\b"]:
            nm = re.search(p, text, re.IGNORECASE)
            if nm:
                findings.append(("no finding", nm.start(), nm.end()))
                break
    findings.sort(key=lambda x: x[1])
    return findings

# ================================================================
# I/O helpers (shared)
# ================================================================
def load_image(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")

def get_image_id(p: Path) -> str:
    return p.stem

# ================================================================
# Visualisation helpers
# ================================================================
def normalize_map(x: np.ndarray) -> np.ndarray:
    """attroll-style normalisation."""
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn + 1e-6)

def save_heatmap_attroll(img: Image.Image, heatmap: np.ndarray,
                         path: Path, alpha: float = 0.5) -> None:
    heatmap = normalize_map(heatmap)
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("jet")
    color = (cmap(heatmap)[..., :3] * 255).astype(np.uint8)
    color = Image.fromarray(color).resize(img.size, resample=Image.BILINEAR)
    img_np = np.asarray(img).astype(np.float32)
    color_np = np.asarray(color).astype(np.float32)
    blended = (alpha * color_np + (1 - alpha) * img_np).clip(0, 255).astype(np.uint8)
    Image.fromarray(blended).save(path)

# ================================================================
# Tokeniser & prompt helpers (unchanged)
# ================================================================
SYSTEM_MSG = ("You are a helpful radiologist. Try to interpret chest x ray "
              "image and answer to the question that user provides.")
USER_MSG = ("<image>\nWrite a radiologic report on the given chest "
            "radiograph, including information about atelectasis, "
            "cardiomegaly, consolidation, pulmonary edema, pleural "
            "effusion, and pneumothorax.\n")
LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set loop_messages = messages[1:] %}"
    "{% set system_message = messages[0]['content'] %}"
    "{% else %}"
    "{% set loop_messages = messages %}"
    "{% set system_message = false %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
    "{% else %}"
    "{% set content = message['content'] %}"
    "{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + content.strip() + ' ' + eos_token }}"
    "{% endif %}"
    "{% endfor %}"
)

def _build_prompt(tokenizer) -> str:
    """Build the LLaMA-2 chat prompt string (user turn only, ending with [/INST])."""
    return (f"{tokenizer.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n"
            f"{USER_MSG.strip()} [/INST]")

def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX,
                           return_tensors=None):
    """Tokenise prompt with <image> token handling."""
    chunks = prompt.split("<image>")
    input_ids = []
    if chunks and chunks[0]:
        input_ids = tokenizer.encode(chunks[0])
    for chunk in chunks[1:]:
        input_ids.append(image_token_index)
        if chunk:
            input_ids.extend(tokenizer.encode(chunk, add_special_tokens=False))
    if return_tensors == "pt":
        return torch.tensor(input_ids, dtype=torch.long)
    return input_ids

# ================================================================
# METHOD : ATTROLL (Attention Rollout ONLY, NO anatomical mask)
# ================================================================
def compute_vision_attention_heatmap(model, pil_image: Image.Image,
                                     img_size: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Compute attention rollout heatmap from vision encoder.
    This shows where the vision encoder focuses, independent of text generation.
    NOTE: Anatomical mask is NOT used.
    """
    H, W = img_size
    try:
        # Preprocess image
        gray = pil_image.convert('L')
        gray = gray.resize((512, 512), Image.BILINEAR)
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        pixel_values = transform(gray).unsqueeze(0).to(model.device, dtype=model.dtype)

        vt = model.vision_tower
        attentions = []
        with torch.no_grad():
            # Patch embedding
            x = vt.conv1(pixel_values)
            grid_h, grid_w = x.shape[-2], x.shape[-1]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            # CLS token
            if hasattr(vt, 'class_embedding') and vt.class_embedding is not None:
                cls_emb = vt.class_embedding.to(x.dtype)
                if cls_emb.dim() == 1:
                    cls_emb = cls_emb.unsqueeze(0).unsqueeze(0)
                cls_tokens = cls_emb.expand(x.shape[0], -1, -1)
                x = torch.cat([cls_tokens, x], dim=1)
            # Position embedding
            if hasattr(vt, 'positional_embedding') and vt.positional_embedding is not None:
                pos_emb = vt.positional_embedding.to(x.dtype)
                if pos_emb.shape[0] >= x.shape[1]:
                    x = x + pos_emb[:x.shape[1]]
                else:
                    x = x + pos_emb
            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)
            # Through transformer blocks
            for block in vt.transformer.resblocks:
                residual = x
                x_ln = block.ln_1(x)
                attn_out, attn_weights = block.attn(
                    x_ln, x_ln, x_ln,
                    need_weights=True,
                    average_attn_weights=False
                )
                attentions.append(attn_weights)
                x = residual + attn_out
                x = x + block.mlp(block.ln_2(x))
        if not attentions:
            return None
        # Attention rollout - use last 4 layers
        use_layers = attentions[-4:] if len(attentions) >= 4 else attentions
        rollout = None
        for attn in use_layers:
            attn = attn.mean(dim=1).float()  # average heads
            eye = torch.eye(attn.size(-1), device=attn.device).unsqueeze(0)
            attn = attn + eye
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
            rollout = attn if rollout is None else rollout @ attn
        # CLS attention to patches
        num_patches = grid_h * grid_w
        if hasattr(vt, 'class_embedding') and vt.class_embedding is not None:
            cls_attn = rollout[0, 0, 1:1+num_patches]
        else:
            cls_attn = rollout[0, 0, :num_patches]
        cls_attn = cls_attn.view(grid_h, grid_w)
        heatmap = F.interpolate(
            cls_attn.unsqueeze(0).unsqueeze(0).float(),
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )
        return normalize_map(heatmap[0, 0].cpu().numpy())
    except Exception as e:
        print(f" Error in vision attention: {e}")
        import traceback
        traceback.print_exc()
        return None

# ================================================================
# Process one image (ATTROLL only)
# ================================================================
def process_image(model, pil_image: Image.Image, img_path: Path,
                  out_dir: Path, gt_report: str = "") -> int:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W_img, H_img = pil_image.size

    # 1) Generate report ---------------------------------------------------
    print(" Generating report ...")
    model.eval()
    with torch.no_grad():
        try:
            report = model.write_radiologic_report(
                image=pil_image, temperature=0.2, top_p=0.9,
            )
        except Exception as e:
            print(f" ERROR report: {e}")
            report = ""
    report = report.strip()
    if not report:
        (out_dir / "error.txt").write_text("Empty report", encoding="utf-8")
        return 0
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print(f" Report: {report[:120]}...")

    # 2) Extract findings from generated report (14 CheXpert labels) -------
    findings = extract_findings(report)
    finding_labels = [f[0] for f in findings]

    # GT comparison (uses provided summary for this image)
    gt_list = []
    if gt_report:
        gt_raw = extract_findings(gt_report)
        gt_list = [f[0] for f in gt_raw]
        if not gt_list:
            for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b"]:
                if re.search(p, gt_report, re.IGNORECASE):
                    gt_list = ["no finding"]
                    break
        print(f" GT Findings ({len(gt_list)}): {gt_list}")

    if not findings:
        finding_labels = ["no finding"]
    print(f" Model Findings ({len(finding_labels)}): {finding_labels}")

    if gt_report:
        matched = set(finding_labels) & set(gt_list)
        m_only = set(finding_labels) - set(gt_list)
        gt_only = set(gt_list) - set(finding_labels)
        print(f" Matched: {sorted(matched) if matched else '(none)'}")
        if m_only:
            print(f" Model-only: {sorted(m_only)}")
        if gt_only:
            print(f" GT-only (missed): {sorted(gt_only)}")

    if not findings:
        print(" No actionable findings -> skip heatmaps")
        _write_summary(out_dir, img_path, report, finding_labels,
                       gt_report, gt_list, 0)
        return 0

    # ==================================================================
    # Pre-compute base ATTROLL heatmap (once per image)
    # ==================================================================
    print(" [attroll] Computing vision attention rollout ...")
    base_heatmap_attroll = compute_vision_attention_heatmap(
        model, pil_image, (H_img, W_img))
    if base_heatmap_attroll is None:
        print(" [attroll] Failed, using uniform fallback")
        base_heatmap_attroll = np.ones((H_img, W_img), dtype=np.float32)

    # ==================================================================
    # Generate heatmaps: one per finding (ATTROLL only, NO anatomical mask)
    # ==================================================================
    count = 0
    for fi, (label, _, _) in enumerate(findings, start=1):
        safe = label.lower().replace(" ", "_").replace("/", "_")[:25]
        print(f" {fi}. {label}")
        # Exact 5xai.py order, minus the anatomical mask
        finding_heatmap = base_heatmap_attroll
        finding_heatmap = normalize_map(finding_heatmap)  # <-- added to mirror 5xai.py step
        out_path = out_dir / f"finding_{fi:02d}_{safe}.png"
        save_heatmap_attroll(pil_image, finding_heatmap, out_path)
        count += 1
        print(f" -> saved attroll")

    # Clean up
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _write_summary(out_dir, img_path, report, finding_labels,
                   gt_report, gt_list, count)
    return count

def _write_summary(out_dir, img_path, report, finding_labels,
                   gt_report, gt_list, count):
    m_set, gt_set = set(finding_labels), set(gt_list)
    summary = {
        "image": img_path.name,
        "report": report,
        "findings": finding_labels,
        "gt_report": gt_report or None,
        "gt_findings": gt_list or None,
        "matched": sorted(m_set & gt_set) if gt_report else None,
        "model_only": sorted(m_set - gt_set) if gt_report else None,
        "gt_only": sorted(gt_set - m_set) if gt_report else None,
        "xai_methods": XAI_METHODS,
        "num_heatmaps": count,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

# ================================================================
# main
# ================================================================
def main():
    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    print(f"Loading CXR-LLaVA: {MODEL_ID}")
    print(f"Device : {DEVICE}")
    print(f"Output : {OUT_ROOT}")
    print(f"Methods: {XAI_METHODS}")
    print()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Patch: newer transformers expects `all_tied_weights_keys` on models.
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig_get_total = _mu.get_total_byte_count
        def _patched_get_total(model, device_map, hf_quantizer):
            if not hasattr(model, 'all_tied_weights_keys'):
                model.all_tied_weights_keys = {}
            return _orig_get_total(model, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched_get_total

    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"": 0} if DEVICE.type == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()

    # Force eager attention on inner LLaMA to avoid SDPA fallback warnings
    if hasattr(model, "llama") and hasattr(model.llama, "config"):
        model.llama.config._attn_implementation = "eager"

    # Set chat template so write_radiologic_report works
    if not getattr(model.tokenizer, 'chat_template', None):
        model.tokenizer.chat_template = (
            "{% if messages[0]['role'] == 'system' %}"
            "{% set loop_messages = messages[1:] %}"
            "{% set system_message = messages[0]['content'] %}"
            "{% else %}"
            "{% set loop_messages = messages %}"
            "{% set system_message = false %}"
            "{% endif %}"
            "{% for message in loop_messages %}"
            "{% if loop.index0 == 0 and system_message != false %}"
            "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
            "{% else %}"
            "{% set content = message['content'] %}"
            "{% endif %}"
            "{% if message['role'] == 'user' %}"
            "{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
            "{% elif message['role'] == 'assistant' %}"
            "{{ ' ' + content.strip() + ' ' + eos_token }}"
            "{% endif %}"
            "{% endfor %}"
        )
        print("Set LLaMA-2 chat template on tokenizer")

    print("Model loaded\n")

    total = 0
    for idx, (img_name, gt_report) in enumerate(SAMPLES, start=1):
        img_path = (IMG_DIR / img_name).resolve()
        if not img_path.exists():
            print(f"[{idx}] SKIP (missing): {img_path}")
            continue
        pil = load_image(img_path)
        sid = get_image_id(img_path)
        sample_dir = OUT_ROOT / sid

        print(f"[{idx}] {img_path.name} -> {sample_dir}")
        n = process_image(model, pil, img_path, sample_dir,
                          gt_report=gt_report)
        total += n
        print(f" -> {n} heatmaps\n")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done -- {total} heatmaps in {OUT_ROOT}")

if __name__ == "__main__":
    main()