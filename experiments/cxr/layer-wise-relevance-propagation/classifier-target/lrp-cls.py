#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR‑LLaVA ViT + Transformer‑LRP (Chefer et al. 2021) Pipeline

What this script does (high level)
---------------------------------
1) Uses CXR‑LLaVA‑v2 to generate the report and extract textual findings.
2) Extracts the CLIP‑ViT vision tower from CXR‑LLaVA, freezes it, and
   attaches a linear classifier head (14-class CheXpert).
3) Trains the classifier head on CLS‑token features extracted from the ViT
   (using GT reports from the dataset as supervision). Checkpoint is saved
   and reused on subsequent runs.
4) For every finding mentioned in the generated report, computes a
   class‑specific heatmap using Transformer‑LRP (Chefer et al. CVPR 2021):
     - Forward through ViT collecting attention maps with gradient tracking
     - Backward from the target class logit
     - Per-layer: (Attention ⊙ ∂y/∂Attention)⁺, head-averaged
     - Skip connections handled via + Identity
     - Row-normalised, accumulated across all layers
     - CLS→patch relevance reshaped to spatial map
5) Saves per‑finding heatmaps (only for GT-matched findings) to:
      <OUT_ROOT>/new/<image_id>/
         ├── report.txt
         ├── summary.json
         └── fXX_<label>_lrp.png

Paths
-----
- DATA_ROOT (images + test.jsonl):  local/MIMICtest
- OUTPUT dir:                       local/CXRLLaVAtest/xainewtest/vit/lrp
- Classifier checkpoint:            <OUT_ROOT>/new/vit_classifier.pt

Dependencies (install once if missing)
--------------------------------------
pip install torch torchvision transformers pillow matplotlib
"""

import os, re, json, shutil, gc
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ------------- External libs -------------
try:
    # LLaVA (loaded via AutoModel trust_remote_code=True)
    from transformers import AutoModel
except Exception as e:
    raise RuntimeError(
        "Please `pip install transformers` (>=4.33) to load CXR-LLaVA."
    ) from e

from torchvision import transforms


# ================================================================
# Config / Paths
# ================================================================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"

OUT_ROOT  = Path("local/CXRLLaVAtest/xainewtest/vit/lrp/new")

# CXR‑LLaVA
MODEL_ID    = "ECOFRI/CXR-LLAVA-v2"
DEVICE      = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# Limit number of samples (set to None to run all)
LIMIT       = 3

# Enabled explainers
XAI_METHODS = [
    "lrp",       # Transformer-LRP (Chefer et al. 2021) through CXR-LLaVA ViT
]

# Classifier checkpoint
CLASSIFIER_CKPT = OUT_ROOT / "vit_classifier.pt"
TRAIN_EPOCHS    = 100


# ================================================================
# CheXpert 14 Labels & Variations (canonical)
# ================================================================
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]
LABEL_TO_IDX = {label.lower(): i for i, label in enumerate(CHEXPERT_LABELS)}
NUM_CLASSES  = len(CHEXPERT_LABELS)

LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding":                ["no finding", "no acute", "unremarkable",
                                  "normal", "clear lungs", "no abnormality",
                                  "no significant"],
    "enlarged cardiomediastinum": ["enlarged cardiomediastinum",
                                  "mediastinal widening", "widened mediastinum",
                                  "mediastinal enlargement"],
    "cardiomegaly":              ["cardiomegaly", "enlarged heart",
                                  "cardiac enlargement", "heart enlargement",
                                  "enlarged cardiac", "heart is enlarged",
                                  "heart is prominent", "heart size is prominent",
                                  "prominent heart"],
    "lung opacity":              ["lung opacity", "opacity", "opacities",
                                  "opacification", "airspace opacity",
                                  "ground glass"],
    "lung lesion":               ["lung lesion", "lesion", "nodule", "nodules",
                                  "mass", "tumor"],
    "edema":                     ["edema", "pulmonary edema",
                                  "interstitial edema", "vascular congestion",
                                  "congestion"],
    "consolidation":             ["consolidation", "consolidations",
                                  "consolidative"],
    "pneumonia":                 ["pneumonia", "infectious", "infection",
                                  "infiltrate"],
    "atelectasis":               ["atelectasis", "collapse", "volume loss"],
    "pneumothorax":              ["pneumothorax", "pneumothoraces"],
    "pleural effusion":          ["pleural effusion", "effusion", "effusions"],
    "pleural other":             ["pleural other", "pleural thickening",
                                  "pleural abnormality"],
    "fracture":                  ["fracture", "fractures", "rib fracture",
                                  "broken"],
    "support devices":           ["support devices", "device", "tube",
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
# Findings extraction (from text)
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
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b", r"\bno significant\b"]:
            nm = re.search(p, text, re.IGNORECASE)
            if nm:
                findings.append(("no finding", nm.start(), nm.end()))
                break
    findings.sort(key=lambda x: x[1])
    return findings


# ================================================================
# I/O helpers
# ================================================================
def read_jsonl(p: Path) -> List[Dict]:
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows

def load_image(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")

def get_image_id(p: Path) -> str:
    return p.stem

def _extract_gt_report(row: Dict[str, Any]) -> str:
    conv = row.get("conversation", [])
    for turn in conv:
        if turn.get("from") == "gpt":
            return turn.get("value", "")
    return row.get("answer", row.get("report", row.get("text", "")))


# ================================================================
# Visualisation helpers (overlay)
# ================================================================
def _apply_cxr_mask(hm: np.ndarray) -> np.ndarray:
    H, W = hm.shape
    mask = np.ones((H, W), dtype=np.float32)
    pad_y = int(0.06 * H)
    pad_x = int(0.06 * W)
    mask[:pad_y, :] = 0.0
    mask[-pad_y:, :] = 0.0
    mask[:, :pad_x] = 0.0
    mask[:, -pad_x:] = 0.0
    return hm * mask

def save_heatmap(img: Image.Image, heatmap: np.ndarray, path: Path, alpha: float = 0.5) -> None:
    hm = _apply_cxr_mask(heatmap)
    lo, hi = np.percentile(hm, [60, 99.5])
    if hi <= lo: hi = lo + 1e-6
    hm = np.clip((hm - lo) / (hi - lo), 0, 1).astype(np.float32)
    try:
        import cv2
        hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=0.8, sigmaY=0.8, borderType=cv2.BORDER_REPLICATE)
    except Exception:
        pass
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("magma")
    colour = (cmap(hm)[..., :3] * 255).astype(np.uint8)
    colour = Image.fromarray(colour).resize(img.size, Image.BILINEAR)
    blend = alpha * np.asarray(colour, np.float32) + (1 - alpha) * np.asarray(img, np.float32)
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(path)


# ================================================================
# Tokeniser & prompt helpers (for CXR‑LLaVA)
# ================================================================
SYSTEM_MSG = ("You are a helpful radiologist. Try to interpret chest x ray "
              "image and answer to the question that user provides.")
USER_MSG   = ("<image>\nWrite a radiologic report on the given chest "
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

IMAGE_TOKEN_INDEX = -200

def _build_prompt(tokenizer) -> str:
    return (f"{tokenizer.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n"
            f"{USER_MSG.strip()} [/INST]")

def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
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
# Preprocess for CXR‑LLaVA ViT (512×512, grayscale, [-1, 1])
# ================================================================
_VIT_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),                   # [0,1]
    transforms.Normalize([0.5], [0.5]),      # [-1,1]
])

def vit_preprocess(pil_image: Image.Image, device: torch.device,
                   dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Preprocess for CXR‑LLaVA CLIP‑ViT: grayscale, 512×512, normalised to [-1,1]."""
    gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
    x = _VIT_TRANSFORM(gray).unsqueeze(0)   # (1,1,512,512)
    return x.to(device, dtype=dtype)


# ================================================================
# ViT Classifier  (CXR‑LLaVA vision tower + linear head)
# ================================================================
class ViTClassifier(nn.Module):
    """
    Wraps the frozen CLIP‑ViT from CXR‑LLaVA and adds a trainable linear
    classifier head on the CLS token for 14‑class CheXpert prediction.
    """

    def __init__(self, vision_tower: nn.Module, hidden_dim: int,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.vt = vision_tower
        self.classifier = nn.Linear(hidden_dim, num_classes)
        # Freeze the ViT backbone
        for p in self.vt.parameters():
            p.requires_grad = False

    # ---------- internal ViT forward ----------
    def _vit_forward(self, x: torch.Tensor, need_attn_grad: bool = False):
        """
        Forward through the CLIP‑ViT.
        When *need_attn_grad* is True, attention weights are retained in the
        computation graph so that Transformer‑LRP can compute their gradients.
        """
        vt = self.vt
        conv_dtype = vt.conv1.weight.dtype

        x = vt.conv1(x.to(conv_dtype))
        grid_h, grid_w = x.shape[-2], x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

        if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
            cls_tok = vt.class_embedding.to(x.dtype)
            if cls_tok.dim() == 1:
                cls_tok = cls_tok.unsqueeze(0).unsqueeze(0)
            x = torch.cat([cls_tok.expand(x.shape[0], -1, -1), x], dim=1)

        if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
            pe = vt.positional_embedding.to(x.dtype)
            x = x + pe[:x.shape[1]]

        x = vt.ln_pre(x)
        x = x.permute(1, 0, 2)                     # [S, B, D]

        attentions = [] if need_attn_grad else None
        for block in vt.transformer.resblocks:
            res = x
            x_ln = block.ln_1(x)
            ao, att_w = block.attn(
                x_ln, x_ln, x_ln,
                need_weights=need_attn_grad,
                average_attn_weights=False if need_attn_grad else True,
            )
            if need_attn_grad and att_w is not None:
                att_w.retain_grad()
                attentions.append(att_w)
            x = res + ao
            x = x + block.mlp(block.ln_2(x))

        x = x.permute(1, 0, 2)                     # [B, S, D]
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)

        cls_emb = x[:, 0, :].float()
        return cls_emb, attentions, grid_h, grid_w

    # ---------- standard forward (training / inference) ----------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            cls_emb, _, _, _ = self._vit_forward(x, need_attn_grad=False)
        logits = self.classifier(cls_emb)
        return logits

    # ---------- forward with attention tracking (for LRP) ----------
    def forward_with_attn(self, x: torch.Tensor):
        cls_emb, attentions, gh, gw = self._vit_forward(x, need_attn_grad=True)
        logits = self.classifier(cls_emb)
        return logits, attentions, gh, gw

    # ---------- CLS feature extraction (no grad) ----------
    @torch.no_grad()
    def extract_cls(self, x: torch.Tensor) -> torch.Tensor:
        cls_emb, _, _, _ = self._vit_forward(x, need_attn_grad=False)
        return cls_emb


# ================================================================
# Transformer‑LRP  (Chefer et al. CVPR 2021)
# ================================================================
def transformer_lrp(
    vit_cls: ViTClassifier,
    x_input: torch.Tensor,          # (1,1,512,512)
    class_idx: int,
    orig_size: tuple = (512, 512),
) -> np.ndarray:
    """
    Class‑specific Transformer‑LRP (Chefer et al. 2021).

    Algorithm
    ---------
    1. Forward through ViT collecting attention weights with grad tracking.
    2. Backward from the target class logit.
    3. Per layer:  score = (A ⊙ ∂y/∂A)⁺  averaged across heads.
    4. Skip connection:  score ← score + I   (identity).
    5. Row‑normalise to preserve total relevance.
    6. Accumulate across layers:  R = score_L @ score_{L-1} @ … @ score_1.
    7. CLS→patch relevance → reshape to spatial grid → upsample.
    """
    x = x_input.detach().clone().float().requires_grad_(True)

    vit_cls.zero_grad()
    logits, attentions, grid_h, grid_w = vit_cls.forward_with_attn(x)

    # Backward from target class
    logits[0, class_idx].backward(retain_graph=True)

    # --- Chefer et al. relevance accumulation ---
    num_tokens = attentions[0].shape[-1]           # S = 1 (CLS) + P
    device = attentions[0].device
    R = torch.eye(num_tokens, device=device).unsqueeze(0)   # (1, S, S)

    for att_w in attentions:
        grad = att_w.grad
        if grad is not None:
            cam = (att_w.float() * grad.float()).clamp(min=0).mean(dim=1).detach()
        else:
            cam = att_w.float().mean(dim=1).detach()

        # Skip connection: add identity
        cam = cam + torch.eye(num_tokens, device=device).unsqueeze(0)
        # Row‑normalise to preserve total relevance
        cam = cam / (cam.sum(dim=-1, keepdim=True) + 1e-9)
        # Accumulate
        R = cam @ R

    # CLS → patch relevance
    P = grid_h * grid_w
    patch_rel = R[0, 0, 1:1 + P]
    heatmap = patch_rel.reshape(grid_h, grid_w)

    # Upsample to original image resolution
    heatmap = F.interpolate(
        heatmap.unsqueeze(0).unsqueeze(0), size=orig_size,
        mode="bilinear", align_corners=False,
    )[0, 0]
    heatmap = F.relu(heatmap)
    return heatmap.cpu().numpy()


# ================================================================
# Classifier head training
# ================================================================
def _extract_all_cls_features(
    vit_cls: ViTClassifier,
    data: List[Dict],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract CLS features and binary labels for every image in *data*."""
    features, labels = [], []
    for row in data:
        img_name = (row.get("image")
                    or (row.get("images", [None])[0] if row.get("images") else None))
        if not img_name:
            continue
        img_path = (IMG_DIR / img_name).resolve()
        if not img_path.exists():
            continue

        pil = load_image(img_path)
        x = vit_preprocess(pil, device, dtype)
        cls_feat = vit_cls.extract_cls(x).squeeze(0).cpu()      # (D,)

        gt_report = _extract_gt_report(row)
        gt_findings = extract_findings(gt_report)
        label_vec = torch.zeros(NUM_CLASSES)
        for f_label, _, _ in gt_findings:
            idx = LABEL_TO_IDX.get(f_label.lower())
            if idx is not None:
                label_vec[idx] = 1.0
        if not gt_findings:
            label_vec[0] = 1.0                                  # "No Finding"

        features.append(cls_feat)
        labels.append(label_vec)

    return torch.stack(features), torch.stack(labels)


def train_classifier_head(
    vit_cls: ViTClassifier,
    data: List[Dict],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Train the linear classifier head on CLS features from the frozen ViT."""
    print("  Extracting CLS features from ViT (this may take a while) ...")
    features, labels = _extract_all_cls_features(vit_cls, data, device, dtype)
    print(f"  Training set: {features.shape[0]} images, {features.shape[1]}-dim features, "
          f"{NUM_CLASSES} classes")

    feat_gpu = features.to(device)
    lab_gpu  = labels.to(device)

    optimiser = torch.optim.Adam(vit_cls.classifier.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    vit_cls.classifier.train()
    for epoch in range(1, TRAIN_EPOCHS + 1):
        logits = vit_cls.classifier(feat_gpu)
        loss = criterion(logits, lab_gpu)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if epoch % 20 == 0 or epoch == 1:
            print(f"    Epoch {epoch:>3d}/{TRAIN_EPOCHS}  loss={loss.item():.4f}")
    vit_cls.classifier.eval()

    # Save checkpoint
    CLASSIFIER_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vit_cls.classifier.state_dict(), CLASSIFIER_CKPT)
    print(f"  Classifier head saved -> {CLASSIFIER_CKPT}")


# ================================================================
# Process one image
# ================================================================
def process_image(
    llava_model,
    vit_cls: ViTClassifier,
    pil_image: Image.Image,
    img_path: Path,
    out_dir: Path,
    gt_report: str = ""
) -> int:

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W_img, H_img = pil_image.size

    # 1) Generate report ---------------------------------------------------
    print("    Generating report ...")
    llava_model.eval()
    with torch.no_grad():
        try:
            report = llava_model.write_radiologic_report(
                image=pil_image, temperature=0.2, top_p=0.9,
            )
        except Exception as e:
            print(f"    ERROR report: {e}")
            report = ""

    report = report.strip()
    if not report:
        (out_dir / "error.txt").write_text("Empty report", encoding="utf-8")
        return 0
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print(f"    Report: {report[:120]}...")

    # 2) Extract findings from generated report ----------------------------
    findings = extract_findings(report)
    finding_labels = [f[0] for f in findings]

    # GT comparison (optional)
    gt_list = []
    if gt_report:
        gt_raw = extract_findings(gt_report)
        gt_list = [f[0] for f in gt_raw]
        if not gt_list:
            for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b"]:
                if re.search(p, gt_report, re.IGNORECASE):
                    gt_list = ["no finding"]
                    break
        print(f"    GT Findings ({len(gt_list)}): {gt_list}")

    if not findings:
        finding_labels = ["no finding"]
    print(f"    Model Findings ({len(finding_labels)}): {finding_labels}")

    if gt_report:
        matched  = set(finding_labels) & set(gt_list)
        m_only   = set(finding_labels) - set(gt_list)
        gt_only  = set(gt_list) - set(finding_labels)
        print(f"    Matched: {sorted(matched) if matched else '(none)'}")
        if m_only:
            print(f"    Model-only: {sorted(m_only)}")
        if gt_only:
            print(f"    GT-only (missed): {sorted(gt_only)}")

    if not findings:
        print("    No actionable findings -> skip heatmaps")
        _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, 0)
        return 0

    # Filter to only GT-matched findings -----------------------------------
    if gt_report:
        matched_set = set(finding_labels) & set(gt_list)
        findings = [(l, s, e) for l, s, e in findings if l in matched_set]
        if not findings:
            print("    No findings match GT -> skip heatmaps")
            _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, 0)
            return 0
        print(f"    Generating heatmaps for {len(findings)} GT-matched findings: "
              f"{[f[0] for f in findings]}")

    # 3) Offload LLM to CPU to free VRAM for XAI ---------------------------
    if torch.cuda.is_available() and hasattr(llava_model, 'llama'):
        llava_model.llama.to('cpu')
        torch.cuda.empty_cache()
        gc.collect()
        print("    [mem] LLM offloaded to CPU for XAI")

    # 4) ViT Classifier forward (once) -------------------------------------
    x3 = vit_preprocess(pil_image, DEVICE, TORCH_DTYPE)
    with torch.no_grad():
        logits_all = vit_cls(x3)[0]                      # (NUM_CLASSES,)
        probs_all  = torch.sigmoid(logits_all).cpu().numpy()

    # 5) Per-finding heatmaps (Transformer-LRP) ----------------------------
    count = 0
    for fi, (label, _, _) in enumerate(findings, start=1):
        safe = label.lower().replace(" ", "_").replace("/", "_")[:40]
        idx = LABEL_TO_IDX.get(label.lower())
        if idx is None:
            print(f"      {fi}. {label} -> SKIP (no classifier index mapping)")
            continue

        print(f"      {fi}. {label} -> idx={idx} ({CHEXPERT_LABELS[idx]}) "
              f"prob={probs_all[idx]:.3f}")

        # Transformer-LRP heatmap (Chefer et al. 2021)
        if "lrp" in XAI_METHODS:
            hm_lrp = transformer_lrp(
                vit_cls, x3, class_idx=idx, orig_size=(H_img, W_img)
            )
            save_heatmap(
                pil_image, hm_lrp,
                (out_dir / f"f{fi:02d}_{safe}_lrp.png")
            )
            count += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 6) Restore LLM to GPU ------------------------------------------------
    if torch.cuda.is_available() and hasattr(llava_model, 'llama'):
        llava_model.llama.to(DEVICE)
        torch.cuda.empty_cache()
        gc.collect()
        print("    [mem] LLM restored to GPU")

    _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, count)
    return count


def _write_summary(out_dir, img_path, report, finding_labels, gt_report, gt_list, count):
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
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ================================================================
# main
# ================================================================
def main():
    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    # Set default CUDA device so internally-created tensors land on the right GPU
    if DEVICE.type == "cuda":
        torch.cuda.set_device(DEVICE)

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

    # --- Load CXR‑LLaVA (generation only) ---
    llava_model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"": DEVICE} if DEVICE.type == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager",
    ).eval()

    # Force eager attention on inner LLaMA to avoid SDPA fallback warnings
    if hasattr(llava_model, "llama") and hasattr(llava_model.llama, "config"):
        llava_model.llama.config._attn_implementation = "eager"

    # Set chat template so write_radiologic_report works
    if not getattr(llava_model.tokenizer, 'chat_template', None):
        llava_model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE
        print("Set LLaMA-2 chat template on tokenizer")

    print("Model loaded\n")

    # --- Build ViT classifier (CXR-LLaVA vision tower + linear head) ---
    vt = llava_model.vision_tower
    hidden_dim = (
        vt.ln_post.weight.shape[0] if hasattr(vt, "ln_post")
        else vt.class_embedding.shape[-1]
    )
    vit_cls = ViTClassifier(vt, hidden_dim, NUM_CLASSES).to(DEVICE).eval()
    print(f"ViTClassifier: hidden_dim={hidden_dim}, classes={NUM_CLASSES}")
    print(f"CheXpert labels: {CHEXPERT_LABELS}")

    # --- Read full dataset (used for both training & inference) ---
    all_data = read_jsonl(JSONL)

    # --- Train or load classifier head ---
    if CLASSIFIER_CKPT.exists():
        vit_cls.classifier.load_state_dict(
            torch.load(CLASSIFIER_CKPT, map_location=DEVICE, weights_only=True)
        )
        vit_cls.classifier.eval()
        print(f"Loaded classifier checkpoint from {CLASSIFIER_CKPT}")
    else:
        print("No classifier checkpoint found — training from scratch ...")
        # Offload LLM to CPU to free VRAM for feature extraction
        if torch.cuda.is_available() and hasattr(llava_model, 'llama'):
            llava_model.llama.to('cpu')
            torch.cuda.empty_cache(); gc.collect()
        train_classifier_head(vit_cls, all_data, DEVICE, TORCH_DTYPE)
        # Restore LLM
        if torch.cuda.is_available() and hasattr(llava_model, 'llama'):
            llava_model.llama.to(DEVICE)
            torch.cuda.empty_cache(); gc.collect()

    # --- Iterate dataset (inference) ---
    data = all_data
    if LIMIT is not None:
        data = data[:LIMIT]
    total = 0

    for idx, row in enumerate(data, start=1):
        img_name = row.get("image") or (row.get("images", [None])[0] if row.get("images") else None)
        if not img_name:
            continue
        img_path = (IMG_DIR / img_name).resolve()
        if not img_path.exists():
            print(f"[{idx}] SKIP: {img_path}")
            continue

        pil = load_image(img_path)
        sid = get_image_id(img_path)
        sample_dir = OUT_ROOT / sid
        gt_report = _extract_gt_report(row)

        print(f"[{idx}] {img_path.name} -> {sample_dir}")
        n = process_image(llava_model, vit_cls, pil, img_path, sample_dir,
                          gt_report=gt_report)
        total += n
        print(f"    -> {n} heatmaps\n")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done -- {total} heatmaps in {OUT_ROOT}")


if __name__ == "__main__":
    main()