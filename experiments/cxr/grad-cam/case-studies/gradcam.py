#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CXR-LLaVA v2 — Text-conditioned Vision-tower Grad-CAM (Transformer-CAM)
-----------------------------------------------------------------------

What this script does
1) Loads ECOFRI/CXR-LLAVA-v2 with eager attention (no SDPA warning spam).
2) For each image in JSONL:
   a) Generates a radiology report (via model.write_radiologic_report).
   b) Extracts CheXpert-style findings from the report.
   c) For each finding:
       • Get text embedding in the LLM space.
       • Forward the grayscale (1ch) image through the vision tower up to the last K transformer blocks.
       • Project patch features to LLM space via the model's projector (mm_projector / vision_proj).
       • Define a scalar score = cosine( mean(projected_patches), text_embedding ).
       • Backprop to compute gradients on the last K block inputs.
       • Compute Grad-CAM (weighted activations) and aggregate across blocks.
       • Reshape (gh, gw) -> upscale -> blend -> save per-finding PNG.

Why this is better (for anatomy) than decoder token attention
- Uses spatial features of the vision tower directly (explicit 2-D structure).
- Conditioning by the finding text yields per-finding saliency without relying on weak decoder image-attention.
- Works even if decoder barely attends the image during text generation.

Notes
- Image is forced to grayscale (1,1,512,512) to match vision_tower.conv1(in_channels=1).
- Robust projector discovery: uses model.mm_projector or vision_proj; falls back safely.
- Optional anatomical priors can be applied as a gentle mask (toggle in config).
"""

from __future__ import annotations
import json, re, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel


# =========================
# Paths / Config
# =========================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_ROOT  = Path("local/CXRLLaVAtest/xainewtest/vit/gradcam")

MODEL_ID   = "ECOFRI/CXR-LLAVA-v2"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE= torch.bfloat16 if torch.cuda.is_available() else torch.float32
LIMIT      = 3  # set None to process all

# =========================
# Grad-CAM knobs
# =========================
K_BLOCKS          = 4     # Use the last K transformer blocks for Grad-CAM
BLUR_SIGMA        = 0.7   # Gaussian blur for nicer maps (set None to disable)
PERCENT_LOW       = 88.0  # visualization lower percentile
PERCENT_HIGH      = 99.7  # visualization upper percentile
ALPHA_BLEND       = 0.5   # overlay alpha


# =========================
# Labels & variations
# =========================
LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding": ["no finding", "no acute", "unremarkable", "normal", "clear lungs", "no abnormality", "no significant"],
    "enlarged cardiomediastinum": ["enlarged cardiomediastinum", "mediastinal widening", "widened mediastinum", "mediastinal enlargement"],
    "cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "heart enlargement", "enlarged cardiac",
                     "heart is enlarged", "heart is prominent", "heart size is prominent", "prominent heart",
                     "mildly enlarged", "moderately enlarged", "severely enlarged"],
    "lung opacity": ["lung opacity", "opacity", "opacities", "opacification", "airspace opacity", "ground glass"],
    "lung lesion": ["lung lesion", "lesion", "nodule", "nodules", "mass", "tumor"],
    "edema": ["edema", "pulmonary edema", "interstitial edema", "vascular congestion", "congestion"],
    "consolidation": ["consolidation", "consolidations", "consolidative"],
    "pneumonia": ["pneumonia", "infectious", "infection", "infiltrate"],
    "atelectasis": ["atelectasis", "collapse", "volume loss"],
    "pneumothorax": ["pneumothorax", "pneumothoraces"],
    "pleural effusion": ["pleural effusion", "effusion", "effusions"],
    "pleural other": ["pleural thickening", "pleural abnormality"],
    "fracture": ["fracture", "fractures", "rib fracture", "broken"],
    "support devices": ["support devices", "device", "tube", "catheter", "pacemaker", "line", "picc",
                        "ett", "endotracheal", "central line", "chest tube", "tracheostomy"],
}
MEDICAL_FINDINGS: List[str] = []
FINDING_TO_LABEL: Dict[str, str] = {}
for _label, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        MEDICAL_FINDINGS.append(_v)
        FINDING_TO_LABEL[_v.lower()] = _label

NEGATION_CUES = [
    "no ", "no evidence of", "without", "negative for", "absence of",
    "not ", "ruled out", "denies", "no acute", "no focal", "no overt",
    "clear of", "free of", "nor ", "neither", "absent",
]


# =========================
# I/O helpers
# =========================
def read_jsonl(p: Path) -> List[Dict]:
    rows=[]
    with p.open("r",encoding="utf-8") as f:
        for ln in f:
            ln=ln.strip()
            if ln: rows.append(json.loads(ln))
    return rows

def load_image(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")

def get_image_id(p: Path) -> str:
    return p.stem

def _extract_gt_report(row: Dict) -> str:
    conv = row.get("conversation", [])
    for t in conv:
        if t.get("from")=="gpt":
            return t.get("value","")
    return row.get("answer", row.get("report", row.get("text","")))

# =========================
# Findings extraction
# =========================
def _is_negated(text: str, start: int, end: int, window: int=60) -> bool:
    s=max(0,start-window)
    ctx=text[s:start].lower()
    for d in ['. ', '.\n','; ']:
        i=ctx.rfind(d)
        if i>=0:
            ctx=ctx[i+len(d):]; break
    return any(c in ctx for c in NEGATION_CUES)

def extract_findings(text: str) -> List[Tuple[str,int,int]]:
    out=[]; used=set()
    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        for m in re.finditer(r"\b"+re.escape(term)+r"\b", text, re.I):
            canon=FINDING_TO_LABEL[term.lower()]
            if canon=="no finding" or _is_negated(text,m.start(),m.end()):
                continue
            if canon not in used:
                used.add(canon); out.append((canon, m.start(), m.end()))
    if not out:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b"]:
            if re.search(p, text, re.I):
                out=[("no finding",0,0)]; break
    return sorted(out, key=lambda x:x[1])

# =========================
# Prompt helpers
# =========================
SYSTEM_MSG = "You are a helpful radiologist. Interpret the chest x-ray."
USER_MSG   = "<image>\nWrite a radiologic report covering atelectasis, cardiomegaly, consolidation, pulmonary edema, pleural effusion, pneumothorax.\n"
LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role']=='system' %}{% set loop_messages=messages[1:] %}{% set sys=messages[0]['content'] %}"
    "{% else %}{% set loop_messages=messages %}{% set sys=false %}{% endif %}"
    "{% for m in loop_messages %}"
    "{% if loop.index0==0 and sys!=false %}{% set c='<<SYS>>\\n'+sys+'\\n<</SYS>>\\n\\n'+m['content'] %}"
    "{% else %}{% set c=m['content'] %}{% endif %}"
    "{% if m['role']=='user' %}{{ bos_token+'[INST] '+c.strip()+' [/INST]' }}"
    "{% else %}{{ ' '+c.strip()+' '+eos_token }}{% endif %}"
    "{% endfor %}"
)
def _build_prompt(tok) -> str:
    return f"{tok.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n{USER_MSG.strip()} [/INST]"

# =========================
# Preprocess grayscale (1,1,512,512)
# =========================
def _preprocess_gray_1ch(pil: Image.Image, device, dtype):
    from torchvision import transforms
    g=pil.convert("L").resize((512,512), Image.BILINEAR)
    tfm=transforms.Compose([
        transforms.ToTensor(),             # (1,512,512)
        transforms.Normalize([0.5],[0.5])  # ~[-1,1]
    ])
    t=tfm(g).unsqueeze(0)                 # (1,1,512,512)
    return t.to(device, dtype=dtype)

# =========================
# Projector discovery
# =========================
def _get_projector(model) -> Optional[nn.Module]:
    proj = getattr(model, "mm_projector", None) or getattr(model, "vision_proj", None)
    if proj is not None: return proj
    for n,m in model.named_modules():
        if "proj" in n.lower() and isinstance(m, (nn.Linear, nn.Sequential)):
            return m
    return None

# =========================
# Vision-tower forward & Grad-CAM
# =========================
@dataclass
class VisionGrid:
    patches: torch.Tensor  # (1,P,D_vit)
    grid_h: int
    grid_w: int

def _encode_vision_grid(model, pil: Image.Image) -> VisionGrid:
    vt=model.vision_tower
    dev, dtype=model.device, model.dtype
    x=_preprocess_gray_1ch(pil,dev,dtype) # (1,1,512,512)
    # Patch embedding
    with torch.no_grad():
        x=vt.conv1(x)                     # (1,C,gh,gw)
        gh,gw=x.shape[-2], x.shape[-1]
        x=x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1) # (1,P,D)
        # class token
        if hasattr(vt,"class_embedding") and vt.class_embedding is not None:
            cls=vt.class_embedding.to(x.dtype)
            if cls.dim()==1: cls=cls.unsqueeze(0).unsqueeze(0)
            x=torch.cat([cls.expand(x.shape[0],-1,-1), x], dim=1)
        # pos embedding
        if hasattr(vt,"positional_embedding") and vt.positional_embedding is not None:
            pe=vt.positional_embedding.to(x.dtype)
            x = x + pe[:x.shape[1]]
        # pre LN
        x=vt.ln_pre(x)
        x=x.permute(1,0,2)  # (S,1,D)
    # Return grid at this stage (we'll step through last K blocks with grad enabled)
    return VisionGrid(patches=x.permute(1,0,2), grid_h=gh, grid_w=gw)  # (1,S,D) incl CLS

def _text_embedding_llm(model, label: str) -> torch.Tensor:
    ids=model.tokenizer.encode(label, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        # average token embeddings; move to float for cosine
        emb=model.llama.embed_tokens(ids).mean(dim=1)[0].float()
    return emb  # (D_llm,)

def _gradcam_for_label(model, pil: Image.Image, projector: nn.Module, label: str, K_blocks: int) -> Tuple[np.ndarray,int,int]:
    """
    Returns (heatmap_gh_gw in [0,1], gh, gw)
    """
    vt=model.vision_tower
    dev, dtype=model.device, model.dtype

    # 1) Encode up to pre-transformer output (with CLS)
    vg=_encode_vision_grid(model, pil)   # patches shape (1,S,D)
    x=vg.patches.permute(1,0,2)          # (S,1,D), grad path begins here

    blocks=list(vt.transformer.resblocks)
    num=len(blocks)
    K=max(1, min(K_blocks, num))
    start=num-K

    # Run earlier blocks without grad for speed
    with torch.no_grad():
        for b in blocks[:start]:
            res=x
            x_ln=b.ln_1(x)
            ao,_=b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + b.mlp(b.ln_2(x))

    # Enable grad for last-K
    block_inputs=[]
    for b in blocks[start:]:
        x=x.detach().requires_grad_(True)
        block_inputs.append(x)
        res=x
        x_ln=b.ln_1(x)
        ao,_=b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
        x = res + ao
        x = x + b.mlp(b.ln_2(x))

    x=x.permute(1,0,2)   # (1,S,D)
    # optional post-LN
    if hasattr(vt,"ln_post"):
        x=vt.ln_post(x)

    # 2) Remove CLS; keep P=gh*gw patches
    P=vg.grid_h*vg.grid_w
    patches=x[:, 1:1+P, :]   # (1,P,D_vit)

    # 3) Project to LLM space and compute similarity with text embedding
    proj_dtype=next(projector.parameters()).dtype
    with torch.enable_grad():
        projected=projector(patches.to(proj_dtype))             # (1,P,D_llm)
        mean_proj=F.normalize(projected.float().mean(dim=1), dim=-1)  # (1,D_llm)
        text_emb=F.normalize(_text_embedding_llm(model, label).unsqueeze(0).to(dev), dim=-1) # (1,D_llm)
        score=(mean_proj * text_emb).sum()   # scalar

    # 4) Backprop to last-K block inputs; accumulate Grad-CAM
    model.zero_grad(set_to_none=True)
    if hasattr(projector, "zero_grad"): projector.zero_grad(set_to_none=True)
    score.backward()

    cam_accum=torch.zeros(P, dtype=torch.float32)
    n_ok=0
    for x_in in block_inputs:
        if x_in.grad is None: continue
        g = x_in.grad.permute(1,0,2)   # (1,S,D)
        a = x_in.detach().permute(1,0,2)
        gp = g[:, 1:1+P, :].float()    # drop CLS
        ap = a[:, 1:1+P, :].float()
        # weights are channel-wise avg gradient per patch
        w = gp.mean(dim=1, keepdim=True)      # (1,1,D)
        c = F.relu((w * ap).sum(dim=-1))[0]   # (P,)
        cam_accum += c.detach().cpu()
        n_ok += 1

    if n_ok == 0:
        return np.zeros((vg.grid_h, vg.grid_w), np.float32), vg.grid_h, vg.grid_w

    cam = (cam_accum / n_ok).numpy()
    # Normalize to [0,1] at grid scale (not full image yet)
    cam = cam - cam.min()
    if cam.max() > 0: cam = cam / cam.max()
    cam = cam.reshape(vg.grid_h, vg.grid_w)
    return cam, vg.grid_h, vg.grid_w

# =========================
# Visualization utils
# =========================
def _resize_to(hm: np.ndarray, size_hw: Tuple[int,int]) -> np.ndarray:
    H,W=size_hw
    t=torch.from_numpy(hm).unsqueeze(0).unsqueeze(0).float()
    r=F.interpolate(t, size=(H,W), mode="bilinear", align_corners=False)[0,0].numpy()
    return r

def _save_overlay(pil: Image.Image, hm: np.ndarray, out: Path, alpha: float = ALPHA_BLEND):
    lo,hi=np.percentile(hm, [PERCENT_LOW, PERCENT_HIGH])
    if hi<=lo: hi=lo+1e-6
    hm=np.clip((hm-lo)/(hi-lo), 0, 1).astype(np.float32)
    if BLUR_SIGMA and BLUR_SIGMA>0:
        try:
            import cv2
            hm=cv2.GaussianBlur(hm,(0,0), BLUR_SIGMA)
        except Exception:
            pass
    import matplotlib
    cmap=matplotlib.colormaps.get_cmap("magma")
    col=(cmap(hm)[...,:3]*255).astype(np.uint8)
    col_img=Image.fromarray(col).resize(pil.size, Image.BILINEAR)
    blend = alpha*np.asarray(col_img,np.float32) + (1-alpha)*np.asarray(pil,np.float32)
    Image.fromarray(blend.clip(0,255).astype(np.uint8)).save(out)

# =========================
# Per-image pipeline
# =========================
def process_image(model, pil: Image.Image, img_path: Path, out_dir: Path, projector: Optional[nn.Module]) -> int:
    if out_dir.exists(): shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W,H=pil.size

    # 1) Generate report
    print(" Generating report ...")
    with torch.no_grad():
        try:
            report = model.write_radiologic_report(image=pil, temperature=0.2, top_p=0.9)
        except Exception as e:
            print(" ERROR report:", e); report=""
    report=report.strip()
    if not report:
        (out_dir/"error.txt").write_text("Empty report"); return 0
    (out_dir/"report.txt").write_text(report)
    print(" Report:", report[:160], "...")

    # 2) Extract findings
    findings = extract_findings(report)
    labels   = [f[0] for f in findings]
    if not findings or (len(labels)==1 and labels[0]=="no finding"):
        print(" No actionable findings.")
        _write_summary(out_dir, img_path, report, labels, 0)
        return 0

    if projector is None:
        print(" WARNING: projector not found — cannot do text-conditioned Grad-CAM")
        _write_summary(out_dir, img_path, report, labels, 0)
        return 0

    # 3) Compute per-finding Grad-CAM
    saved=0
    for i,(label,_,_) in enumerate(findings, start=1):
        print(f" {i}. {label}")
        try:
            cam_gg, gh, gw = _gradcam_for_label(model, pil, projector, label, K_BLOCKS)

            cam_full=_resize_to(cam_gg, (H,W))
            name = label.lower().replace(" ","_").replace("/","_")[:48]
            _save_overlay(pil, cam_full, out_dir/f"f{i:02d}_{name}.png")
            saved+=1
            print("  -> saved")
        except Exception as e:
            print("  -> failed:", e)

    _write_summary(out_dir, img_path, report, labels, saved)
    return saved

def _write_summary(out_dir: Path, img_path: Path, report: str, labels: List[str], n: int):
    (out_dir/"summary.json").write_text(json.dumps({
        "image": img_path.name,
        "report": report,
        "findings": labels,
        "xai_methods": ["vit_gradcam_text_cond"],
        "num_heatmaps": n,
    }, indent=2))

# =========================
# main
# =========================
def main():
    print("Loading model...")
    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"":0} if DEVICE.type=="cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()

    if hasattr(model, "llama") and hasattr(model.llama, "config"):
        model.llama.config._attn_implementation="eager"
    if not getattr(model.tokenizer, "chat_template", None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE

    projector = _get_projector(model)
    if projector is None:
        print("WARNING: No vision→LLM projector found; Grad-CAM will be skipped.")
    else:
        # log one linear's shape if present
        try:
            for m in (projector.modules() if hasattr(projector,'modules') else [projector]):
                if isinstance(m, nn.Linear):
                    print(f"Projector: {m.in_features} -> {m.out_features}")
                    break
        except Exception:
            print(f"Projector found: {type(projector).__name__}")

    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    data=read_jsonl(JSONL)
    if LIMIT is not None: data=data[:LIMIT]

    total=0
    for idx,row in enumerate(data, start=1):
        img_name = row.get("image") or (row.get("images",[None])[0] if row.get("images") else None)
        if not img_name: continue
        img_path=(IMG_DIR/img_name).resolve()
        if not img_path.exists():
            print(f"[{idx}] SKIP: {img_path}"); continue

        pil=load_image(img_path)
        out_dir=OUT_ROOT/get_image_id(img_path)
        print(f"[{idx}] {img_path.name} -> {out_dir}")
        n=process_image(model, pil, img_path, out_dir, projector)
        total+=n
        print(f" -> {n} heatmaps\n")
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"Done -- {total} heatmaps in {OUT_ROOT}")

if __name__=="__main__":
    main()