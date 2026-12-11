#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Token→Region Cross-Attention for CXR-LLaVA v2 (rewritten from scratch)

Design goals:
  • Finding-specific maps even when decoder attention is low & diffuse.
  • Robust to “uniform” rows by mass gating, temperature-softmax, top-k sparsification,
    and light contrast against a uniform prior.
  • Channel-safe (1ch grayscale) and dynamically sized (P = gh*gw via conv1).

Outputs per image:
  report.txt
  summary.json
  f01_<finding>.png, f02_<finding>.png, ...
"""

from __future__ import annotations
import json, re, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel


# =========================
# Paths / Config
# =========================
DATA_ROOT = Path("local/MIMICtest")
IMG_DIR   = DATA_ROOT / "images"
JSONL     = DATA_ROOT / "test.jsonl"
OUT_ROOT  = Path("local/CXRLLaVAtest/xainewtest/tokenregion")

MODEL_ID   = "ECOFRI/CXR-LLAVA-v2"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE= torch.bfloat16 if torch.cuda.is_available() else torch.float32
LIMIT      = 3  # set None to process all

# =========================
# Method knobs (tuned)
# =========================
CAPTURE_LAST_LAYERS = 4    # capture these many decoder layers
AGGREGATE_LAST_K    = 2    # but aggregate only the last-K (e.g., 2)

TOKEN_WINDOW        = 1    # expand ±1 around matched tokens
MASS_THRESH         = 0.02 # min attention mass to image slice to keep a token row
TEMP_SOFTMAX        = 0.35 # softmax temperature (<1 => sharper)
TOPK_FRACTION       = 0.05 # keep top 5% image tokens per row, zero others
PRIOR_ALPHA         = 0.05 # subtract alpha * uniform prior before accumulation
ATTN_GAMMA          = 1.15 # very mild sharpening post top-k (set 1.0 to disable)

# Visualization
PERCENT_LOW, PERCENT_HIGH = 88.0, 99.7
USE_BLUR = True
ALPHA_BLEND = 0.5

# =========================
# Label variations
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
    "pleural other": ["pleural other", "pleural thickening", "pleural abnormality"],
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

def _extract_gt_report(row: Dict) -> str:
    conv = row.get("conversation", [])
    for t in conv:
        if t.get("from") == "gpt":
            return t.get("value", "")
    return row.get("answer", row.get("report", row.get("text", "")))


# =========================
# Findings extraction
# =========================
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
    out, used = [], set()
    for term in sorted(MEDICAL_FINDINGS, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for m in pat.finditer(text):
            canon = FINDING_TO_LABEL[term.lower()]
            if canon == "no finding" or _is_negated(text, m.start(), m.end()):
                continue
            if canon not in used:
                used.add(canon)
                out.append((canon, m.start(), m.end()))
    if not out:
        for p in [r"\bnormal\b", r"\bclear\b", r"\bunremarkable\b", r"\bno significant\b"]:
            if re.search(p, text, re.IGNORECASE):
                out.append(("no finding", 0, 0))
                break
    return sorted(out, key=lambda x: x[1])


# =========================
# Prompt & tokenizer helpers
# =========================
SYSTEM_MSG = "You are a helpful radiologist. Interpret the chest x-ray."
USER_MSG = (
    "<image>\nWrite a radiologic report covering atelectasis, "
    "cardiomegaly, consolidation, pulmonary edema, pleural effusion, pneumothorax.\n"
)
LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role']=='system' %}"
    "{% set loop_messages=messages[1:] %}"
    "{% set sys=messages[0]['content'] %}"
    "{% else %}{% set loop_messages=messages %}{% set sys=false %}{% endif %}"
    "{% for m in loop_messages %}"
    "{% if loop.index0==0 and sys!=false %}"
    "{% set c='<<SYS>>\\n'+sys+'\\n<</SYS>>\\n\\n'+m['content'] %}"
    "{% else %}{% set c=m['content'] %}{% endif %}"
    "{% if m['role']=='user' %}{{ bos_token+'[INST] '+c.strip()+' [/INST]' }}"
    "{% else %}{{ ' '+c.strip()+' '+eos_token }}{% endif %}"
    "{% endfor %}"
)
def _build_prompt(tok) -> str:
    return f"{tok.bos_token}[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n{USER_MSG.strip()} [/INST]"

def tokenizer_image_token(prompt, tokenizer, image_token_index=-200, return_tensors=None):
    parts = prompt.split("<image>")
    ids = []
    if parts and parts[0]:
        ids = tokenizer.encode(parts[0])
    for part in parts[1:]:
        ids.append(image_token_index)
        if part:
            ids.extend(tokenizer.encode(part, add_special_tokens=False))
    if return_tensors == "pt":
        return torch.tensor(ids, dtype=torch.long)
    return ids


# =========================
# Grayscale preprocessor (1,1,512,512)
# =========================
def _preprocess_gray_1ch(pil: Image.Image, device, dtype):
    from torchvision import transforms
    g = pil.convert("L").resize((512, 512), Image.BILINEAR)
    tfm = transforms.Compose([
        transforms.ToTensor(),              # (1,512,512)
        transforms.Normalize([0.5], [0.5])  # ~[-1,1]
    ])
    t = tfm(g).unsqueeze(0)                 # (1,1,512,512)
    return t.to(device, dtype=dtype)


# =========================
# Attention cache
# =========================
@dataclass
class TokenRegionCache:
    report: str
    per_layer_img_cols: List[torch.Tensor]   # (Q,P)
    per_layer_nonimg_mu: List[torch.Tensor]  # (Q,)
    num_image_tokens: int
    grid_h: int
    grid_w: int
    report_start: int
    report_token_ids: List[int]

def _detect_grid_from_conv(model, pil: Image.Image) -> Tuple[int, int, int]:
    vt = model.vision_tower
    dev, dtype = model.device, model.dtype
    pix = _preprocess_gray_1ch(pil, dev, dtype)
    with torch.no_grad():
        x = vt.conv1(pix)  # (1,C,gh,gw)
        gh, gw = x.shape[-2], x.shape[-1]
    return gh, gw, gh * gw

def capture_attention_forward(model, pil: Image.Image, report_text: str) -> Optional[TokenRegionCache]:
    try:
        dev, dtype = model.device, model.dtype

        # detect spatial grid
        gh, gw, P = _detect_grid_from_conv(model, pil)

        # grayscale image tensor (1ch)
        images = _preprocess_gray_1ch(pil, dev, dtype)

        # build expanded text with <image>
        prompt   = _build_prompt(model.tokenizer)
        full_txt = prompt + " " + report_text.strip() + " " + model.tokenizer.eos_token
        input_ids = tokenizer_image_token(full_txt, model.tokenizer, -200, return_tensors="pt").unsqueeze(0).to(dev)
        ids_list  = input_ids[0].tolist()

        # locate placeholder (unexpanded)
        img_placeholder_pos = ids_list.index(-200)
        img_start, img_end  = img_placeholder_pos, img_placeholder_pos + P

        # locate report start in expanded sequence
        prompt_ids   = tokenizer_image_token(prompt, model.tokenizer, -200)
        report_start = (len(prompt_ids) - 1) + P
        report_token_ids = ids_list[len(prompt_ids):]

        print(f" Attention capture: seq={len(ids_list)}, img=[{img_start}:{img_end}), P={P} ({gh}x{gw}), report_start={report_start}")

        # register hooks on last layers
        nL = len(model.llama.layers)
        cap_start = max(0, nL - CAPTURE_LAST_LAYERS)
        per_img, per_non = [], []
        hooks = []
        original_fwds = {}

        def _wrap(fwd):
            def inner(*a, **kw):
                kw['output_attentions'] = False
                r = fwd(*a, **kw)
                if isinstance(r, tuple) and len(r) < 2:
                    r = r + (None,)
                return r
            return inner

        for i in range(cap_start):
            layer = model.llama.layers[i]
            original_fwds[i] = layer.forward
            layer.forward = _wrap(layer.forward)

        def make_hook(i_layer):
            def hook_fn(module, inp, out):
                if not (isinstance(out, tuple) and out[1] is not None):
                    return
                att = out[1]  # (B,H,Q,K)
                B,Hh,Q,K = att.shape
                if B < 1 or K < img_end: return
                img_slice = att[0, :, :, img_start:img_end]             # (Hh,Q,P)
                left  = att[0, :, :, :img_start]
                right = att[0, :, :, img_end:]
                if left.numel() + right.numel() > 0:
                    non_mu = torch.cat([left, right], dim=-1).mean(dim=-1)  # (Hh,Q)
                else:
                    non_mu = torch.zeros((Hh, Q), dtype=att.dtype, device=att.device)
                per_img.append(img_slice.mean(dim=0).detach().cpu().float())  # (Q,P)
                per_non.append(non_mu.mean(dim=0).detach().cpu().float())     # (Q,)
            return hook_fn

        for i in range(cap_start, nL):
            hooks.append(model.llama.layers[i].self_attn.register_forward_hook(make_hook(i)))

        with torch.no_grad():
            _ = model.forward(
                input_ids=input_ids,
                images=images,
                output_attentions=True,
                return_dict=True,
                use_cache=False,
            )

        for h in hooks: h.remove()
        for i, orig in original_fwds.items(): model.llama.layers[i].forward = orig

        if not per_img:
            print(" WARNING: no attentions captured.")
            return None

        print(f" Captured {len(per_img)} layers. img_cols shape={tuple(per_img[0].shape)}")
        return TokenRegionCache(
            report=report_text,
            per_layer_img_cols=per_img,
            per_layer_nonimg_mu=per_non,
            num_image_tokens=P,
            grid_h=gh, grid_w=gw,
            report_start=report_start,
            report_token_ids=report_token_ids
        )
    except Exception as e:
        print(" Attention capture FAILED:", e)
        import traceback; traceback.print_exc()
        return None


# =========================
# Token matching (strict)
# =========================
def _find_positions_for_label(model, cache: TokenRegionCache, label: str) -> List[int]:
    ids, rs = cache.report_token_ids, cache.report_start

    def _search(needle_ids: List[int]) -> List[int]:
        pos=[]; n=len(needle_ids)
        for i in range(len(ids)-n+1):
            if ids[i:i+n]==needle_ids:
                pos.extend(range(i,i+n))
        return pos

    # exact label
    matched = _search(model.tokenizer.encode(label, add_special_tokens=False))

    # curated variations (whole word)
    if not matched:
        for var in LABEL_VARIATIONS.get(label, []):
            if re.search(rf"\b{re.escape(var)}\b", cache.report, re.IGNORECASE):
                pos = _search(model.tokenizer.encode(var, add_special_tokens=False))
                if pos:
                    matched = pos
                    break

    if not matched:
        return []

    # expand ±window
    if TOKEN_WINDOW > 0:
        expanded=set()
        for p in matched:
            for d in range(-TOKEN_WINDOW, TOKEN_WINDOW+1):
                q=p+d
                if 0<=q<len(ids): expanded.add(q)
        matched=sorted(expanded)

    return [rs + p for p in matched]


# =========================
# Heatmap computation
# =========================
def _apply_topk_sparsify(row: torch.Tensor, frac: float) -> torch.Tensor:
    """Keep top-k fraction; zero the rest; renormalize."""
    P = row.numel()
    k = max(1, int(P * frac))
    if k >= P: return row / (row.sum() + 1e-9)
    vals, idx = torch.topk(row, k, dim=0)
    out = torch.zeros_like(row)
    out[idx] = vals
    s = out.sum()
    return out / (s + 1e-9)

def compute_token_region_attention(model, cache: TokenRegionCache, label: str, H: int, W: int) -> Optional[np.ndarray]:
    pos_abs = _find_positions_for_label(model, cache, label)
    if not pos_abs:
        print(f" [token_region] SKIP: no tokens matched for '{label}'")
        return None
    print(f" [diag] {label}: positions(n={len(pos_abs)}) -> {pos_abs[:20]}{'...' if len(pos_abs)>20 else ''}")

    P, gh, gw = cache.num_image_tokens, cache.grid_h, cache.grid_w
    uniform_prior = torch.full((P,), 1.0 / P, dtype=torch.float32)

    accum = torch.zeros(P, dtype=torch.float32)
    mass_accum = 0.0
    used_rows = 0

    # last-K layers only
    sel_layers = cache.per_layer_img_cols[-AGGREGATE_LAST_K:] if AGGREGATE_LAST_K>0 else cache.per_layer_img_cols

    for img_cols in sel_layers:
        # img_cols: (Q,P); image mass per query row
        img_mass = img_cols.sum(dim=1)   # (Q,)

        for pos in pos_abs:
            if pos >= img_cols.shape[0]:
                continue

            m = float(img_mass[pos].item())
            if m < MASS_THRESH:
                continue   # this query didn't look at the image enough

            row = img_cols[pos]  # (P,)

            # Temperature-softmax across image tokens
            dist = F.softmax(row / max(TEMP_SOFTMAX, 1e-6), dim=0)   # (P,)

            # Top-k sparsify (forces locality), then (optional) gentle gamma
            dist = _apply_topk_sparsify(dist, TOPK_FRACTION)
            if ATTN_GAMMA and ATTN_GAMMA > 1.0:
                dist = dist.pow(ATTN_GAMMA)
                dist = dist / (dist.sum() + 1e-9)

            # Light contrast against uniform prior to remove flat background
            dist = torch.clamp(dist - PRIOR_ALPHA * uniform_prior, min=0.0)
            s = dist.sum()
            if s > 0:
                dist = dist / s

            accum += m * dist
            mass_accum += m
            used_rows += 1

    if used_rows == 0 or mass_accum <= 0:
        print(f" [token_region] No valid (image-focused) queries for '{label}'")
        return None

    cam = (accum / mass_accum).numpy()
    # normalize to [0,1]
    cam = cam - cam.min()
    if cam.max() > 0: cam = cam / cam.max()

    print(f" [token_region] {label}: used_rows={used_rows}, nonzero={(cam>0).sum()}/{len(cam)}, range=({cam.min():.6f},{cam.max():.6f})")
    return _vec_to_heatmap(cam, gh, gw, H, W)

def _vec_to_heatmap(vec: np.ndarray, gh: int, gw: int, H: int, W: int) -> np.ndarray:
    m = vec.reshape(gh, gw)
    t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).float()
    return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0,0].numpy()


# =========================
# Visualization
# =========================
def _apply_cxr_mask(h: np.ndarray) -> np.ndarray:
    H,W=h.shape
    m=np.ones((H,W),np.float32)
    py=int(0.06*H); px=int(0.06*W)
    m[:py,:]=0; m[-py:,:]=0; m[:, :px]=0; m[:,-px:]=0
    return h*m

def save_heatmap(pil: Image.Image, hm: np.ndarray, out: Path, alpha: float = ALPHA_BLEND):
    hm=_apply_cxr_mask(hm)
    lo,hi=np.percentile(hm,[PERCENT_LOW,PERCENT_HIGH])
    if hi<=lo: hi=lo+1e-6
    hm=np.clip((hm-lo)/(hi-lo),0,1).astype(np.float32)

    if USE_BLUR:
        try:
            import cv2
            hm=cv2.GaussianBlur(hm,(0,0),0.7)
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
def process_image(model, pil: Image.Image, img_path: Path, out_dir: Path, gt_report: str = "") -> int:
    if out_dir.exists(): shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    W,H = pil.size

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

    findings = extract_findings(report)
    labels = [f[0] for f in findings]
    if not findings or (len(labels)==1 and labels[0]=="no finding"):
        print(" No actionable findings.")
        _write_summary(out_dir, img_path, report, labels, gt_report, [], 0)
        return 0

    print(" [token_region] Capturing attention ...")
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    cache = capture_attention_forward(model, pil, report)

    saved=0
    for fi,(label,_,_) in enumerate(findings, start=1):
        print(f" {fi}. {label}")
        safe = label.lower().replace(" ","_").replace("/","_")[:48]
        if cache and cache.per_layer_img_cols:
            hm = compute_token_region_attention(model, cache, label, H, W)
            if hm is not None:
                save_heatmap(pil, hm, out_dir/f"f{fi:02d}_{safe}.png")
                saved += 1
                print("  -> saved")
            else:
                print("  -> failed")
        else:
            print("  -> no cache")

    if torch.cuda.is_available(): torch.cuda.empty_cache()
    _write_summary(out_dir, img_path, report, labels, gt_report, [], saved)
    return saved

def _write_summary(out_dir: Path, img_path: Path, report: str, labels: List[str], gt_report: str, gt_list: List[str], n: int):
    (out_dir/"summary.json").write_text(json.dumps({
        "image": img_path.name,
        "report": report,
        "findings": labels,
        "gt_report": gt_report or None,
        "gt_findings": gt_list or None,
        "xai_methods": ["token_region_attn"],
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
        model.llama.config._attn_implementation = "eager"
    if not getattr(model.tokenizer, "chat_template", None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE

    print("Model loaded.")
    assert IMG_DIR.exists(), f"Missing {IMG_DIR}"
    assert JSONL.exists(), f"Missing {JSONL}"

    data = read_jsonl(JSONL)
    if LIMIT is not None: data = data[:LIMIT]

    total=0
    for i,row in enumerate(data, start=1):
        img_name = row.get("image") or (row.get("images",[None])[0] if row.get("images") else None)
        if not img_name: continue
        img_path = (IMG_DIR / img_name).resolve()
        if not img_path.exists(): print(f"[{i}] SKIP {img_path}"); continue

        pil = load_image(img_path)
        out_dir = OUT_ROOT / get_image_id(img_path)
        print(f"[{i}] {img_path.name}")
        gt = _extract_gt_report(row)

        n = process_image(model, pil, img_path, out_dir, gt_report=gt)
        total += n
        print(f" -> {n} heatmaps\n")
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print("Done. Total:", total)

if __name__=="__main__":
    main()