"""
customvlm.py
============

Zero-training-VLM with a *single* trainable component: a small projector that
maps 3D-CT patch tokens into the LLM's embedding space. Both the vision tower
and the LLM are loaded pretrained and kept frozen.

    CT volume (1, 1, 240, 480, 480)              -- HU clipped, /1000
       |
       v
    CT-CLIP CTViT visual encoder (frozen)        -- ibrahimethemhamamci/CT-CLIP
       => patch tokens   (B, 24, 24, 24, 512)    = 13824 tokens
       |
       v
    PoolingProjector (TRAINABLE)                  -- 3D-conv stride-2 pool
       => projected      (B, 1728, d_llm)        grid (12, 12, 12)
       |
       v   concat with text-prompt embeddings
       |
    Qwen2.5-3B-Instruct (frozen)                 -- Qwen/Qwen2.5-3B-Instruct
       => generated radiology report tokens

Faithful XAI = LLM cross-attention from each generated token back to the
visual-token positions [vis_start, vis_end), reshaped to (12, 12, 12) and
upsampled to volume resolution. Because the LLM has no other path to image
content (frozen, text-only), every visual claim must flow through these
visual tokens, so the attention attribution is mechanistically faithful.

Usage
-----
Generate reports on the val split (random-init projector if no ckpt):
    python customvlm.py --split val --max_samples 5

With a trained projector:
    python customvlm.py --split val --projector_ckpt projector.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Reuse dataset / IO helpers from the m3dlamed experiments.
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_M3D_DIR = _THIS_DIR.parent / "m3dlamed"

_spec = importlib.util.spec_from_file_location("threedvlm", str(_M3D_DIR / "m3dlamed.py"))
threedvlm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(threedvlm)

load_ct_volume               = threedvlm.load_ct_volume
load_ground_truth_reports    = threedvlm.load_ground_truth_reports
get_report_key               = threedvlm.get_report_key
DATASET_JSON                 = threedvlm.DATASET_JSON

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
QWEN_REPO        = "Qwen/Qwen2.5-3B-Instruct"
CTCLIP_CKPT      = _THIS_DIR / "checkpoints/CT-RATE/models/CT-CLIP-Related/CT-CLIP_v2.pt"
OUTPUT_ROOT      = _THIS_DIR / "outputs"

# CT-CLIP v2 config (matches scripts/run_zero_shot.py)
CT_INPUT_DEPTH    = 240
CT_INPUT_HW       = 480
CT_PATCH_HW       = 20
CT_PATCH_TEMPORAL = 10
CT_DIM_VISUAL     = 512
VIT_GRID = (CT_INPUT_DEPTH // CT_PATCH_TEMPORAL,
            CT_INPUT_HW    // CT_PATCH_HW,
            CT_INPUT_HW    // CT_PATCH_HW)                  # (24, 24, 24) = 13824

POOL_GRID = (VIT_GRID[0] // 2, VIT_GRID[1] // 2, VIT_GRID[2] // 2)  # (12, 12, 12) = 1728

SYSTEM_PROMPT = (
    "You are an expert thoracic radiologist. You are shown a chest CT volume "
    "via visual tokens. Write a concise, structured radiology report "
    "describing the findings and impressions."
)
USER_PROMPT = "Please describe the findings in this chest CT volume."


# ===========================================================================
# CT-CLIP vision tower
# ===========================================================================
def _build_ctvit() -> nn.Module:
    from transformer_maskgit import CTViT  # type: ignore[import-not-found]
    vit = CTViT(
        dim=CT_DIM_VISUAL,
        codebook_size=8192,
        image_size=CT_INPUT_HW,
        patch_size=CT_PATCH_HW,
        temporal_patch_size=CT_PATCH_TEMPORAL,
        spatial_depth=4,
        temporal_depth=4,
        dim_head=32,
        heads=8,
    )
    if not CTCLIP_CKPT.exists():
        raise FileNotFoundError(
            f"CT-CLIP weights not found at {CTCLIP_CKPT}. "
            "Run: hf download ibrahimhamamci/CT-RATE --repo-type dataset "
            "--include 'models/CT-CLIP-Related/CT-CLIP_v2.pt' "
            "--local-dir checkpoints/CT-RATE"
        )
    sd = torch.load(str(CTCLIP_CKPT), map_location="cpu", weights_only=False)
    vt_sd = {k[len("visual_transformer."):]: v
             for k, v in sd.items() if k.startswith("visual_transformer.")}
    missing, unexpected = vit.load_state_dict(vt_sd, strict=False)
    print(f"  [CTViT] loaded {len(vt_sd)} keys; missing={len(missing)} unexpected={len(unexpected)}")
    return vit


class CTCLIPVisionTower(nn.Module):
    """Wraps CTViT to expose patch tokens (B, T', H', W', D). Frozen, fp32, cuda.

    NOTE: CTViT internally calls `.float()` on relative-position biases, which
    conflicts with bf16 weights. We therefore keep the vision tower in fp32.
    Memory cost: ~700 MB activations + 350 MB weights at default config.
    """

    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.float32):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        print(f"  [CTCLIPVisionTower] building CTViT and loading {CTCLIP_CKPT.name} ...")
        self.vit = _build_ctvit().to(self.device, dtype=self.dtype).eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.embed_dim = CT_DIM_VISUAL
        self.grid = VIT_GRID

    @torch.no_grad()
    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """volume: (B, 1, D, H, W) with D=240, H=W=480, values ~ HU/1000."""
        volume = volume.to(self.device, dtype=self.dtype)
        return self.vit(volume, return_encoded_tokens=True)


# ===========================================================================
# CT-CLIP preprocessing (mirrors scripts/data_inference_nii.py)
# ===========================================================================
def preprocess_volume_for_ctclip(
    volume: np.ndarray,
    spacing_zxy: Optional[Tuple[float, float, float]] = None,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
) -> torch.Tensor:
    """
    Mirrors CT-CLIP inference preprocessing.
      volume: numpy (H, W, D) raw CT (NIfTI default).
    Returns torch (1, 1, 240, 480, 480) on CPU, float32.
    """
    img = volume.astype(np.float32)
    img = rescale_slope * img + rescale_intercept
    img = np.clip(img, -1000.0, 1000.0)

    if spacing_zxy is not None:
        z_sp, xy_sp_h, xy_sp_w = spacing_zxy
        t = torch.from_numpy(np.transpose(img, (2, 0, 1)))[None, None]
        D, H, W = t.shape[-3:]
        new_D = max(1, int(round(D * z_sp / 1.5)))
        new_H = max(1, int(round(H * xy_sp_h / 0.75)))
        new_W = max(1, int(round(W * xy_sp_w / 0.75)))
        t = F.interpolate(t, size=(new_D, new_H, new_W),
                          mode="trilinear", align_corners=False)
        img = np.transpose(t[0, 0].numpy(), (1, 2, 0))

    target = (480, 480, 240)
    h, w, d = img.shape
    th, tw, td = target
    h_s = max((h - th) // 2, 0); h_e = min(h_s + th, h)
    w_s = max((w - tw) // 2, 0); w_e = min(w_s + tw, w)
    d_s = max((d - td) // 2, 0); d_e = min(d_s + td, d)
    img = img[h_s:h_e, w_s:w_e, d_s:d_e]
    pad_h_b = (th - img.shape[0]) // 2; pad_h_a = th - img.shape[0] - pad_h_b
    pad_w_b = (tw - img.shape[1]) // 2; pad_w_a = tw - img.shape[1] - pad_w_b
    pad_d_b = (td - img.shape[2]) // 2; pad_d_a = td - img.shape[2] - pad_d_b
    img = np.pad(img,
                 ((pad_h_b, pad_h_a), (pad_w_b, pad_w_a), (pad_d_b, pad_d_a)),
                 mode="constant", constant_values=-1000.0)

    img = img / 1000.0
    t = torch.from_numpy(np.transpose(img, (2, 0, 1)))[None, None].contiguous().float()
    return t


# ===========================================================================
# Trainable projector
# ===========================================================================
class PoolingProjector(nn.Module):
    """CTViT tokens (B, T, H, W, d_in) -> (B, N_pool, d_out) via stride-2 3D conv."""

    def __init__(self, d_in: int, d_out: int, d_hidden: Optional[int] = None,
                 pool_kernel: int = 2, pool_stride: int = 2):
        super().__init__()
        d_hidden = d_hidden or d_out
        self.pool = nn.Conv3d(d_in, d_hidden, kernel_size=pool_kernel,
                              stride=pool_stride, padding=0, bias=True)
        self.act = nn.GELU()
        self.proj = nn.Conv3d(d_hidden, d_out, kernel_size=1, bias=False)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        x = tokens.permute(0, 4, 1, 2, 3).contiguous()                   # (B, d_in, T, H, W)
        x = self.pool(x)
        x = self.act(x)
        x = self.proj(x)                                                 # (B, d_out, T', H', W')
        Tp, Hp, Wp = x.shape[2:]
        x = x.flatten(2).transpose(1, 2).contiguous()                    # (B, N, d_out)
        return x, (Tp, Hp, Wp)


# ===========================================================================
# The full VLM
# ===========================================================================
@dataclass
class GenerationOutput:
    text: str
    visual_token_range: Tuple[int, int]
    grid: Tuple[int, int, int]
    cross_attn_per_step: Optional[torch.Tensor]
    generated_token_ids: List[int]


class CustomVLM(nn.Module):
    def __init__(self,
                 vit_device: str = "cuda",
                 llm_device: str = "cuda",
                 projector_ckpt: Optional[str] = None,
                 load_llm: bool = True):
        super().__init__()
        print(f"[CustomVLM] Loading CT-CLIP vision tower on {vit_device} ...")
        self.vit = CTCLIPVisionTower(device=vit_device, dtype=torch.float32)
        print(f"[CustomVLM]   vit_grid={self.vit.grid}  d_vit={self.vit.embed_dim}")

        if load_llm:
            print(f"[CustomVLM] Loading Qwen2.5-3B-Instruct on {llm_device} ...")
            self.tokenizer = AutoTokenizer.from_pretrained(QWEN_REPO, trust_remote_code=True)
            self.llm = AutoModelForCausalLM.from_pretrained(
                QWEN_REPO,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                trust_remote_code=True,
            ).to(llm_device).eval()
            for p in self.llm.parameters():
                p.requires_grad_(False)
            self.llm_device = torch.device(llm_device)
            self.d_llm = int(self.llm.config.hidden_size)
            print(f"[CustomVLM]   d_llm={self.d_llm}")
        else:
            from transformers import AutoConfig
            self.tokenizer = AutoTokenizer.from_pretrained(QWEN_REPO, trust_remote_code=True)
            self.llm = None
            self.llm_device = torch.device(llm_device)
            cfg = AutoConfig.from_pretrained(QWEN_REPO, trust_remote_code=True)
            self.d_llm = int(cfg.hidden_size)

        print(f"[CustomVLM] PoolingProjector  d_vit={self.vit.embed_dim} -> d_llm={self.d_llm}")
        self.projector = PoolingProjector(self.vit.embed_dim, self.d_llm).to(
            self.llm_device, dtype=torch.bfloat16
        )
        if projector_ckpt is not None:
            sd = torch.load(projector_ckpt, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            sd = {k.replace("projector.", "", 1): v for k, v in sd.items()}
            missing, unexpected = self.projector.load_state_dict(sd, strict=False)
            print(f"[CustomVLM]   loaded projector ckpt: missing={missing}  unexpected={unexpected}")
        else:
            print("[CustomVLM]   WARNING: projector is RANDOMLY INITIALIZED.")
            print("              Reports will be incoherent until you train it.")

    # ----------------------------------------------------------------------
    def _build_prompt_segments(self) -> Tuple[torch.Tensor, torch.Tensor]:
        prefix_text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n"
        )
        suffix_text = (
            f"\n{USER_PROMPT}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        prefix_ids = self.tokenizer(prefix_text, return_tensors="pt",
                                    add_special_tokens=False).input_ids[0]
        suffix_ids = self.tokenizer(suffix_text, return_tensors="pt",
                                    add_special_tokens=False).input_ids[0]
        return prefix_ids.to(self.llm_device), suffix_ids.to(self.llm_device)

    def _embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.llm.get_input_embeddings()(ids)

    def encode_volume(self, volume_npy: np.ndarray,
                      spacing_zxy: Optional[Tuple[float, float, float]] = None
                      ) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        if volume_npy.ndim == 3:
            vol_t = preprocess_volume_for_ctclip(volume_npy, spacing_zxy=spacing_zxy)
        elif volume_npy.ndim == 5:
            vol_t = torch.from_numpy(volume_npy).float()
        else:
            raise ValueError(f"unexpected volume shape {volume_npy.shape}")
        with torch.no_grad():
            patches = self.vit(vol_t)                                    # (1, T, H, W, d_vit)
        patches = patches.to(self.llm_device, dtype=torch.bfloat16)
        proj, pool_grid = self.projector(patches)                        # (1, N, d_llm)
        return proj, pool_grid

    @torch.no_grad()
    def generate_report(
        self,
        volume_npy: np.ndarray,
        spacing_zxy: Optional[Tuple[float, float, float]] = None,
        max_new_tokens: int = 350,
        temperature: float = 0.0,
        return_attention: bool = True,
    ) -> GenerationOutput:
        assert self.llm is not None, "LLM not loaded -- pass load_llm=True"
        visual_emb, pool_grid = self.encode_volume(volume_npy, spacing_zxy)
        prefix_ids, suffix_ids = self._build_prompt_segments()
        prefix_emb = self._embed_ids(prefix_ids).unsqueeze(0)
        suffix_emb = self._embed_ids(suffix_ids).unsqueeze(0)

        inputs_embeds = torch.cat([prefix_emb, visual_emb, suffix_emb], dim=1)
        attn_mask = torch.ones(inputs_embeds.shape[:2], device=self.llm_device,
                               dtype=torch.long)
        vis_start = int(prefix_emb.shape[1])
        vis_end   = vis_start + int(visual_emb.shape[1])

        do_sample = temperature > 0.0
        out = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            pad_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_attentions=return_attention,
        )

        gen_ids = out.sequences[0].tolist()
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        cross_attn = None
        if return_attention and getattr(out, "attentions", None):
            cross_attn = _extract_visual_attention(out.attentions, vis_start, vis_end)

        return GenerationOutput(
            text=text.strip(),
            visual_token_range=(vis_start, vis_end),
            grid=pool_grid,
            cross_attn_per_step=cross_attn,
            generated_token_ids=gen_ids,
        )


# ===========================================================================
# Cross-attention extraction (faithful XAI)
# ===========================================================================
def _extract_visual_attention(
    attentions_per_step: Tuple[Tuple[torch.Tensor, ...], ...],
    vis_start: int,
    vis_end: int,
) -> torch.Tensor:
    rows: List[torch.Tensor] = []
    for t, layer_attns in enumerate(attentions_per_step):
        if t == 0:
            continue
        per_layer = []
        for a in layer_attns:
            am = a.mean(dim=1).squeeze(0).squeeze(0)
            per_layer.append(am[vis_start:vis_end].float().cpu())
        rows.append(torch.stack(per_layer, dim=0).mean(dim=0))
    if not rows:
        return torch.zeros(0)
    return torch.stack(rows, dim=0)


def attention_to_heatmap(
    cross_attn: torch.Tensor,
    grid: Tuple[int, int, int],
    token_mask: Optional[torch.Tensor] = None,
    out_shape: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    if cross_attn.numel() == 0:
        return np.zeros(out_shape or grid, dtype=np.float32)
    sel = cross_attn[token_mask] if token_mask is not None else cross_attn
    if sel.numel() == 0:
        sel = cross_attn
    h = sel.mean(dim=0).reshape(grid).numpy().astype(np.float32)
    if out_shape is not None and out_shape != grid:
        t = torch.from_numpy(h)[None, None]
        t = F.interpolate(t, size=out_shape, mode="trilinear", align_corners=False)
        h = t[0, 0].numpy()
    h_min, h_max = float(h.min()), float(h.max())
    if h_max > h_min:
        h = (h - h_min) / (h_max - h_min)
    return h


# ===========================================================================
# CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max_samples", type=int, default=5)
    ap.add_argument("--ct_volumes_dir", default=None)
    ap.add_argument("--projector_ckpt", default=None)
    ap.add_argument("--vit_device", default="cuda:0")
    ap.add_argument("--llm_device", default="cuda:0")
    ap.add_argument("--max_new_tokens", type=int, default=350)
    ap.add_argument("--no_xai", action="store_true")
    ap.add_argument("--out_dir", default=str(OUTPUT_ROOT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / args.split
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    (out_dir / "attn").mkdir(parents=True, exist_ok=True)

    model = CustomVLM(
        vit_device=args.vit_device,
        llm_device=args.llm_device,
        projector_ckpt=args.projector_ckpt,
    )

    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    samples = dataset[args.split][: args.max_samples]
    print(f"[customvlm] processing {len(samples)} samples from split={args.split}")

    try:
        gt_reports = load_ground_truth_reports()
    except Exception:
        gt_reports = {}

    records = []
    for i, s in enumerate(samples):
        name = s["name"] if isinstance(s, dict) else s
        print(f"\n[{i+1}/{len(samples)}] {name}")
        try:
            vol_hwd = load_ct_volume(name, ct_volumes_dir=args.ct_volumes_dir)
        except Exception as e:
            print(f"  load failed: {e}")
            continue
        out = model.generate_report(
            vol_hwd,
            max_new_tokens=args.max_new_tokens,
            return_attention=not args.no_xai,
        )

        (out_dir / "reports" / f"{Path(name).stem}.txt").write_text(out.text)
        if out.cross_attn_per_step is not None and out.cross_attn_per_step.numel() > 0:
            heatmap = attention_to_heatmap(out.cross_attn_per_step, out.grid)
            np.save(out_dir / "attn" / f"{Path(name).stem}.npy", heatmap)
            torch.save(out.cross_attn_per_step,
                       out_dir / "attn" / f"{Path(name).stem}__cross_attn.pt")

        rec = {"volume": name, "report": out.text,
               "gt_report_key": get_report_key(name)}
        rep_key = get_report_key(name)
        if rep_key in gt_reports:
            rec["gt_report"] = gt_reports[rep_key]
        records.append(rec)

        print(f"  report: {out.text[:200]}{'...' if len(out.text) > 200 else ''}")
        with open(out_dir / "records.json", "w") as f:
            json.dump(records, f, indent=2)

    print(f"\n[customvlm] done. outputs at: {out_dir}")


if __name__ == "__main__":
    main()
