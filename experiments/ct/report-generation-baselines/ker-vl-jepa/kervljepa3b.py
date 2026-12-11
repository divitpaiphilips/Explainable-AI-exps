"""
Ker-VLJEPA-3B Report Generation Pipeline
=========================================
End-to-end: Raw NIfTI CT volume → LeJEPA slice embeddings → Radiology report

Uses:
- ReXGroundingCT dataset (rajpurkarlab/ReXGroundingCT) for ground-truth reports
- CT-RATE dataset (ibrahimhamamci/CT-RATE) for the actual CT volumes
- Guided-Chest-CT-LeJEPA backbone for per-slice feature extraction
- Ker-VLJEPA-3B for report generation

Conda env: 3dxai
"""

import os
import sys
import json
import math
import argparse
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
from tqdm import tqdm
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download, snapshot_download

# ============================================================================
# Paths
# ============================================================================
DATASET_DIR = Path("local/chestctdataset")
DATASET_JSON = DATASET_DIR / "dataset.json"
REPORTS_JSON = DATASET_DIR / "reports_dataset.json"
OUTPUT_DIR = Path("local/3dxai/kervljepa3b/generated_reports")

# HuggingFace repos
LEJEPA_REPO = "IBI-CAAI/Guided-Chest-CT-LeJEPA"
KERVLJEPA_REPO = "IBI-CAAI/Ker-VLJEPA-3B"
LLAMA_REPO = "unsloth/Llama-3.2-3B"  # ungated mirror of meta-llama/Llama-3.2-3B
CTRATE_REPO = "ibrahimhamamci/CT-RATE"

# ============================================================================
# CT Preprocessing (must match LeJEPA training exactly)
# ============================================================================
# Calculated from the 0.5% and 99.5% foreground pixel intensities of CT-RATE
CLIP_MIN = -997.0
CLIP_MAX = 888.0
MEAN_HU = -142.39
STD_HU = 360.97
RANGE_HU = CLIP_MAX - CLIP_MIN
NORM_MEAN = (MEAN_HU - CLIP_MIN) / RANGE_HU
NORM_STD = STD_HU / RANGE_HU
PATCH_SIZE = 14


def preprocess_ct_slice(slice_2d: np.ndarray) -> torch.Tensor:
    """
    Preprocess a single CT slice from Hounsfield Units to match LeJEPA training.
    
    Steps:
      1. Clamp HU to [-997, 888]
      2. Map to [0, 1]
      3. Z-score normalize
      4. Pad/resize to patch-aligned dimensions (multiple of 14)
    
    Args:
        slice_2d: (H, W) numpy array in Hounsfield Units
    Returns:
        (1, 1, H', W') tensor ready for the ViT backbone
    """
    t = torch.from_numpy(slice_2d.astype(np.float32))
    # Clamp and map to [0, 1]
    t = torch.clamp(t, CLIP_MIN, CLIP_MAX)
    t = (t - CLIP_MIN) / RANGE_HU
    # Z-score
    t = (t - NORM_MEAN) / NORM_STD
    # Align to patch size 14
    H, W = t.shape
    tH = (H // PATCH_SIZE) * PATCH_SIZE
    tW = (W // PATCH_SIZE) * PATCH_SIZE
    if tH != H or tW != W:
        t = t.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        t = F.interpolate(t, size=(tH, tW), mode="nearest")
        t = t.squeeze(0)  # (1,tH,tW)
    else:
        t = t.unsqueeze(0)  # (1,H,W)
    return t.unsqueeze(0)  # (1,1,H',W')


# ============================================================================
# LeJEPA Backbone — per-slice feature extraction
# ============================================================================
def load_lejepa_backbone(device: str = "cuda") -> nn.Module:
    """Load the Guided-Chest-CT-LeJEPA ViT-Large backbone from HuggingFace."""
    import timm

    print("[1/3] Loading Guided-Chest-CT-LeJEPA backbone...")
    model = timm.create_model(
        "vit_large_patch14_dinov2",
        pretrained=False,
        num_classes=0,
        in_chans=1,
        img_size=518,
        dynamic_img_size=True,
    )
    weights_path = hf_hub_download(LEJEPA_REPO, "model.safetensors")
    state_dict = load_file(weights_path)
    model.load_state_dict(state_dict, strict=False)
    model.eval().to(device)
    print(f"  LeJEPA backbone loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)")
    return model


@torch.no_grad()
def extract_slice_embeddings(
    backbone: nn.Module,
    volume: np.ndarray,
    device: str = "cuda",
    batch_size: int = 8,
) -> torch.Tensor:
    """
    Extract 1024-d embeddings for each slice of a CT volume.
    
    Args:
        backbone: Loaded LeJEPA ViT-Large
        volume: (H, W, D) numpy array in Hounsfield Units
        device: cuda device
        batch_size: slices per forward pass
    Returns:
        (1, num_slices, 1024) tensor of slice embeddings
    """
    num_slices = volume.shape[2]
    all_embeddings = []

    for start in range(0, num_slices, batch_size):
        end = min(start + batch_size, num_slices)
        batch_tensors = []
        for i in range(start, end):
            t = preprocess_ct_slice(volume[:, :, i])  # (1,1,H',W')
            batch_tensors.append(t)

        batch = torch.cat(batch_tensors, dim=0).to(device)  # (B,1,H',W')
        emb = backbone(batch)  # (B, 1024)
        all_embeddings.append(emb.cpu())

    embeddings = torch.cat(all_embeddings, dim=0)  # (num_slices, 1024)
    return embeddings.unsqueeze(0)  # (1, num_slices, 1024)


# ============================================================================
# Ker-VLJEPA-3B Model Components (from IBI-CAAI/Ker-VLJEPA-3B/model.py)
# ============================================================================

class ZonedCrossAttention(nn.Module):
    """Z-Zoned cross-attention: each zone's queries attend only to their spatial slice range."""

    def __init__(self, slice_dim=1024, hidden_dim=1024, num_zones=32,
                 tokens_per_zone=1, num_heads=16, dropout=0.1):
        super().__init__()
        self.num_zones = num_zones
        self.tokens_per_zone = tokens_per_zone
        self.num_regions = num_zones * tokens_per_zone
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim

        self.zone_queries = nn.Parameter(torch.zeros(num_zones, tokens_per_zone, hidden_dim))
        self.zone_embed = nn.Embedding(num_zones, hidden_dim)
        self.slice_proj = nn.Linear(slice_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=dropout)
        self.output_proj = nn.Linear(hidden_dim, slice_dim)
        self.fallback_pos_embed = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        self.register_buffer("div_term", div_term)

    def _add_z_pos(self, x_proj, mask):
        B, S, D = x_proj.shape
        device, dtype = x_proj.device, x_proj.dtype
        z_positions = torch.zeros(B, S, device=device)
        for b in range(B):
            n = min(int(mask[b].sum().item()), S) if mask is not None else S
            pos = torch.arange(n, device=device, dtype=torch.float) * 2.5 / 600.0 * 100.0
            z_positions[b, :n] = pos
        pos = z_positions.unsqueeze(-1)
        pe = torch.zeros(B, S, D, device=device, dtype=dtype)
        pe[:, :, 0::2] = torch.sin(pos * self.div_term)
        pe[:, :, 1::2] = torch.cos(pos * self.div_term)
        if mask is not None:
            pe = pe * mask.unsqueeze(-1)
        return x_proj + pe

    def forward(self, x, mask=None, metadata=None):
        B, S, _ = x.shape
        x_proj = self.slice_proj(x)
        if mask is not None:
            x_proj = self._add_z_pos(x_proj, mask)
        else:
            x_proj = x_proj + self.fallback_pos_embed

        queries = self.zone_queries.reshape(self.num_regions, self.hidden_dim)
        zone_ids = torch.arange(self.num_zones, device=x.device)
        zone_emb = self.zone_embed(zone_ids).unsqueeze(1).expand(-1, self.tokens_per_zone, -1)
        queries = (queries + zone_emb.reshape(self.num_regions, self.hidden_dim)).unsqueeze(0).expand(B, -1, -1)

        zone_mask = torch.ones(B, self.num_regions, S, device=x.device, dtype=torch.bool)
        for b in range(B):
            n = min(int(mask[b].sum().item()), S) if mask is not None else S
            zone_size = n / self.num_zones
            for z in range(self.num_zones):
                s = int(round(z * zone_size))
                e = min(max(int(round((z + 1) * zone_size)), s + 1), n)
                q_s = z * self.tokens_per_zone
                q_e = (z + 1) * self.tokens_per_zone
                zone_mask[b, q_s:q_e, s:e] = False
        zone_mask = zone_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        zone_mask = zone_mask.reshape(B * self.num_heads, self.num_regions, S)

        kpm = (mask == 0) if mask is not None else None
        region_hidden, attn_w = self.attention(
            queries, x_proj, x_proj, attn_mask=zone_mask, key_padding_mask=kpm, need_weights=True
        )
        return self.output_proj(region_hidden), attn_w


class VisualEncoder(nn.Module):
    """Compresses variable-length slice embeddings into fixed visual tokens in LLM space."""

    def __init__(self, slice_dim=1024, hidden_dim=1024, llm_dim=3072,
                 num_regions=32, num_zones=32, tokens_per_zone=1,
                 num_heads=16, dropout=0.1):
        super().__init__()
        self.region_query = ZonedCrossAttention(
            slice_dim, hidden_dim, num_zones, tokens_per_zone, num_heads, dropout
        )
        self.global_self_attn = nn.TransformerEncoderLayer(
            d_model=slice_dim, nhead=num_heads, batch_first=True,
            dropout=dropout, dim_feedforward=slice_dim * 4, activation="gelu",
        )
        self.jepa_predictor = nn.Sequential(
            nn.Dropout(0.0),
            nn.Linear(slice_dim, llm_dim),
            nn.LayerNorm(llm_dim),
            nn.Dropout(0.0),
        )
        self.register_buffer("_norm_scale", torch.tensor(1.0))

    def forward(self, slices, mask=None):
        regions, _ = self.region_query(slices, mask)
        regions = self.global_self_attn(regions)
        predicted = self.jepa_predictor(regions)
        return predicted * self._norm_scale


class GatedCrossAttentionLayer(nn.Module):
    """Flamingo-style cross-attention: text hidden states attend to visual tokens."""

    def __init__(self, hidden_dim=3072, num_heads=16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, text_hidden, visual_tokens):
        B, S, _ = text_hidden.shape
        dt = self.q_proj.weight.dtype
        text_hidden = text_hidden.to(dt)
        visual_tokens = visual_tokens.to(dt)
        q = self.q_proj(self.q_norm(text_hidden)).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(visual_tokens).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(visual_tokens).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, S, self.hidden_dim))


# ============================================================================
# Ker-VLJEPA-3B Main Model
# ============================================================================

INJECTION_LAYERS = [7, 14, 21]
NUM_REGIONS = 32
VISUAL_TOKEN = "<|visual_region|>"


class KerVLJEPA3B:
    """
    Ker-VLJEPA-3B inference wrapper.
    
    Downloads all components from HuggingFace on first use:
      - Llama 3.2 3B base LLM
      - LoRA adapters
      - Visual encoder weights
      - Cross-attention bridge components
    """

    def __init__(self, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        self.device = torch.device(device)

        # Download all weight files from HuggingFace
        print("[2/3] Downloading Ker-VLJEPA-3B weights...")
        weights_dir = Path(snapshot_download(KERVLJEPA_REPO))
        weights_path = weights_dir / "weights"

        # --- 1. Tokenizer ---
        print("  Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            LLAMA_REPO, trust_remote_code=True, padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_tokens([VISUAL_TOKEN], special_tokens=True)
        self.vis_token_id = self.tokenizer.convert_tokens_to_ids(VISUAL_TOKEN)

        # Load custom chat template
        tmpl_path = weights_path / "tokenizer" / "chat_template.jinja"
        if tmpl_path.exists():
            self.tokenizer.chat_template = tmpl_path.read_text()

        # --- 2. Llama 3.2 3B + LoRA ---
        print("  Loading Llama 3.2 3B + LoRA adapters...")
        self.llm = AutoModelForCausalLM.from_pretrained(
            LLAMA_REPO,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="sdpa",  # flash_attention_2 not installed, SDPA works
        )
        self.llm.resize_token_embeddings(len(self.tokenizer))

        lora_dir = weights_path / "lora_adapters"
        self.llm = PeftModel.from_pretrained(self.llm, str(lora_dir), is_trainable=False)
        self.llm.eval()

        llm_dim = self.llm.config.hidden_size  # 3072

        # --- 3. Visual encoder ---
        print("  Loading visual encoder...")
        self.visual_encoder = VisualEncoder(
            slice_dim=1024, hidden_dim=1024, llm_dim=llm_dim,
            num_regions=NUM_REGIONS, num_zones=32, tokens_per_zone=1,
            num_heads=16, dropout=0.0,
        )
        ve_state = load_file(str(weights_path / "visual_encoder.safetensors"))
        mapped = {}
        for k, v in ve_state.items():
            if k == "norm_calibrator.scale":
                self.visual_encoder._norm_scale = v.clone()
                continue
            if any(k.startswith(prefix) for prefix in [
                "norm_calibrator.", "region_classifier.",
                "slice_organ_classifier.", "output_ln."
            ]) or k == "_last_attention_weights":
                continue
            mapped[k] = v
        self.visual_encoder.load_state_dict(mapped, strict=False)
        self.visual_encoder = self.visual_encoder.to(self.device).to(torch.bfloat16)
        self.visual_encoder.eval()

        # --- 4. Bridge components ---
        print("  Loading cross-attention bridge...")
        bridge = load_file(str(weights_path / "bridge_components.safetensors"))

        self.text_embed_norm = bridge["text_embed_norm"].to(self.device)
        self.layernorm = nn.LayerNorm(llm_dim).to(self.device).to(torch.bfloat16)
        self.layernorm.weight.data.copy_(bridge["layernorm.weight"])
        self.layernorm.bias.data.copy_(bridge["layernorm.bias"])

        self.cross_attn_adapters = nn.ModuleDict()
        self.layer_projectors = nn.ModuleDict()
        for layer_idx in INJECTION_LAYERS:
            li = str(layer_idx)
            adapter = GatedCrossAttentionLayer(llm_dim, 16)
            adapter.q_proj.weight.data.copy_(bridge[f"cross_attn_adapters.{li}.q_proj.weight"])
            adapter.k_proj.weight.data.copy_(bridge[f"cross_attn_adapters.{li}.k_proj.weight"])
            adapter.v_proj.weight.data.copy_(bridge[f"cross_attn_adapters.{li}.v_proj.weight"])
            adapter.o_proj.weight.data.copy_(bridge[f"cross_attn_adapters.{li}.o_proj.weight"])
            adapter.q_norm.weight.data.copy_(bridge[f"cross_attn_adapters.{li}.q_norm.weight"])
            adapter.q_norm.bias.data.copy_(bridge[f"cross_attn_adapters.{li}.q_norm.bias"])
            self.cross_attn_adapters[li] = adapter.to(self.device).to(torch.bfloat16)

            proj = nn.Linear(llm_dim, llm_dim, bias=False)
            proj.weight.data.copy_(bridge[f"layer_projectors.{li}.weight"])
            self.layer_projectors[li] = proj.to(self.device).to(torch.bfloat16)

        print("[2/3] Ker-VLJEPA-3B loaded successfully.")

    def _get_llm_layers(self):
        model = self.llm
        for _ in range(10):
            if hasattr(model, "base_model"):
                model = model.base_model
            elif hasattr(model, "model"):
                model = model.model
            else:
                break
        return model.layers

    def _get_embed_layer(self):
        model = self.llm
        for _ in range(10):
            if hasattr(model, "get_input_embeddings"):
                emb = model.get_input_embeddings()
                if emb is not None:
                    return emb
            if hasattr(model, "base_model"):
                model = model.base_model
            elif hasattr(model, "model"):
                model = model.model
            else:
                break
        raise RuntimeError("Could not find embedding layer")

    def _normalize_visual(self, visual_embeds):
        norms = visual_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return visual_embeds / norms * self.text_embed_norm

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.strip()
        if not text:
            return text
        low = text.lower()
        first = low.find("findings:")
        if first >= 0:
            second = low.find("findings:", first + 10)
            if second > 0:
                text = text[:second].strip()
        for marker in ["\n\n\n", "User", "user", "assistant", "system"]:
            idx = text.find(marker)
            if idx > 20:
                text = text[:idx].strip()
        return text

    @torch.no_grad()
    def generate_report(
        self,
        slice_embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 384,
        temperature: float = 0.6,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        no_repeat_ngram_size: int = 4,
    ) -> str:
        """
        Generate a radiology report from pre-computed LeJEPA slice embeddings.

        Args:
            slice_embeddings: (1, num_slices, 1024)
            mask: (1, num_slices) binary mask, 1=valid 0=pad
        Returns:
            Generated report text
        """
        assert slice_embeddings.ndim == 3 and slice_embeddings.shape[0] == 1

        # 1. Visual forward → (1, 32, 3072) tokens
        slices = slice_embeddings.to(self.device, dtype=torch.bfloat16)
        if mask is not None:
            mask = mask.to(self.device, dtype=torch.bfloat16)
        visual_tokens = self.visual_encoder(slices, mask)
        visual_tokens = self._normalize_visual(visual_tokens.to(torch.bfloat16))

        # 2. Build prompt with visual placeholders
        placeholders = VISUAL_TOKEN * NUM_REGIONS
        messages = [
            {"role": "system", "content": "You are a radiology reporting assistant. "
             "Describe thoracic findings based on the provided CT scan visual features. "
             "Report only what you observe."},
            {"role": "user", "content": f"Based on the visual features from this CT scan, "
             f"describe the thoracic findings. {placeholders}"},
        ]
        tokenized = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        )
        if hasattr(tokenized, "input_ids"):
            input_ids = tokenized["input_ids"].to(self.device)
            attention_mask = tokenized["attention_mask"].to(self.device)
        else:
            input_ids = tokenized.to(self.device)
            attention_mask = torch.ones_like(input_ids)

        # 3. Graft visual tokens into the embedding sequence
        embed_layer = self._get_embed_layer()
        inputs_embeds = embed_layer(input_ids).clone()
        vis_mask = (input_ids == self.vis_token_id)
        vis_positions = vis_mask[0].nonzero(as_tuple=True)[0]
        assert len(vis_positions) == NUM_REGIONS, \
            f"Expected {NUM_REGIONS} visual tokens, found {len(vis_positions)}"
        for idx, pos in enumerate(vis_positions):
            inputs_embeds[0, pos] = visual_tokens[0, idx].to(inputs_embeds.dtype)

        # 4. Register cross-attention hooks at LLM layers 7, 14, 21
        hooks = []
        llm_layers = self._get_llm_layers()
        for layer_idx in INJECTION_LAYERS:
            li = str(layer_idx)
            proj = self.layer_projectors[li]
            adapter = self.cross_attn_adapters[li]

            def make_hook(p, a, v_tokens, v_mask, seq_len):
                def hook_fn(module, args, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if hidden.shape[1] == seq_len:
                        projected = p(v_tokens.to(hidden.dtype))
                        vis_pos = v_mask[0].nonzero(as_tuple=True)[0]
                        hidden[0, vis_pos] = hidden[0, vis_pos] + projected[0, :len(vis_pos)]
                    xattn_out = a(hidden, v_tokens.to(hidden.dtype))
                    modified = hidden + xattn_out.to(hidden.dtype)
                    return (modified,) + output[1:] if isinstance(output, tuple) else modified
                return hook_fn

            h = llm_layers[layer_idx].register_forward_hook(
                make_hook(proj, adapter, visual_tokens, vis_mask, input_ids.shape[1])
            )
            hooks.append(h)

        # 5. Generate
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        start_header = self.tokenizer.convert_tokens_to_ids("<|start_header_id|>")
        stop_ids = [self.tokenizer.eos_token_id]
        if eot_id is not None and eot_id != self.tokenizer.eos_token_id:
            stop_ids.append(eot_id)
        if start_header is not None and start_header not in stop_ids:
            stop_ids.append(start_header)

        try:
            generated_ids = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=stop_ids,
            )
        finally:
            for h in hooks:
                h.remove()

        text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return self._clean_text(text)


# ============================================================================
# CT-RATE Volume Loading
# ============================================================================

def ctrate_volume_name_to_path(name: str) -> str:
    """
    Convert ReXGroundingCT volume name to CT-RATE dataset file path.
    
    Example:
        'train_0001_b_2.nii.gz' → 'dataset/train/train_0001/train_0001_b/train_0001_b_2.nii.gz'
        'valid_1_a_1.nii.gz'    → 'dataset/valid/valid_1/valid_1_a/valid_1_a_1.nii.gz'
    """
    base = name.replace(".nii.gz", "")
    parts = base.split("_")
    # parts: ['train', '1741', 'b', '2'] or ['valid', '1', 'a', '1']
    split = parts[0]             # 'train' or 'valid'
    patient_id = parts[1]        # '1741'
    series = parts[2]            # 'b'

    patient_dir = f"{split}_{patient_id}"
    series_dir = f"{split}_{patient_id}_{series}"

    return f"dataset/{split}/{patient_dir}/{series_dir}/{name}"


def load_ct_volume(name: str, ct_volumes_dir: Optional[str] = None) -> np.ndarray:
    """
    Load a CT volume either from local directory or download from CT-RATE.
    
    Args:
        name: ReXGroundingCT volume name, e.g. 'train_0001_b_2.nii.gz'
        ct_volumes_dir: Local directory with CT-RATE volumes (optional).
                        If None, downloads from HuggingFace.
    Returns:
        (H, W, D) numpy array in Hounsfield Units
    """
    if ct_volumes_dir:
        # Try finding the file locally
        local_path = Path(ct_volumes_dir) / name
        if local_path.exists():
            nii = nib.load(str(local_path))
            return nii.get_fdata().astype(np.float32)

        # Try the full CT-RATE path structure
        ctrate_rel = ctrate_volume_name_to_path(name)
        # Strip the 'dataset/' prefix and try
        local_path2 = Path(ct_volumes_dir) / ctrate_rel
        if local_path2.exists():
            nii = nib.load(str(local_path2))
            return nii.get_fdata().astype(np.float32)

    # Download from CT-RATE on HuggingFace
    ctrate_path = ctrate_volume_name_to_path(name)
    print(f"  Downloading {name} from CT-RATE...")
    local_file = hf_hub_download(
        CTRATE_REPO, ctrate_path, repo_type="dataset",
    )
    nii = nib.load(local_file)
    data = nii.get_fdata().astype(np.float32)
    # Delete cached download to free disk space
    try:
        cached = Path(local_file)
        if cached.exists():
            cached.unlink()
            # Remove empty parent dirs up to the dataset cache root
            for parent in cached.parents:
                if parent.name.startswith("datasets--"):
                    break
                try:
                    parent.rmdir()  # only removes if empty
                except OSError:
                    break
    except Exception:
        pass
    return data


# ============================================================================
# Ground-truth report extraction
# ============================================================================

def load_ground_truth_reports() -> Dict[str, Dict]:
    """Load ReXGroundingCT reports_dataset.json."""
    with open(REPORTS_JSON) as f:
        return json.load(f)


def get_report_key(volume_name: str) -> str:
    """
    Convert volume name to report key (drop reconstruction suffix).
    'train_0001_b_2.nii.gz' → 'train_0001_b.nii.gz'
    """
    base = volume_name.replace(".nii.gz", "")
    parts = base.split("_")
    # Remove the last part (reconstruction number)
    report_key = "_".join(parts[:-1]) + ".nii.gz"
    return report_key


def format_ground_truth_report(report: Dict) -> str:
    """Format the structured ground-truth report into a flat text string."""
    lines = []
    findings = report.get("Findings", {})
    for section, sentences in findings.items():
        if sentences:
            lines.append(f"{section}:")
            for s in sentences:
                lines.append(f"  {s}")
    impressions = report.get("Impressions", "")
    if impressions:
        lines.append(f"\nImpressions: {impressions}")
    return "\n".join(lines)


# ============================================================================
# Evaluation Metrics
# ============================================================================

def compute_metrics(generated: str, reference: str, device: str = "cuda:1") -> Dict:
    """
    Compute evaluation metrics between a generated report and its ground truth.
    
    Metrics computed:
      - BLEU (1-4)
      - ROUGE (1, 2, L)
      - F1 (token-level)
      - BERTScore (using microsoft/deberta-xlarge-mnli)
      - ClinicalBERT similarity (using medicalai/ClinicalBERT)
      - RadGraph F1 (using StanfordAIMI/RadGraph)
    
    Returns dict of metric name → score.
    """
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
    from rouge_score import rouge_scorer

    metrics = {}

    # Tokenize
    gen_tokens = word_tokenize(generated.lower())
    ref_tokens = word_tokenize(reference.lower())

    if not gen_tokens or not ref_tokens:
        return {"error": "empty_text"}

    # --- BLEU ---
    smoother = SmoothingFunction().method1
    metrics["bleu_1"] = sentence_bleu([ref_tokens], gen_tokens, weights=(1, 0, 0, 0), smoothing_function=smoother)
    metrics["bleu_2"] = sentence_bleu([ref_tokens], gen_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
    metrics["bleu_3"] = sentence_bleu([ref_tokens], gen_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoother)
    metrics["bleu_4"] = sentence_bleu([ref_tokens], gen_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)

    # --- ROUGE ---
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_scores = scorer.score(reference, generated)
    metrics["rouge1_precision"] = rouge_scores["rouge1"].precision
    metrics["rouge1_recall"] = rouge_scores["rouge1"].recall
    metrics["rouge1_f1"] = rouge_scores["rouge1"].fmeasure
    metrics["rouge2_precision"] = rouge_scores["rouge2"].precision
    metrics["rouge2_recall"] = rouge_scores["rouge2"].recall
    metrics["rouge2_f1"] = rouge_scores["rouge2"].fmeasure
    metrics["rougeL_precision"] = rouge_scores["rougeL"].precision
    metrics["rougeL_recall"] = rouge_scores["rougeL"].recall
    metrics["rougeL_f1"] = rouge_scores["rougeL"].fmeasure

    # --- Token-level F1 ---
    gen_set = set(gen_tokens)
    ref_set = set(ref_tokens)
    if gen_set and ref_set:
        precision = len(gen_set & ref_set) / len(gen_set)
        recall = len(gen_set & ref_set) / len(ref_set)
        metrics["token_f1"] = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        metrics["token_f1"] = 0.0

    # --- BERTScore ---
    try:
        import bert_score
        P, R, F1 = bert_score.score(
            [generated], [reference],
            model_type="distilroberta-base",
            device=device,
            verbose=False,
        )
        metrics["bertscore_precision"] = P[0].item()
        metrics["bertscore_recall"] = R[0].item()
        metrics["bertscore_f1"] = F1[0].item()
    except Exception as e:
        metrics["bertscore_error"] = str(e)

    # --- ClinicalBERT Similarity ---
    try:
        from transformers import AutoTokenizer, AutoModel
        clin_model_name = "medicalai/ClinicalBERT"
        clin_tok = AutoTokenizer.from_pretrained(clin_model_name)
        clin_model = AutoModel.from_pretrained(clin_model_name).to(device).eval()

        with torch.no_grad():
            gen_enc = clin_tok(generated, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
            ref_enc = clin_tok(reference, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
            gen_emb = clin_model(**gen_enc).last_hidden_state[:, 0]  # [CLS]
            ref_emb = clin_model(**ref_enc).last_hidden_state[:, 0]
            sim = F.cosine_similarity(gen_emb, ref_emb).item()
        metrics["clinical_bert_similarity"] = sim

        del clin_model
        torch.cuda.empty_cache()
    except Exception as e:
        metrics["clinical_bert_error"] = str(e)

    # --- RadGraph F1 ---
    try:
        from radgraph import RadGraph
        radgraph = RadGraph(model_type="radgraph-xl")
        result = radgraph([generated], [reference])
        metrics["radgraph_f1"] = result[0]["reward"]
    except Exception as e:
        metrics["radgraph_error"] = str(e)

    return metrics


def compute_aggregate_metrics(per_sample_metrics: List[Dict]) -> Dict:
    """Compute mean and std across all samples for each metric."""
    if not per_sample_metrics:
        return {}

    # Collect all numeric metric keys
    all_keys = set()
    for m in per_sample_metrics:
        for k, v in m.items():
            if isinstance(v, (int, float)):
                all_keys.add(k)

    agg = {}
    for key in sorted(all_keys):
        values = [m[key] for m in per_sample_metrics if key in m and isinstance(m[key], (int, float))]
        if values:
            agg[f"{key}_mean"] = sum(values) / len(values)
            if len(values) > 1:
                mean = agg[f"{key}_mean"]
                variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                agg[f"{key}_std"] = variance ** 0.5
            else:
                agg[f"{key}_std"] = 0.0
    return agg


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(
    split: str = "val",
    max_samples: int = 5,
    device: str = "cuda",
    ct_volumes_dir: Optional[str] = None,
    batch_size: int = 4,
):
    """
    End-to-end report generation + evaluation pipeline.
    
    Generates reports for each CT volume, evaluates against ground truth using
    BLEU, ROUGE, F1, BERTScore, ClinicalBERT, and RadGraph metrics.
    
    Output: JSON with per-sample and aggregate metrics (no raw reports saved).
    """
    print("=" * 70)
    print("Ker-VLJEPA-3B Report Generation & Evaluation Pipeline")
    print("=" * 70)

    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    gt_reports = load_ground_truth_reports()

    samples = dataset[split][:max_samples]
    print(f"\nProcessing {len(samples)} samples from '{split}' split")

    # Load LeJEPA backbone
    backbone = load_lejepa_backbone(device)

    # Load Ker-VLJEPA-3B
    print("[3/3] Loading Ker-VLJEPA-3B model...")
    model = KerVLJEPA3B(device=device)

    # Create output directory
    output_dir = OUTPUT_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    per_sample_metrics = []

    for i, sample in enumerate(samples):
        volume_name = sample["name"]
        report_key = get_report_key(volume_name)
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(samples)}] {volume_name}")
        print(f"  Shape: {sample['shape']}, Findings: {len(sample['findings'])}")

        # Step 1: Load CT volume
        try:
            volume = load_ct_volume(volume_name, ct_volumes_dir)
            print(f"  Volume loaded: {volume.shape}")
        except Exception as e:
            print(f"  ERROR loading volume: {e}")
            print("  Skipping (CT-RATE access may be gated)")
            continue

        # Step 2: Extract slice embeddings
        print(f"  Extracting slice embeddings ({volume.shape[2]} slices)...")
        embeddings = extract_slice_embeddings(backbone, volume, device, batch_size)
        mask = torch.ones(1, embeddings.shape[1])
        print(f"  Embeddings: {embeddings.shape}")

        # Free volume memory
        del volume

        # Step 3: Generate report
        print("  Generating report...")
        generated_report = model.generate_report(
            slice_embeddings=embeddings,
            mask=mask,
        )

        # Step 4: Get ground-truth report
        gt_report_data = gt_reports.get(split, {}).get(report_key, {})
        if not gt_report_data:
            print(f"  WARNING: No ground truth found for {report_key}")
            continue
        gt_text = format_ground_truth_report(gt_report_data)

        print(f"  Generated ({len(generated_report)} chars) vs GT ({len(gt_text)} chars)")

        # Step 5: Evaluate
        print("  Computing metrics...")
        sample_metrics = compute_metrics(generated_report, gt_text, device=device)
        sample_metrics["volume_name"] = volume_name
        sample_metrics["report_key"] = report_key
        per_sample_metrics.append(sample_metrics)

        # Print key metrics
        print(f"    BLEU-4: {sample_metrics.get('bleu_4', 'N/A'):.4f}" if isinstance(sample_metrics.get('bleu_4'), float) else "")
        print(f"    ROUGE-L F1: {sample_metrics.get('rougeL_f1', 'N/A'):.4f}" if isinstance(sample_metrics.get('rougeL_f1'), float) else "")
        print(f"    BERTScore F1: {sample_metrics.get('bertscore_f1', 'N/A'):.4f}" if isinstance(sample_metrics.get('bertscore_f1'), float) else "")

        # Free GPU memory between samples
        torch.cuda.empty_cache()

        # Save incrementally after each sample
        aggregate = compute_aggregate_metrics(per_sample_metrics)
        output = {
            "config": {
                "model": "Ker-VLJEPA-3B",
                "dataset": "ReXGroundingCT",
                "split": split,
                "num_samples": len(per_sample_metrics),
                "device": device,
            },
            "aggregate_metrics": aggregate,
            "per_sample_metrics": per_sample_metrics,
        }
        output_file = output_dir / "evaluation_metrics.json"
        with open(output_file, "w") as f:
            json.dump(output, f, indent=2)

    # Final aggregate
    aggregate = compute_aggregate_metrics(per_sample_metrics)
    output = {
        "config": {
            "model": "Ker-VLJEPA-3B",
            "dataset": "ReXGroundingCT",
            "split": split,
            "num_samples": len(per_sample_metrics),
            "device": device,
        },
        "aggregate_metrics": aggregate,
        "per_sample_metrics": per_sample_metrics,
    }
    output_file = output_dir / "evaluation_metrics.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Evaluation complete: {len(per_sample_metrics)} / {len(samples)} samples")
    print(f"Results saved to {output_file}")
    print(f"\n--- Aggregate Metrics ---")
    for k, v in sorted(aggregate.items()):
        if k.endswith("_mean"):
            print(f"  {k}: {v:.4f}")

    return output


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Ker-VLJEPA-3B Report Generation & Evaluation from ReXGroundingCT"
    )
    parser.add_argument(
        "--split", type=str, default="val", choices=["train", "val", "test"],
        help="Dataset split to process (default: val)",
    )
    parser.add_argument(
        "--max_samples", type=int, default=5,
        help="Max number of volumes to process (default: 5)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:1",
        help="CUDA device (default: cuda:1)",
    )
    parser.add_argument(
        "--ct_volumes_dir", type=str, default=None,
        help="Local path to CT-RATE volumes. If not provided, downloads from HF.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Slices per batch for LeJEPA embedding extraction (default: 4)",
    )
    args = parser.parse_args()

    run_pipeline(
        split=args.split,
        max_samples=args.max_samples,
        device=args.device,
        ct_volumes_dir=args.ct_volumes_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
