#!/usr/bin/env python3
"""BLIP-MIMIC-CXR adapter for the generalized fused-signal XAI pipeline."""

import sys, gc
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from generalizedfs import VLMAdapter, register_adapter


@register_adapter("blip")
class BLIPMIMICAdapter(VLMAdapter):
    """
    Adapter for adibvafa/BLIP-MIMIC-CXR (BLIP v1 captioning).
    - Vision encoder: BlipVisionModel (ViT with CLS token)
    - Image input: 384x384 RGB (via BLIP processor)
    - Grid: image_size/patch_size (typically 24x24 = 576 patches + CLS)
    - No explicit projector — text decoder cross-attends to ViT features
    - Finding directions: decoder gradient probing in ViT space
    - Report gen: model.generate() with conditional prefix
    """

    MODEL_ID = "adibvafa/BLIP-MIMIC-CXR"

    def __init__(self):
        super().__init__()
        self.processor = None
        self._device = torch.device("cpu")
        self._grid_h = 24
        self._grid_w = 24

    def load_model(self, device: str = "cuda:0") -> None:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._device = torch.device(device)
        dtype = torch.float16 if self._device.type == "cuda" else torch.float32

        self.processor = BlipProcessor.from_pretrained(self.MODEL_ID)
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True,
        ).to(self._device).eval()

        cfg = self.model.vision_model.config
        self._grid_h = cfg.image_size // cfg.patch_size
        self._grid_w = self._grid_h
        print(f"  ViT: {cfg.image_size}px, patch={cfg.patch_size}, "
              f"grid={self._grid_h}x{self._grid_w}, layers={len(list(self.model.vision_model.encoder.layers))}")

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def has_cls_token(self) -> bool:
        return True

    @property
    def grid_size(self) -> Tuple[int, int]:
        return (self._grid_h, self._grid_w)

    @property
    def has_projector(self) -> bool:
        return True  # We treat ViT space as the scoring space directly

    def _get_vit(self):
        return self.model.vision_model

    def _get_layers(self):
        return list(self._get_vit().encoder.layers)

    def preprocess_image(self, pil_image: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=pil_image, return_tensors="pt")
        return inputs["pixel_values"].to(self._device, dtype=next(self.model.parameters()).dtype)

    def get_patch_embedding_conv(self) -> nn.Module:
        return self._get_vit().embeddings.patch_embedding

    def vit_forward_from_conv(self, conv_out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        vit = self._get_vit()
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        with torch.no_grad():
            x = conv_out.reshape(conv_out.shape[0], conv_out.shape[1], -1).permute(0, 2, 1)
            cls_emb = vit.embeddings.class_embedding.to(x.dtype)
            x = torch.cat([cls_emb.expand(x.shape[0], -1, -1), x], dim=1)
            pos_emb = vit.embeddings.position_embedding[:, :x.shape[1], :].to(x.dtype)
            x = x + pos_emb
            for layer in self._get_layers():
                out = layer(x, attention_mask=None, output_attentions=False)
                x = out[0] if isinstance(out, tuple) else out
            x = vit.post_layernorm(x)
            patches = x[:, 1:1 + P, :]  # strip CLS
        return patches, gh, gw

    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        # BLIP has no explicit projector — scoring happens in ViT space
        return patches

    def get_finding_direction(self, finding: str, cf_cache: Any = None) -> torch.Tensor:
        """Decoder gradient probing: how does the finding text relate to ViT features."""
        device = self._device
        P = self._grid_h * self._grid_w

        # We need the full ViT output (with CLS) as a leaf for gradient
        if cf_cache is not None and hasattr(cf_cache, 'base_conv') and cf_cache.base_conv.numel() > 0:
            conv_layer = self.get_patch_embedding_conv()
            expected = conv_layer.weight.dtype
            base_conv = cf_cache.base_conv.to(device=device, dtype=expected)
            # Full forward to get ViT output with CLS
            vit = self._get_vit()
            gh, gw = base_conv.shape[-2], base_conv.shape[-1]
            with torch.no_grad():
                x = base_conv.reshape(1, base_conv.shape[1], -1).permute(0, 2, 1)
                cls_emb = vit.embeddings.class_embedding.to(x.dtype)
                x = torch.cat([cls_emb.expand(1, -1, -1), x], dim=1)
                pos_emb = vit.embeddings.position_embedding[:, :x.shape[1], :].to(x.dtype)
                x = x + pos_emb
                for layer in self._get_layers():
                    out = layer(x, attention_mask=None, output_attentions=False)
                    x = out[0] if isinstance(out, tuple) else out
                x = vit.post_layernorm(x)
                vit_output = x  # (1, 1+P, D)
        else:
            vit_output = torch.zeros(1, 1 + P, self._get_vit().config.hidden_size, device=device)

        leaf = vit_output.clone().detach().requires_grad_(True)
        tokenizer = self.processor.tokenizer
        text = f"a chest x-ray showing {finding}"
        tokens = tokenizer(text, return_tensors="pt", add_special_tokens=True).to(device)

        try:
            outputs = self.model.text_decoder(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
                encoder_hidden_states=leaf,
                labels=tokens.input_ids,
                return_dict=True,
            )
            score = -outputs.loss
            self.model.zero_grad(set_to_none=True)
            score.backward()

            if leaf.grad is not None:
                grad = leaf.grad[:, 1:1 + P, :].float()
                direction = F.normalize(grad.mean(dim=1), dim=-1)[0]
                return direction.cpu().detach()
        except Exception as e:
            print(f"         [find_dirs] ERROR for '{finding}': {e}")

        self.model.zero_grad(set_to_none=True)
        return torch.zeros(self._get_vit().config.hidden_size)

    def generate_report(self, pil_image: Image.Image) -> str:
        inputs = self.processor(
            images=pil_image, text="a chest x-ray showing",
            return_tensors="pt",
        ).to(self._device, dtype=self.model.dtype)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=256, num_beams=4, early_stopping=True,
            )
        return self.processor.decode(output_ids[0], skip_special_tokens=True).strip()

    def get_attention_weights(self, conv_out: torch.Tensor) -> List[torch.Tensor]:
        vit = self._get_vit()
        layers = self._get_layers()
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        attn_weights_list = []

        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            cls_emb = vit.embeddings.class_embedding.to(x.dtype)
            x = torch.cat([cls_emb.expand(1, -1, -1), x], dim=1)
            pos_emb = vit.embeddings.position_embedding[:, :x.shape[1], :].to(x.dtype)
            x = x + pos_emb

            S = x.shape[1]
            for layer in layers:
                # Manual attention extraction from BlipAttention's fused qkv
                x_ln = layer.layer_norm1(x)
                B_a, S_a, D_a = x_ln.shape
                sa = layer.self_attn
                mixed_qkv = (
                    sa.qkv(x_ln)
                    .reshape(B_a, S_a, 3, sa.num_heads, D_a // sa.num_heads)
                    .permute(2, 0, 3, 1, 4)
                )
                q, k = mixed_qkv[0], mixed_qkv[1]
                attn_scores = torch.matmul(q, k.transpose(-1, -2)) * sa.scale
                attn_probs = F.softmax(attn_scores, dim=-1)
                aw_avg = attn_probs.mean(dim=1).detach().float()
                attn_weights_list.append(aw_avg)

                out = layer(x, attention_mask=None, output_attentions=False)
                x = out[0] if isinstance(out, tuple) else out

            x = vit.post_layernorm(x)

        return attn_weights_list

    def gradcam_forward(self, conv_out: torch.Tensor, K_blocks: int
                        ) -> Tuple[torch.Tensor, List[torch.Tensor], int, int]:
        vit = self._get_vit()
        layers = self._get_layers()
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw

        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            cls_emb = vit.embeddings.class_embedding.to(x.dtype)
            x = torch.cat([cls_emb.expand(1, -1, -1), x], dim=1)
            pos_emb = vit.embeddings.position_embedding[:, :x.shape[1], :].to(x.dtype)
            x = x + pos_emb

        num = len(layers)
        K = max(1, min(K_blocks, num))
        start = num - K

        with torch.no_grad():
            for layer in layers[:start]:
                out = layer(x, attention_mask=None, output_attentions=False)
                x = out[0] if isinstance(out, tuple) else out

        block_inputs = []
        for layer in layers[start:]:
            x = x.detach().requires_grad_(True)
            block_inputs.append(x)
            out = layer(x, attention_mask=None, output_attentions=False)
            x = out[0] if isinstance(out, tuple) else out

        x = vit.post_layernorm(x)
        patches = x[:, 1:1 + P, :]  # strip CLS
        # No projector — return ViT features directly
        return patches, block_inputs, gh, gw

    def smoothgrad_noisy_conv(self, pil_image: Image.Image, sigma: float) -> torch.Tensor:
        cfg = self.model.vision_model.config
        img = pil_image.convert("RGB").resize((cfg.image_size, cfg.image_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
        arr = np.clip(arr + noise, 0.0, 1.0)
        noisy_pil = Image.fromarray((arr * 255).astype(np.uint8))
        inputs = self.processor(images=noisy_pil, return_tensors="pt")
        t = inputs["pixel_values"].to(self._device, dtype=next(self.model.parameters()).dtype)
        conv = self.get_patch_embedding_conv()
        expected = conv.weight.dtype
        t_cast = t.to(expected) if t.dtype != expected else t
        with torch.no_grad():
            return conv(t_cast)
