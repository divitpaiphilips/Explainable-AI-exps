#!/usr/bin/env python3
"""MedGemma 4B-IT adapter for the generalized fused-signal XAI pipeline."""

import gc
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from generalizedfs import VLMAdapter, register_adapter


# SigLIP normalization (standard)
SIGLIP_MEAN = [0.5, 0.5, 0.5]
SIGLIP_STD  = [0.5, 0.5, 0.5]
IMG_SIZE    = 896   # MedGemma SigLIP input resolution


@register_adapter("medgemma")
class MedGemmaAdapter(VLMAdapter):
    """
    Adapter for google/medgemma-4b-it.
    - Vision tower: SigLIP ViT (medical-pretrained), 27 encoder layers
    - Image input: RGB 896x896, SigLIP normalization
    - Grid: 64x64 = 4096 patches, NO CLS token
    - Projector: Gemma3MultiModalProjector with AvgPool2d(4,4) → 16x16 = 256 tokens
    - LLM: Gemma 3 4B (2304 hidden)
    - Finding directions: LLM gradient probing (Yes/No logit diff)
    """

    MODEL_ID = "google/medgemma-4b-it"

    def __init__(self):
        super().__init__()
        self.processor = None
        self.projector = None
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        # Override defaults for memory-constrained 4096-token ViT
        self.hparams.update({
            "rise_masks":          300,
            "rise_low_res":        8,
            "rise_batch":          1,
            "smoothgrad_n":        10,
            "attn_rollout_layers": 8,
        })

    def load_model(self, device: str = "cuda:0") -> None:
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self._device = torch.device(device)
        self._dtype = torch.bfloat16 if "cuda" in device else torch.float32

        self.processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.MODEL_ID, torch_dtype=self._dtype, device_map=device,
        )
        self.model.eval()
        self.projector = self._find_projector()
        if self.projector is not None:
            for layer in self.projector.modules():
                if isinstance(layer, nn.Linear):
                    print(f"  Projector: {layer.in_features} -> {layer.out_features}")
                    break

    def _find_projector(self) -> Optional[nn.Module]:
        proj = getattr(self.model.model, "multi_modal_projector", None)
        if proj is not None:
            return proj
        for name, module in self.model.named_modules():
            if "multi_modal_projector" in name or "mm_projector" in name:
                if isinstance(module, nn.Module) and hasattr(module, "forward"):
                    return module
        return None

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def has_cls_token(self) -> bool:
        return False  # SigLIP has NO CLS token

    @property
    def grid_size(self) -> Tuple[int, int]:
        return (64, 64)  # 896/14 = 64

    @property
    def proj_grid_size(self) -> Optional[Tuple[int, int]]:
        return (16, 16)  # AvgPool2d(4,4) → 64/4 = 16

    def _get_vit(self):
        return self.model.model.vision_tower.vision_model

    def preprocess_image(self, pil_image: Image.Image) -> torch.Tensor:
        from torchvision import transforms
        img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(SIGLIP_MEAN, SIGLIP_STD),
        ])
        return tf(img).unsqueeze(0).to(self._device, dtype=self._dtype)

    def get_patch_embedding_conv(self) -> nn.Module:
        return self._get_vit().embeddings.patch_embedding

    def vit_forward_from_conv(self, conv_out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Full-depth SigLIP ViT forward. No CLS token — all tokens are patches."""
        vit = self._get_vit()
        B = conv_out.shape[0]
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw

        with torch.no_grad():
            x = conv_out.reshape(B, conv_out.shape[1], -1).permute(0, 2, 1)  # (B, P, D)
            pos_emb = vit.embeddings.position_embedding.weight.to(
                device=x.device, dtype=x.dtype
            )
            x = x + pos_emb[:P]
            for layer in vit.encoder.layers:
                out = layer(x, attention_mask=None)
                x = out[0] if isinstance(out, tuple) else out
            x = vit.post_layernorm(x)

        return x, gh, gw  # (B, P, D_vit)

    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        if self.projector is None:
            return patches
        proj_dtype = next(self.projector.parameters()).dtype
        with torch.no_grad():
            return self.projector(patches.to(proj_dtype))

    def get_finding_direction(self, finding: str, cf_cache: Any = None) -> torch.Tensor:
        """LLM gradient probing using MedGemma's chat template."""
        tokenizer = (self.processor.tokenizer
                     if hasattr(self.processor, "tokenizer") else self.processor)

        yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
        no_ids = tokenizer.encode("No", add_special_tokens=False)
        yes_id, no_id = yes_ids[0], no_ids[0]

        # Discover image token ID
        image_token_id = getattr(self.model.config, "image_token_index", None)
        if image_token_id is None:
            image_token_id = getattr(self.model.config, "image_token_id", None)
        if image_token_id is None:
            for tok_str in ["<image_soft_token>", "<image>"]:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if tid != tokenizer.unk_token_id:
                    image_token_id = tid
                    break

        proj_tokens = (cf_cache.base_proj_patches
                       if cf_cache is not None and cf_cache.base_proj_patches.numel() > 0
                       else None)

        embed_layer = self.model.get_input_embeddings()
        embed_device = embed_layer.weight.device

        if proj_tokens is None or image_token_id is None:
            return self._fallback_embedding(finding)

        # Build a Yes/No probe prompt with a placeholder image
        prompt = f"Does this chest X-ray show {finding}? Answer Yes or No."
        # Use a tiny dummy image so the processor generates the right template
        dummy = Image.new("RGB", (64, 64), (128, 128, 128))
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": dummy},
                {"type": "text", "text": prompt},
            ]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(embed_device)
        attn_mask = inputs["attention_mask"].to(embed_device)

        image_mask = (input_ids[0] == image_token_id)
        n_img = image_mask.sum().item()
        n_proj = proj_tokens.shape[1]

        if n_img == 0 or n_img != n_proj:
            if n_img > 0:
                print(f"         [find_dirs] WARNING: {n_img} img tokens vs "
                      f"{n_proj} proj tokens — mismatch")
            return self._fallback_embedding(finding)

        with torch.no_grad():
            inputs_embeds = embed_layer(input_ids)

        proj_leaf = proj_tokens[0].to(
            device=embed_device, dtype=inputs_embeds.dtype
        ).detach().requires_grad_(True)
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[0, image_mask] = proj_leaf

        try:
            outputs = self.model(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask,
                use_cache=False, return_dict=True,
            )
            score = (outputs.logits[0, -1, yes_id] - outputs.logits[0, -1, no_id]).float()
            score.backward()

            if proj_leaf.grad is not None:
                direction = F.normalize(
                    proj_leaf.grad.float().mean(dim=0, keepdim=True), dim=-1
                )[0]
                self.model.zero_grad(set_to_none=True)
                return direction.cpu().detach()
        except Exception as e:
            print(f"         [find_dirs] ERROR for '{finding}': {e}")

        self.model.zero_grad(set_to_none=True)
        return self._fallback_embedding(finding)

    def _fallback_embedding(self, label: str) -> torch.Tensor:
        tokenizer = (self.processor.tokenizer
                     if hasattr(self.processor, "tokenizer") else self.processor)
        embed_layer = self.model.get_input_embeddings()
        embed_device = embed_layer.weight.device
        ids = tokenizer.encode(label, add_special_tokens=False, return_tensors="pt")
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        ids = ids.to(embed_device)
        with torch.no_grad():
            emb = embed_layer(ids).mean(dim=1)[0].float()
        return emb.cpu().detach()

    def generate_report(self, pil_image: Image.Image) -> str:
        SYSTEM_MSG = "You are an expert radiologist."
        USER_MSG = (
            "Describe this chest X-ray. Write a radiologic report including "
            "information about atelectasis, cardiomegaly, consolidation, "
            "pulmonary edema, pleural effusion, and pneumothorax."
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_MSG}]},
            {"role": "user", "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": USER_MSG},
            ]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self._device, dtype=self._dtype)

        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, do_sample=True, temperature=0.2,
                top_p=0.9, max_new_tokens=512,
            )
        return self.processor.decode(
            output_ids[0][input_len:], skip_special_tokens=True
        ).strip()

    def get_attention_weights(self, conv_out: torch.Tensor) -> List[torch.Tensor]:
        """
        Memory-efficient per-head attention extraction for SigLIP's 4096-token ViT.
        Only extracts from the last K layers (configured via attn_rollout_layers).
        """
        vit = self._get_vit()
        layers = list(vit.encoder.layers)
        K = min(self.hparams["attn_rollout_layers"] or len(layers), len(layers))
        rollout_start = len(layers) - K

        B = conv_out.shape[0]
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        attn_weights_list = []

        with torch.no_grad():
            x = conv_out.reshape(B, conv_out.shape[1], -1).permute(0, 2, 1)
            pos_emb = vit.embeddings.position_embedding.weight.to(
                device=x.device, dtype=x.dtype
            )
            x = x + pos_emb[:P]

            # Phase 1: early layers with SDPA (no weight extraction)
            for layer in layers[:rollout_start]:
                out = layer(x, attention_mask=None)
                x = out[0] if isinstance(out, tuple) else out

            # Phase 2: last K layers — extract attention per-head incrementally
            for layer in layers[rollout_start:]:
                x_ln = layer.layer_norm1(x)
                attn_mod = layer.self_attn
                q = attn_mod.q_proj(x_ln)
                k = attn_mod.k_proj(x_ln)
                head_dim = x_ln.shape[-1] // attn_mod.num_heads
                num_heads = attn_mod.num_heads
                scale = attn_mod.scale

                q = q.view(B, P, num_heads, head_dim).transpose(1, 2)
                k = k.view(B, P, num_heads, head_dim).transpose(1, 2)

                # Average across heads incrementally to avoid materializing all at once
                device = x.device
                aw_sum = torch.zeros(B, P, P, dtype=torch.float32, device=device)
                for h_idx in range(num_heads):
                    ah = torch.matmul(q[:, h_idx], k[:, h_idx].transpose(-1, -2)) * scale
                    ah = torch.softmax(ah.float(), dim=-1)
                    aw_sum += ah
                    del ah
                aw_avg = aw_sum / num_heads
                attn_weights_list.append(aw_avg.cpu())  # Move to CPU immediately

                del q, k, x_ln, aw_sum, aw_avg
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Run the actual layer forward (SDPA, no stored weights)
                out = layer(x, attention_mask=None)
                x = out[0] if isinstance(out, tuple) else out

            x = vit.post_layernorm(x)

        return attn_weights_list

    def gradcam_forward(self, conv_out: torch.Tensor, K_blocks: int
                        ) -> Tuple[torch.Tensor, List[torch.Tensor], int, int]:
        """Grad-CAM forward through SigLIP ViT + projector."""
        vit = self._get_vit()
        layers = list(vit.encoder.layers)
        num = len(layers)
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw

        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            pos_emb = vit.embeddings.position_embedding.weight.to(
                device=x.device, dtype=x.dtype
            )
            x = x + pos_emb[:P]

        K = max(1, min(K_blocks, num))
        grad_start = num - K

        with torch.no_grad():
            for layer in layers[:grad_start]:
                out = layer(x, attention_mask=None)
                x = out[0] if isinstance(out, tuple) else out

        block_inputs = []
        for layer in layers[grad_start:]:
            x = x.detach().requires_grad_(True)
            block_inputs.append(x)
            out = layer(x, attention_mask=None)
            x = out[0] if isinstance(out, tuple) else out

        x = vit.post_layernorm(x)
        patches = x  # No CLS to strip

        if self.projector is not None:
            proj_dtype = next(self.projector.parameters()).dtype
            projected = self.projector(patches.to(proj_dtype))
        else:
            projected = patches

        return projected, block_inputs, gh, gw

    def smoothgrad_noisy_conv(self, pil_image: Image.Image, sigma: float) -> torch.Tensor:
        from torchvision import transforms
        img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
        arr = np.clip(arr + noise, 0.0, 1.0)
        mean = np.array(SIGLIP_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(SIGLIP_STD, dtype=np.float32).reshape(1, 1, 3)
        arr_norm = (arr - mean) / std
        t = torch.from_numpy(arr_norm).permute(2, 0, 1).unsqueeze(0)
        t = t.to(self._device, dtype=self._dtype)
        conv = self.get_patch_embedding_conv()
        expected = conv.weight.dtype
        t_cast = t.to(expected) if t.dtype != expected else t
        with torch.no_grad():
            return conv(t_cast)
