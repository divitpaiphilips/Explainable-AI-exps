#!/usr/bin/env python3
"""CXR-LLaVA-v2 adapter for the generalized fused-signal XAI pipeline."""

import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# Import the core pipeline to get VLMAdapter base class and register_adapter
sys.path.insert(0, str(Path(__file__).parent.parent))
from generalizedfs import VLMAdapter, register_adapter


@register_adapter("cxr-llava")
class CXRLLaVAAdapter(VLMAdapter):
    """
    Adapter for ECOFRI/CXR-LLAVA-v2.
    - Vision tower: OpenCLIP ViT (seq-first tensors)
    - Image input: grayscale 512x512, single channel
    - Grid: 32x32 = 1024 patches + CLS token
    - Projector: model.vision_proj or model.mm_projector
    - LLM embeddings: model.llama.embed_tokens (CLIP-aligned)
    - Report gen: model.write_radiologic_report()
    """

    MODEL_ID = "ECOFRI/CXR-LLAVA-v2"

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

    def __init__(self):
        super().__init__()
        self.projector = None
        self._device = torch.device("cpu")

    def load_model(self, device: str = "cuda:0") -> None:
        from transformers import AutoModel
        import transformers.modeling_utils as _mu

        self._device = torch.device(device)
        dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32

        # Patch for newer transformers compatibility
        if hasattr(_mu, 'get_total_byte_count'):
            _orig = _mu.get_total_byte_count
            def _patched(model, device_map, hf_quantizer):
                if not hasattr(model, 'all_tied_weights_keys'):
                    model.all_tied_weights_keys = {}
                return _orig(model, device_map, hf_quantizer)
            _mu.get_total_byte_count = _patched

        self.model = AutoModel.from_pretrained(
            self.MODEL_ID,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map={"":  self._device.index or 0} if self._device.type == "cuda" else None,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.model.eval()

        if hasattr(self.model, "llama") and hasattr(self.model.llama, "config"):
            self.model.llama.config._attn_implementation = "eager"

        if not getattr(self.model.tokenizer, 'chat_template', None):
            self.model.tokenizer.chat_template = self.LLAMA2_CHAT_TEMPLATE

        # Find projector
        self.projector = (
            getattr(self.model, "vision_proj", None) or
            getattr(self.model, "mm_projector", None)
        )
        if self.projector is None:
            for name, module in self.model.named_modules():
                if "proj" in name.lower() and isinstance(module, (nn.Linear, nn.Sequential)):
                    self.projector = module
                    break

        if self.projector is not None:
            for layer in self.projector.modules():
                if isinstance(layer, nn.Linear):
                    print(f"  Projector: {layer.in_features} -> {layer.out_features}")
                    break

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def has_cls_token(self) -> bool:
        return True

    @property
    def grid_size(self) -> Tuple[int, int]:
        return (32, 32)

    def preprocess_image(self, pil_image: Image.Image) -> torch.Tensor:
        from torchvision import transforms
        gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
        tf = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize([0.5], [0.5])])
        return tf(gray).unsqueeze(0).to(self._device, dtype=self.model.dtype)

    def get_patch_embedding_conv(self) -> nn.Module:
        return self.model.vision_tower.conv1

    def vit_forward_from_conv(self, conv_out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        vt = self.model.vision_tower
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        with torch.no_grad():
            x = conv_out.reshape(conv_out.shape[0], conv_out.shape[1], -1).permute(0, 2, 1)
            if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
                cls = vt.class_embedding.to(x.dtype)
                if cls.dim() == 1:
                    cls = cls.unsqueeze(0).unsqueeze(0)
                x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
            if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
                pe = vt.positional_embedding.to(x.dtype)
                x = x + pe[:x.shape[1]]
            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)  # seq-first: (S, B, D)
            for block in vt.transformer.resblocks:
                res = x
                x_ln = block.ln_1(x)
                ao, _ = block.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
                x = res + ao
                x = x + block.mlp(block.ln_2(x))
            x = x.permute(1, 0, 2)  # back to batch-first
            if hasattr(vt, "ln_post"):
                x = vt.ln_post(x)
            patches = x[:, 1:1 + P, :]  # strip CLS
        return patches, gh, gw

    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        proj_dtype = next(self.projector.parameters()).dtype
        with torch.no_grad():
            return self.projector(patches.to(proj_dtype))

    def get_finding_direction(self, finding: str, cf_cache: Any = None) -> torch.Tensor:
        ids = self.model.tokenizer.encode(finding, add_special_tokens=False, return_tensors="pt")
        ids = ids.to(self.model.device)
        with torch.no_grad():
            emb = self.model.llama.embed_tokens(ids).mean(dim=1)[0].float()
        return emb.cpu().detach()

    def generate_report(self, pil_image: Image.Image) -> str:
        self.model.eval()
        with torch.no_grad():
            try:
                return self.model.write_radiologic_report(
                    image=pil_image, temperature=0.2, top_p=0.9,
                )
            except Exception as e:
                print(f"    ERROR report: {e}")
                return ""

    def get_attention_weights(self, conv_out: torch.Tensor) -> List[torch.Tensor]:
        vt = self.model.vision_tower
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        attn_weights_list = []
        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
                cls = vt.class_embedding.to(x.dtype)
                if cls.dim() == 1:
                    cls = cls.unsqueeze(0).unsqueeze(0)
                x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
            if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
                pe = vt.positional_embedding.to(x.dtype)
                x = x + pe[:x.shape[1]]
            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)  # seq-first
            for block in vt.transformer.resblocks:
                res = x
                x_ln = block.ln_1(x)
                ao, aw = block.attn(
                    x_ln, x_ln, x_ln,
                    need_weights=True, average_attn_weights=True
                )
                x = res + ao
                x = x + block.mlp(block.ln_2(x))
                attn_weights_list.append(aw.detach().float())
        return attn_weights_list

    def gradcam_forward(self, conv_out: torch.Tensor, K_blocks: int
                        ) -> Tuple[torch.Tensor, List[torch.Tensor], int, int]:
        vt = self.model.vision_tower
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw

        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            if hasattr(vt, "class_embedding") and vt.class_embedding is not None:
                cls = vt.class_embedding.to(x.dtype)
                if cls.dim() == 1:
                    cls = cls.unsqueeze(0).unsqueeze(0)
                x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
            if hasattr(vt, "positional_embedding") and vt.positional_embedding is not None:
                pe = vt.positional_embedding.to(x.dtype)
                x = x + pe[:x.shape[1]]
            x = vt.ln_pre(x)
            x = x.permute(1, 0, 2)  # seq-first (S, B, D)

        blocks = list(vt.transformer.resblocks)
        num = len(blocks)
        K = max(1, min(K_blocks, num))
        start = num - K

        # Early blocks without grad
        with torch.no_grad():
            for b in blocks[:start]:
                res = x
                x_ln = b.ln_1(x)
                ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
                x = res + ao
                x = x + b.mlp(b.ln_2(x))

        # Last K blocks with grad
        block_inputs = []
        for b in blocks[start:]:
            x = x.detach().requires_grad_(True)
            block_inputs.append(x)
            res = x
            x_ln = b.ln_1(x)
            ao, _ = b.attn(x_ln, x_ln, x_ln, need_weights=False, average_attn_weights=True)
            x = res + ao
            x = x + b.mlp(b.ln_2(x))

        x = x.permute(1, 0, 2)  # batch-first
        if hasattr(vt, "ln_post"):
            x = vt.ln_post(x)

        patches = x[:, 1:1 + P, :]
        proj_dtype = next(self.projector.parameters()).dtype
        projected = self.projector(patches.to(proj_dtype))

        return projected, block_inputs, gh, gw

    def smoothgrad_noisy_conv(self, pil_image: Image.Image, sigma: float) -> torch.Tensor:
        gray = pil_image.convert("L").resize((512, 512), Image.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
        arr = np.clip(arr + noise, 0.0, 1.0)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        t = (t - 0.5) / 0.5
        t = t.to(self._device, dtype=self.model.dtype)
        vt = self.model.vision_tower
        expected = vt.conv1.weight.dtype
        t_cast = t.to(expected) if t.dtype != expected else t
        with torch.no_grad():
            return vt.conv1(t_cast)
