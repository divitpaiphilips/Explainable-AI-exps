#!/usr/bin/env python3
"""LLaVA-Med v1.5 adapter for the generalized fused-signal XAI pipeline."""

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


# HF CLIP ViT-L/14-336 normalization
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]
IMG_SIZE  = 336
# mm_vision_select_layer = -2: skip the last encoder layer
MM_VISION_SELECT_LAYER = -2


@register_adapter("llava-med")
class LLaVAMedAdapter(VLMAdapter):
    """
    Adapter for microsoft/llava-med-v1.5-mistral-7b.
    - Vision tower: HF CLIP ViT-L/14-336 (batch-first)
    - Image input: RGB 336x336, CLIP normalization
    - Grid: 24x24 = 576 patches + CLS token
    - Projector: model.model.mm_projector (Linear→GELU→Linear)
    - LLM embeddings: model.model.embed_tokens (Mistral)
    - Finding directions: LLM gradient probing (Yes/No logit diff)
    - Report gen: manual autoregressive generation
    """

    MODEL_ID = "microsoft/llava-med-v1.5-mistral-7b"

    def __init__(self):
        super().__init__()
        self.tokenizer = None
        self.image_processor = None
        self.projector = None
        self._device = torch.device("cpu")

    def load_model(self, device: str = "cuda:0") -> None:
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path

        self._device = torch.device(device)
        model_name = get_model_name_from_path(self.MODEL_ID)
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            model_path=self.MODEL_ID,
            model_base=None,
            model_name=model_name,
            device_map=device if "cuda" in device else "cpu",
        )
        self.model.eval()
        self.projector = self.model.model.mm_projector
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
        return (24, 24)  # 336/14 = 24

    def _get_vit(self):
        return self.model.model.vision_tower.vision_tower.vision_model

    def _get_layers(self):
        return list(self._get_vit().encoder.layers)

    def _get_num_selected(self):
        return len(self._get_layers()) + MM_VISION_SELECT_LAYER

    def preprocess_image(self, pil_image: Image.Image) -> torch.Tensor:
        from torchvision import transforms
        img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ])
        return tf(img).unsqueeze(0).to(self._device, dtype=torch.float16)

    def get_patch_embedding_conv(self) -> nn.Module:
        return self._get_vit().embeddings.patch_embedding

    def vit_forward_from_conv(self, conv_out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        vit = self._get_vit()
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        num_selected = self._get_num_selected()
        layers = self._get_layers()

        with torch.no_grad():
            x = conv_out.reshape(conv_out.shape[0], conv_out.shape[1], -1).permute(0, 2, 1)
            cls_emb = vit.embeddings.class_embedding.unsqueeze(0).unsqueeze(0).to(x.dtype)
            x = torch.cat([cls_emb.expand(x.shape[0], -1, -1), x], dim=1)
            pos_emb = vit.embeddings.position_embedding.weight.to(x.dtype)
            x = x + pos_emb[:x.shape[1]]
            x = vit.pre_layrnorm(x)  # HF CLIP typo preserved
            for layer in layers[:num_selected]:
                x = layer(x, attention_mask=None, causal_attention_mask=None)[0]
            patches = x[:, 1:1 + P, :]
        return patches, gh, gw

    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        proj_dtype = next(self.projector.parameters()).dtype
        with torch.no_grad():
            return self.projector(patches.to(proj_dtype))

    def get_finding_direction(self, finding: str, cf_cache: Any = None) -> torch.Tensor:
        """LLM gradient probing: Yes/No logit difference w.r.t. projected image tokens."""
        from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token

        device = self._device
        embed_layer = self.model.model.embed_tokens
        CONV_MODE = "mistral_instruct"

        yes_ids = self.tokenizer.encode("Yes", add_special_tokens=False)
        no_ids  = self.tokenizer.encode("No",  add_special_tokens=False)
        yes_id, no_id = yes_ids[0], no_ids[0]

        proj_tokens = cf_cache.base_proj_patches if (cf_cache is not None and cf_cache.base_proj_patches.numel() > 0) else None

        if proj_tokens is None:
            # Fallback: raw embed_tokens
            ids = self.tokenizer.encode(finding, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = embed_layer(ids).mean(dim=1)[0].float()
            return emb.cpu().detach()

        prompt = f"Does this chest X-ray show {finding}? Answer Yes or No."
        if getattr(self.model.config, 'mm_use_im_start_end', False):
            from llava.constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
            inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + prompt
        else:
            inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt

        conv = conv_templates[CONV_MODE].copy()
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).to(device)

        img_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
        if len(img_positions) == 0:
            ids = self.tokenizer.encode(finding, add_special_tokens=False, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = embed_layer(ids).mean(dim=1)[0].float()
            return emb.cpu().detach()

        img_pos = img_positions[0].item()
        safe_ids = input_ids[0].clone()
        safe_ids[img_positions] = 0
        with torch.no_grad():
            text_embeds = embed_layer(safe_ids)

        before_emb = text_embeds[:img_pos]
        after_emb  = text_embeds[img_pos + 1:]

        proj_leaf = proj_tokens[0].to(device=device, dtype=before_emb.dtype).detach().requires_grad_(True)
        inputs_embeds = torch.cat([before_emb, proj_leaf, after_emb], dim=0).unsqueeze(0)
        attention_mask = torch.ones(1, inputs_embeds.shape[1], device=device, dtype=torch.long)

        try:
            outputs = self.model(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                use_cache=False, return_dict=True,
            )
            score = (outputs.logits[0, -1, yes_id] - outputs.logits[0, -1, no_id]).float()
            score.backward()
            if proj_leaf.grad is not None:
                direction = F.normalize(proj_leaf.grad.float().mean(dim=0, keepdim=True), dim=-1)[0]
                self.model.zero_grad(set_to_none=True)
                return direction.cpu().detach()
        except Exception as e:
            print(f"         [find_dirs] ERROR for '{finding}': {e}")

        self.model.zero_grad(set_to_none=True)
        ids = self.tokenizer.encode(finding, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = embed_layer(ids).mean(dim=1)[0].float()
        return emb.cpu().detach()

    def generate_report(self, pil_image: Image.Image) -> str:
        from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        device = self._device
        REPORT_PROMPT = (
            "Write a concise, structured chest X-ray radiology report with sections: "
            "Findings and Impression. Use standard radiology language."
        )
        CONV_MODE = "mistral_instruct"

        image_tensor = process_images([pil_image], self.image_processor, self.model.config)
        if isinstance(image_tensor, list):
            image_tensor = [img.to(device, dtype=torch.float16) for img in image_tensor]
        else:
            image_tensor = image_tensor.to(device, dtype=torch.float16)

        if getattr(self.model.config, 'mm_use_im_start_end', False):
            from llava.constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
            inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + REPORT_PROMPT
        else:
            inp = DEFAULT_IMAGE_TOKEN + '\n' + REPORT_PROMPT

        conv = conv_templates[CONV_MODE].copy()
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids, images=image_tensor,
                do_sample=True, temperature=0.2, top_p=0.9,
                max_new_tokens=384, use_cache=True,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def get_attention_weights(self, conv_out: torch.Tensor) -> List[torch.Tensor]:
        vit = self._get_vit()
        layers = self._get_layers()
        num_selected = self._get_num_selected()
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw
        attn_weights_list = []

        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            cls_emb = vit.embeddings.class_embedding.unsqueeze(0).unsqueeze(0).to(x.dtype)
            x = torch.cat([cls_emb.expand(1, -1, -1), x], dim=1)
            pos_emb = vit.embeddings.position_embedding.weight.to(x.dtype)
            x = x + pos_emb[:x.shape[1]]
            x = vit.pre_layrnorm(x)

            for layer in layers[:num_selected]:
                out = layer(x, attention_mask=None, causal_attention_mask=None,
                            output_attentions=True)
                x = out[0]
                aw = out[1]  # (1, num_heads, S, S)
                aw_avg = aw.mean(dim=1).detach().float()
                attn_weights_list.append(aw_avg)

        return attn_weights_list

    def gradcam_forward(self, conv_out: torch.Tensor, K_blocks: int
                        ) -> Tuple[torch.Tensor, List[torch.Tensor], int, int]:
        vit = self._get_vit()
        layers = self._get_layers()
        num_selected = self._get_num_selected()
        gh, gw = conv_out.shape[-2], conv_out.shape[-1]
        P = gh * gw

        with torch.no_grad():
            x = conv_out.reshape(1, conv_out.shape[1], -1).permute(0, 2, 1)
            cls_emb = vit.embeddings.class_embedding.unsqueeze(0).unsqueeze(0).to(x.dtype)
            x = torch.cat([cls_emb.expand(1, -1, -1), x], dim=1)
            pos_emb = vit.embeddings.position_embedding.weight.to(x.dtype)
            x = x + pos_emb[:x.shape[1]]
            x = vit.pre_layrnorm(x)

        K = max(1, min(K_blocks, num_selected))
        start = num_selected - K

        with torch.no_grad():
            for layer in layers[:start]:
                x = layer(x, attention_mask=None, causal_attention_mask=None)[0]

        block_inputs = []
        for layer in layers[start:num_selected]:
            x = x.detach().requires_grad_(True)
            block_inputs.append(x)
            x = layer(x, attention_mask=None, causal_attention_mask=None)[0]

        patches = x[:, 1:1 + P, :]
        proj_dtype = next(self.projector.parameters()).dtype
        projected = self.projector(patches.to(proj_dtype))
        return projected, block_inputs, gh, gw

    def smoothgrad_noisy_conv(self, pil_image: Image.Image, sigma: float) -> torch.Tensor:
        from torchvision import transforms
        img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noise = np.random.randn(*arr.shape).astype(np.float32) * sigma
        arr = np.clip(arr + noise, 0.0, 1.0)
        mean = np.array(CLIP_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std  = np.array(CLIP_STD, dtype=np.float32).reshape(1, 1, 3)
        arr_norm = (arr - mean) / std
        t = torch.from_numpy(arr_norm).permute(2, 0, 1).unsqueeze(0)
        t = t.to(self._device, dtype=torch.float16)
        conv = self.get_patch_embedding_conv()
        expected = conv.weight.dtype
        t_cast = t.to(expected) if t.dtype != expected else t
        with torch.no_grad():
            return conv(t_cast)
