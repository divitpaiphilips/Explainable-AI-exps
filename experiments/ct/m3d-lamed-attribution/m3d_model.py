"""
M3D-LaMed-Phi-3-4B wrapper.

Loads the HF model, exposes the operations the grounding pipeline needs:

    - generate_report(image_pt)
    - segment(image_pt, finding_name)          # native seg head, ceiling
    - encode_images(image_pt)                  # (1, 256, llm_dim)
    - forward_logprob(image_pt, target_text,   # for IG / Grad-CAM / occlusion
                       want_attentions=False,
                       visual_tokens_override=None)

Architecture constants are validated in __init__ against the loaded model so
the rest of the pipeline can index visual positions safely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Architecture constants (from M3D-LaMed-Phi-3-4B)
# ---------------------------------------------------------------------------
M3D_LAMED_REPO = "GoodBaiBai88/M3D-LaMed-Phi-3-4B"
IMAGE_TOKEN    = "<im_patch>"
TARGET_SHAPE   = (32, 256, 256)            # (D, H, W) the model expects
PROJ_GRID      = (4, 8, 8)                 # visual-token grid after mm_projector
N_VISUAL       = PROJ_GRID[0] * PROJ_GRID[1] * PROJ_GRID[2]   # 256
VIT_GRID       = (8, 16, 16)               # 3D ViT patch grid (last block)
N_VIT          = VIT_GRID[0] * VIT_GRID[1] * VIT_GRID[2]      # 2048
# Visual tokens are spliced into the LLM input AFTER BOS.
# Layout: [BOS, vis_0, ..., vis_255, prompt..., target...]
VIS_POS_START  = 1
VIS_POS_END    = 1 + N_VISUAL


@dataclass
class ForwardOut:
    logp_target: torch.Tensor                # scalar, summed log-prob of target tokens
    target_slice: Tuple[int, int]            # [start, end) range in seq for target
    attentions: Optional[Tuple[torch.Tensor, ...]] = None
    per_token_logp: Optional[torch.Tensor] = None


class M3DLaMed:
    """Single-file wrapper. Loads in __init__, holds tokenizer + model."""

    def __init__(self,
                 device: str = "cuda",
                 dtype: torch.dtype = torch.float16,
                 model_repo: str = M3D_LAMED_REPO,
                 force_eager_attention: bool = True,
                 low_cpu_mem: bool = True):
        # Hardware note: Quadro RTX 5000 (Turing TU104) supports fp16 in
        # hardware but NOT bfloat16. fp16 keeps the 3.8B Phi-3 weights at
        # ~7.6 GB so a backward pass still fits in the 16 GB budget.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        self.dtype  = dtype
        self.image_token = IMAGE_TOKEN

        print(f"[m3d] loading tokenizer from {model_repo}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_repo, model_max_length=512, padding_side="right",
            use_fast=False, trust_remote_code=True,
        )

        print(f"[m3d] loading model from {model_repo} (dtype={dtype}, low_cpu_mem={low_cpu_mem})")
        load_kwargs = dict(
            trust_remote_code=True,
            device_map=None,
            low_cpu_mem_usage=low_cpu_mem,
            dtype=dtype,
        )
        self.model = AutoModelForCausalLM.from_pretrained(model_repo, **load_kwargs)
        self.model = self.model.to(self.device).eval()

        # transformers 5.0's .generate() passes `logits_to_keep` (and a few other
        # new kwargs) into model.forward. M3D's custom LamedPhi3ForCausalLM.forward
        # was written for older transformers and rejects unknown kwargs.
        # Wrap forward so it silently drops kwargs the real signature doesn't accept.
        self._patch_forward_accept_unknown_kwargs()

        if force_eager_attention:
            self._force_eager_attention()

        # Validate architecture once so we fail loudly here, not deep in a method.
        self._validate_arch()
        torch.cuda.empty_cache()

    # ---------- one-time setup helpers -----------------------------------
    def _patch_forward_accept_unknown_kwargs(self) -> None:
        import inspect as _inspect
        fwd = self.model.forward
        try:
            sig = _inspect.signature(fwd)
        except (TypeError, ValueError):
            return
        params = sig.parameters
        has_var_kw = any(p.kind is _inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw:
            return
        allowed = set(params.keys())

        def _safe_forward(*args, _orig=fwd, _allowed=allowed, **kwargs):
            kwargs = {k: v for k, v in kwargs.items() if k in _allowed}
            return _orig(*args, **kwargs)

        self.model.forward = _safe_forward

    def _force_eager_attention(self) -> None:
        """SDPA/flash silently drop output_attentions; rollout / attn x grad
        need eager. Set the flag on the outer + Phi3 configs, and rebind
        each layer's attention class if the eager class is available."""
        for cfg_owner in (self.model, self._lamed_model(), self._phi_model()):
            if cfg_owner is None:
                continue
            cfg = getattr(cfg_owner, "config", None)
            if cfg is not None:
                cfg._attn_implementation = "eager"
        phi = self._phi_model()
        if phi is not None and hasattr(phi, "layers"):
            try:
                from transformers.models.phi3 import modeling_phi3 as _mp
                eager_cls = getattr(_mp, "Phi3Attention", None)
            except Exception:
                eager_cls = None
            for layer in phi.layers:
                if not hasattr(layer, "self_attn"):
                    continue
                attn = layer.self_attn
                cfg = getattr(attn, "config", None)
                if cfg is not None:
                    cfg._attn_implementation = "eager"
                if eager_cls is not None and attn.__class__ is not eager_cls:
                    try:
                        attn.__class__ = eager_cls
                    except TypeError:
                        pass
        print("[m3d] forced eager attention")

    def _validate_arch(self) -> None:
        lamed = self._lamed_model()
        if lamed is None or not hasattr(lamed, "vision_tower"):
            raise RuntimeError("M3DLaMed: cannot find vision_tower on loaded model.")
        try:
            vt = lamed.vision_tower.vision_tower
            n_blocks = len(vt.blocks)
            print(f"[m3d] 3D ViT blocks: {n_blocks}")
        except Exception as e:
            raise RuntimeError(
                f"M3DLaMed: failed accessing lamed.vision_tower.vision_tower.blocks: {e!r}")
        phi = self._phi_model()
        if phi is None or not hasattr(phi, "layers"):
            raise RuntimeError("M3DLaMed: cannot locate Phi3Model.layers via module walk.")
        print(f"[m3d] Phi3 decoder layers: {len(phi.layers)}")

    # ---------- module accessors -----------------------------------------
    def _walk(self, want_attr: str, max_depth: int = 5):
        """Walk `.model` chain looking for the first node that has `want_attr`."""
        cur = self.model
        for _ in range(max_depth):
            if hasattr(cur, want_attr):
                return cur
            nxt = getattr(cur, "model", None)
            if nxt is None or nxt is cur:
                return None
            cur = nxt
        return None

    def _phi_model(self):
        """The Phi3Model with .layers attribute (deepest level)."""
        return self._walk("layers")

    def _lamed_model(self):
        """The LamedPhi3Model with .vision_tower attribute."""
        return self._walk("vision_tower")

    # Back-compat alias used by methods file.
    def _base(self):
        return self._phi_model()

    def vit(self):
        return self._lamed_model().vision_tower.vision_tower

    # ---------- public ops -----------------------------------------------
    def encode_images(self, image_pt: torch.Tensor) -> torch.Tensor:
        """image_pt: (1, 1, 32, 256, 256). Returns (1, 256, llm_hidden)."""
        return self.model.encode_images(image_pt.to(self.device, dtype=self.dtype))

    def encode_images_fine(self, image_pt: torch.Tensor) -> torch.Tensor:
        """Per-patch projected embeddings at the FULL ViT grid, WITHOUT the
        projector's spatial pooling. Returns (1, N_VIT, llm_hidden) =
        (1, 2048, 3072) laid out on VIT_GRID = (8, 16, 16).

        `encode_images` runs the `SpatialPoolingProjector`, which avg-pools the
        2048 ViT patches 8x down to 256 tokens (PROJ_GRID 4x8x8) *before* the
        linear projection. That pooling is the reason the native cosine
        grounding map is only (4,8,8) and cannot tightly cover a lesion.

        Because the projector's MLP (`mm_projector.projector`) is applied
        independently per token, we can run that SAME MLP on the un-pooled ViT
        patches to obtain a projected LLM-space embedding for every patch,
        giving an 8x finer (8,16,16) grounding map. Not wrapped in no_grad so
        callers (e.g. Grad-CAM) can backprop through the ViT.
        """
        lamed = self._lamed_model()
        image_dev = image_pt.to(self.device, dtype=self.dtype)
        feats = lamed.get_vision_tower()(image_dev)        # (1, N_VIT, vit_dim)
        return lamed.mm_projector.projector(feats)         # (1, N_VIT, llm_hidden)

    @torch.no_grad()
    def generate_report(self,
                        image_pt: torch.Tensor,
                        question: str = "Can you provide a detailed radiology report "
                                        "describing the findings in this chest CT volume?",
                        max_new_tokens: int = 256,
                        do_sample: bool = False) -> str:
        """Greedy by default so the report (and downstream XAI) is reproducible."""
        image_pt = image_pt.to(self.device, dtype=self.dtype)
        prompt = self.image_token * N_VISUAL + question
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
        if do_sample:
            gen_kwargs.update(top_p=0.9, temperature=1.0)
        gen = self.model.generate(image_pt, input_ids, **gen_kwargs)
        # Use sentencepiece-aware joining: convert_ids_to_tokens preserves the
        # ▁ word-start marker; batch_decode/clean_up_tokenization_spaces of
        # the Phi-3 slow tokenizer can produce spurious mid-word spaces.
        tokens = self.tokenizer.convert_ids_to_tokens(
            gen[0].tolist(), skip_special_tokens=True)
        text = "".join(t.replace("\u2581", " ") for t in tokens)
        return text.strip()

    @torch.no_grad()
    def segment(self,
                image_pt: torch.Tensor,
                finding_name: str,
                threshold: float = 0.5,
                do_sample: bool = True,
                max_new_tokens: int = 256,
                top_p: float = 0.9,
                temperature: float = 1.0,
                max_retries: int = 6) -> Tuple[np.ndarray, np.ndarray, str]:
        """Native segmentation head. Returns (mask_bool[D,H,W], prob[D,H,W], reply_text).

        Prompt + decoding mirror the M3D quickstart. Sampling is on by default
        because greedy decoding sometimes stops before the model emits the [SEG]
        token, which crashes the seg head (torch.cat on empty list). On that
        failure we retry with a higher temperature; if all retries fail we
        return a zero mask + a warning string instead of raising.
        """
        image_pt = image_pt.to(self.device, dtype=self.dtype)
        # Try a sequence of prompt phrasings; the M3D seg head was trained on
        # M3D-Seg / M3D-RefSeg referring expressions, so some phrasings work
        # better than others for novel (CT-RATE pathology) vocabulary.
        prompts = [
            f"What is {finding_name} in this image? Please output the segmentation mask.",
            f"Please segment the {finding_name} in this image.",
            f"Can you segment the {finding_name} in this image?",
        ]
        D, H, W = TARGET_SHAPE

        last_err = None
        last_text = ""
        temp = float(temperature)
        for attempt in range(max_retries):
            question = prompts[attempt % len(prompts)]
            prompt = self.image_token * N_VISUAL + question
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
            # min_new_tokens=2 dodges an upstream M3D bug: if generate produces
            # zero tokens, modeling_m3d_lamed.generate() does
            # `torch.cat(last_tensors[1:], dim=1)` on an empty list and raises
            # ValueError. Forcing at least 2 new tokens means last_tensors has
            # length >= 3, so [1:] has length >= 2.
            gen_kwargs = dict(seg_enable=True, max_new_tokens=max_new_tokens,
                              min_new_tokens=2,
                              do_sample=do_sample)
            if do_sample:
                gen_kwargs.update(top_p=top_p, temperature=temp)
            try:
                gen, seg_logit = self.model.generate(image_pt, input_ids, **gen_kwargs)
            except (ValueError, RuntimeError) as e:
                msg = str(e)
                if "non-empty list" in msg or "torch.cat" in msg:
                    last_err = e
                    temp = min(temp * 1.3, 2.0)
                    do_sample = True
                    continue
                raise
            tokens = self.tokenizer.convert_ids_to_tokens(
                gen[0].tolist(), skip_special_tokens=True)
            last_text = "".join(t.replace("\u2581", " ") for t in tokens).strip()
            if seg_logit.ndim == 5:
                logit_np = seg_logit.float()[0, 0].cpu().numpy()
            elif seg_logit.ndim == 4:
                logit_np = seg_logit.float()[0].cpu().numpy()
            else:
                raise RuntimeError(f"Unexpected seg_logit shape {tuple(seg_logit.shape)}")
            # M3D sets logits[no_seg_ids] = -inf when no [SEG] token is emitted
            # — detect that *silent* failure and retry.
            if not np.isfinite(logit_np).any() or logit_np.max() == -np.inf:
                temp = min(temp * 1.3, 2.0)
                do_sample = True
                continue
            prob = 1.0 / (1.0 + np.exp(-logit_np))
            return (prob >= float(threshold)), prob.astype(np.float32), last_text

        # All retries failed: model never emitted [SEG] for this prompt + scan.
        zero = np.zeros((D, H, W), dtype=np.float32)
        warn_text = (f"<no [SEG] token emitted after {max_retries} retries; "
                     f"last_err={type(last_err).__name__ if last_err else None}; "
                     f"last_text={last_text[:80]!r}>")
        return zero.astype(bool), zero, warn_text

    # ---------- low-level: log-prob with custom visual tokens -------------
    def _build_inputs_embeds(self,
                             visual_tokens: torch.Tensor,    # (1, 256, llm_hidden)
                             target_text: str,
                             question: str
                             ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], torch.Tensor]:
        prompt = self.image_token * N_VISUAL + question + " "
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        target_ids = self.tokenizer(target_text, return_tensors="pt",
                                     add_special_tokens=False).input_ids.to(self.device)
        full_ids = torch.cat([prompt_ids, target_ids], dim=1)
        phi = self._phi_model()
        if hasattr(phi, "get_input_embeddings"):
            embed = phi.get_input_embeddings()
        else:
            embed = phi.embed_tokens
        text_emb = embed(full_ids).to(visual_tokens.dtype)
        inputs_embeds = torch.cat(
            [text_emb[:, :1, :],
             visual_tokens,
             text_emb[:, 1 + N_VISUAL:, :]],
            dim=1,
        )
        seq_len = inputs_embeds.shape[1]
        target_len = target_ids.shape[1]
        target_slice = (seq_len - target_len, seq_len)
        attn_mask = torch.ones(1, seq_len, device=self.device, dtype=torch.long)
        # `full_ids` and `text_emb` are not needed downstream; let GC reclaim.
        del full_ids, text_emb, prompt_ids
        return inputs_embeds, attn_mask, target_slice, target_ids

    def forward_logprob(self,
                        image_pt: Optional[torch.Tensor],
                        target_text: str,
                        question: str = "Describe the chest CT finding.",
                        want_attentions: bool = False,
                        visual_tokens_override: Optional[torch.Tensor] = None,
                        no_grad: bool = True,
                        target_token_slice: Optional[Tuple[int, int]] = None,
                        attr_leaf_inputs: bool = False,
                        ) -> ForwardOut:
        """
        Teacher-forced forward: compute sum log p(target | image, prompt).

        Pass `visual_tokens_override` (shape (1, 256, llm_hidden)) to ablate /
        zero / interpolate the visual tokens — used by IG, occlusion, attn-grad.
        Pass `image_pt` instead and we will compute them.

        `no_grad=True` for the attention-only paths; set False for gradient-based
        methods (and use `torch.enable_grad()` around the call).

        `target_token_slice=(a, b)` restricts the scored log-prob to target
        tokens [a:b] (relative to the start of the target). Used to focus
        attribution on the disease keyword instead of the whole finding
        sentence. The returned `target_slice` is the *absolute* sequence slice
        of the scored tokens so attention-based methods average over the
        right rows.

        `attr_leaf_inputs=True` makes `inputs_embeds` a graph leaf that requires
        grad (and forces grad mode). This guarantees the returned per-layer
        `attentions` are connected to the autograd graph so a caller can take
        `torch.autograd.grad(logp_target, attentions)` — needed by Chefer-style
        attention x gradient relevance. It is independent of whether the model
        params are frozen. Do NOT combine with a `visual_tokens_override` that
        you want gradients to flow back through (it detaches the inputs).
        """
        if visual_tokens_override is None:
            assert image_pt is not None, "Need image_pt or visual_tokens_override"
            with torch.no_grad():
                visual = self.encode_images(image_pt)
        else:
            visual = visual_tokens_override
        if attr_leaf_inputs:
            no_grad = False
        inputs_embeds, attn_mask, t_slice, target_ids = self._build_inputs_embeds(
            visual, target_text, question)

        if attr_leaf_inputs:
            # Make the LLM input a leaf requiring grad so every downstream
            # attention map is connected to the autograd graph (Chefer).
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)

        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            phi = self._phi_model()
            out = phi(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                output_attentions=want_attentions,
                return_dict=True,
            )
            s, e = t_slice
            # Optional sub-span: restrict to disease tokens within the target.
            if target_token_slice is not None:
                a, b = target_token_slice
                tgt_len = e - s
                a = max(0, min(tgt_len, int(a)))
                b = max(a, min(tgt_len, int(b)))
                if b > a:
                    s_sub, e_sub = s + a, s + b
                else:
                    s_sub, e_sub = s, e
            else:
                s_sub, e_sub = s, e
            # lm_head is position-wise, so slice the hidden states to the target
            # positions BEFORE projecting to vocab. This avoids materialising a
            # (1, seq_len, vocab) logits tensor (and its autograd graph for the
            # gradient methods) over the whole prompt — a large memory saving on
            # a 32k-vocab model when the report context is long.
            hs = out.last_hidden_state[:, s_sub - 1: e_sub - 1, :]
            pred_logits = self.model.lm_head(hs)
            log_probs = F.log_softmax(pred_logits.float(), dim=-1)
            gold = target_ids[:, s_sub - s: e_sub - s]
            per_tok = log_probs.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
            scalar = per_tok.sum()

        attentions_out = tuple(out.attentions) if want_attentions and out.attentions is not None else None
        # Drop the heavy hidden-state tensor as soon as we are done with it.
        try:
            out.last_hidden_state = None
        except AttributeError:
            pass
        per_tok_cpu = per_tok.detach().float().cpu()
        del log_probs, gold, pred_logits, hs, inputs_embeds, attn_mask
        return ForwardOut(
            logp_target=scalar,
            target_slice=(s_sub, e_sub),
            attentions=attentions_out,
            per_token_logp=per_tok_cpu,
        )

    def enable_grad_checkpointing(self) -> None:
        """Optional: enable activation checkpointing on the Phi3 stack to halve
        peak activation memory during backward (IG / Grad-CAM / Attn x Grad).
        Safe to call even without grad-based methods."""
        for p in self.model.parameters():
            p.requires_grad_(False)
        phi = self._phi_model()
        if phi is not None and hasattr(phi, "gradient_checkpointing_enable"):
            try:
                phi.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                phi.gradient_checkpointing_enable()

    def free(self) -> None:
        """Aggressive cleanup hook for callers between heavy iterations."""
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Tokenizer offset helper (for matching finding text spans back to LLM tokens)
# ---------------------------------------------------------------------------
def char_span_to_token_span(tokenizer, text: str,
                            char_start: int, char_end: int
                            ) -> Optional[Tuple[int, int]]:
    """Best-effort char→token mapping for the slow Phi-3 SentencePiece tokenizer.

    The slow tokenizer doesn't expose offset_mapping; we fall back to
    incrementally tokenizing prefixes. O(len(text)) per call, fine for
    per-finding use.
    """
    if char_start < 0 or char_end > len(text) or char_start >= char_end:
        return None
    prefix_a = text[:char_start]
    prefix_b = text[:char_end]
    ids_a = tokenizer(prefix_a, add_special_tokens=False).input_ids
    ids_b = tokenizer(prefix_b, add_special_tokens=False).input_ids
    if len(ids_b) <= len(ids_a):
        return None
    return (len(ids_a), len(ids_b))
