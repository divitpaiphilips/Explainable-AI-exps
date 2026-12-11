"""
train_projector.py
==================

Train ONLY the PoolingProjector in customvlm.CustomVLM. Both CT-CLIP vision
tower and Qwen2.5-3B-Instruct LLM are frozen.

Pipeline
--------
  1. Build a unique-volume index from chestctdataset/dataset.json (train split)
     and pair each volume with its full radiology report from
     reports_dataset.json (via get_report_key).
  2. (Phase A, one-time) Cache CTViT patch features to disk for every volume:
     feature_cache/<volume>.npz  shape (24, 24, 24, 512) fp16 ~ 14 MB each.
     This cost is paid once; subsequent epochs are pure projector + LLM forward.
  3. (Phase B) Iterate cached features. For each:
        feats -> projector -> visual_embeds  (1, N_pool, d_llm)
        prompt_prefix_embeds + visual_embeds + prompt_suffix_embeds + report_embeds
        causal-LM cross-entropy loss on the report tokens only.
        Backprop through the projector only.
  4. Save projector state_dict periodically.

Usage
-----
  python train_projector.py --epochs 5 --batch 2 --grad_accum 4 --lr 1e-3

Recommended:
  - Run with --cache_only first to pre-build the feature cache (slow).
  - Then run training without --cache_only (fast, can iterate many epochs).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Local imports
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from customvlm import (
    CTCLIPVisionTower,
    PoolingProjector,
    preprocess_volume_for_ctclip,
    QWEN_REPO,
    SYSTEM_PROMPT,
    USER_PROMPT,
    DATASET_JSON,
    load_ct_volume,
    load_ground_truth_reports,
    get_report_key,
    threedvlm,
)
format_ground_truth_report = threedvlm.format_ground_truth_report

CACHE_DIR    = _THIS_DIR / "feature_cache"
CKPT_DIR     = _THIS_DIR / "projector_ckpts"
LOG_FILE     = _THIS_DIR / "train_log.jsonl"


# ===========================================================================
# Phase A: feature caching
# ===========================================================================
def cache_features_for_split(
    split: str = "train",
    ct_volumes_dir: Optional[str] = None,
    device: str = "cuda:0",
    overwrite: bool = False,
    max_samples: Optional[int] = None,
    allow_display_gpu: bool = False,
) -> List[Tuple[str, str]]:
    """Cache CTViT features per unique volume. Returns list of (volume_name, report_text)."""
    _assert_safe_compute_gpu(torch.device(device), allow_display_gpu=allow_display_gpu)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_JSON) as f:
        dataset = json.load(f)
    items = dataset[split]

    # dedup by volume name; keep first finding-bearing entry
    seen = {}
    for it in items:
        nm = it["name"]
        seen.setdefault(nm, it)
    unique_names = list(seen.keys())
    if max_samples is not None:
        unique_names = unique_names[:max_samples]
    print(f"[cache] {split}: {len(items)} entries -> {len(unique_names)} unique volumes")

    reports_all = load_ground_truth_reports()
    # reports_dataset.json is split-nested: {train: {key: report}, val: {...}, test: {...}}
    if split in reports_all and isinstance(reports_all[split], dict):
        reports = reports_all[split]
    else:
        reports = reports_all
    print(f"[cache] reports lookup: {len(reports)} keys for split={split}")
    pairs: List[Tuple[str, str]] = []

    print("[cache] loading CT-CLIP vision tower ...")
    vit = CTCLIPVisionTower(device=device, dtype=torch.float32)

    t0 = time.time()
    for i, name in enumerate(unique_names):
        rep_key = get_report_key(name)
        if rep_key not in reports:
            continue
        report_text = format_ground_truth_report(reports[rep_key])
        if not report_text.strip():
            continue
        cache_path = CACHE_DIR / f"{Path(name).stem}.npz"
        if cache_path.exists() and not overwrite:
            pairs.append((name, report_text))
            continue
        try:
            vol_hwd = load_ct_volume(name, ct_volumes_dir=ct_volumes_dir)
        except Exception as e:
            print(f"[cache] {name}: load failed: {e}")
            continue
        try:
            vol_t = preprocess_volume_for_ctclip(vol_hwd)               # (1,1,240,480,480)
            with torch.no_grad():
                feats = vit(vol_t)                                      # (1,24,24,24,512)
            feats = feats[0].to(torch.float16).cpu().numpy()
            np.savez_compressed(cache_path, feats=feats)
            pairs.append((name, report_text))
        except Exception as e:
            print(f"[cache] {name}: feature extraction failed: {e}")
            continue
        # progress
        elapsed = time.time() - t0
        rate = (i + 1) / max(elapsed, 1e-3)
        eta = (len(unique_names) - i - 1) / max(rate, 1e-3)
        if (i + 1) % 5 == 0 or i == 0:
            print(f"[cache] {i+1}/{len(unique_names)}  rate={rate:.2f}/s  eta={eta/60:.1f} min  cached={len(pairs)}")
        gc.collect()
        torch.cuda.empty_cache()

    # Save the (name, report) pairs index for the trainer.
    index_path = CACHE_DIR / f"{split}_index.json"
    with open(index_path, "w") as f:
        json.dump(pairs, f, indent=2)
    print(f"[cache] {split} done. {len(pairs)} pairs cached.  index={index_path}")
    return pairs


# ===========================================================================
# Phase B: training dataset / loop
# ===========================================================================
class CachedFeatureDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        name, report = self.pairs[idx]
        f = np.load(CACHE_DIR / f"{Path(name).stem}.npz")["feats"]      # fp16, (24,24,24,512)
        return name, report, torch.from_numpy(f).float()                # to fp32; cast at use


def _build_prompt_segments(tokenizer, device):
    prefix_text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n"
    )
    suffix_text = (
        f"\n{USER_PROMPT}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    suffix_ids = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    return prefix_ids, suffix_ids


def _encode_report(tokenizer, report: str, device, max_len: int = 512) -> torch.Tensor:
    # Append eos so the LM learns to stop.
    text = report.strip() + "<|im_end|>"
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False,
                    truncation=True, max_length=max_len).input_ids[0].to(device)
    return ids


def _train_one_step(model_llm, tokenizer, projector, feats_batch, reports_batch,
                    prefix_ids, suffix_ids, device, max_report_len,
                    attn_entropy_weight: float = 0.0, attn_entropy_last_k: int = 4):
    """
    feats_batch: list of fp32 tensors (24,24,24,512) -- batch dim handled here.
    Returns (loss, n_target_tokens).

    If attn_entropy_weight > 0, requests output_attentions=True and adds a
    sparsity regularizer = -lambda * H(attn) computed on attention rows of
    report-token positions attending to visual-token positions, averaged over
    the last `attn_entropy_last_k` layers. Lower entropy => sharper attention
    => more spatially selective heatmaps at XAI time. Requires eager attention.
    """
    # Project features in batch
    feats = torch.stack(feats_batch, dim=0).to(device, dtype=torch.bfloat16)  # (B,24,24,24,512)
    visual_embeds, _ = projector(feats)                                       # (B,N,d_llm), bf16

    # Build inputs per sample (lengths differ because reports differ).
    embed_layer = model_llm.get_input_embeddings()
    prefix_emb = embed_layer(prefix_ids)                                      # (Lp, d)
    suffix_emb = embed_layer(suffix_ids)                                      # (Ls, d)

    seq_embeds_list = []
    seq_labels_list = []
    Lp = prefix_emb.shape[0]
    Ls = suffix_emb.shape[0]
    Nv = visual_embeds.shape[1]

    for b, report in enumerate(reports_batch):
        report_ids = _encode_report(tokenizer, report, device, max_len=max_report_len)
        report_emb = embed_layer(report_ids)                                  # (Lr, d)
        full_embeds = torch.cat([
            prefix_emb,
            visual_embeds[b],
            suffix_emb,
            report_emb,
        ], dim=0)                                                              # (Lp+Nv+Ls+Lr, d)
        # Labels: -100 everywhere except the report tokens (we want LM loss only on those).
        prefix_labels = torch.full((Lp + Nv + Ls,), -100, dtype=torch.long, device=device)
        labels = torch.cat([prefix_labels, report_ids], dim=0)
        seq_embeds_list.append(full_embeds)
        seq_labels_list.append(labels)

    # Pad to max len in batch.
    max_len = max(e.shape[0] for e in seq_embeds_list)
    d = seq_embeds_list[0].shape[-1]
    B = len(seq_embeds_list)
    inputs = torch.zeros(B, max_len, d, device=device, dtype=torch.bfloat16)
    attn   = torch.zeros(B, max_len, device=device, dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    for b, (e, l) in enumerate(zip(seq_embeds_list, seq_labels_list)):
        L = e.shape[0]
        inputs[b, :L] = e
        attn[b, :L] = 1
        labels[b, :L] = l

    out = model_llm(inputs_embeds=inputs, attention_mask=attn, labels=labels,
                    use_cache=False,
                    output_attentions=(attn_entropy_weight > 0.0))
    loss = out.loss
    n_target = (labels != -100).sum().item()

    if attn_entropy_weight > 0.0 and getattr(out, "attentions", None):
        # out.attentions: tuple of len n_layers, each (B, H, L, L), eager attn only.
        # For each sample, take rows = report-token positions, cols = visual positions,
        # average over the last K layers and heads, compute per-row entropy, sum & mean.
        # NOTE: requesting output_attentions materializes the full (B,H,L,L) softmax
        # for EVERY layer in the forward, which is the dominant memory cost of this
        # path. We only keep gradients flowing through the last K layers; references
        # to the remaining layers are dropped as soon as `out` goes out of scope.
        last_k = max(1, min(attn_entropy_last_k, len(out.attentions)))
        layer_attns = out.attentions[-last_k:]
        ent_terms = []
        Lp_ = prefix_emb.shape[0]; Ls_ = suffix_emb.shape[0]; Nv_ = visual_embeds.shape[1]
        vis_s = Lp_; vis_e = Lp_ + Nv_
        for b in range(B):
            L_b = int(attn[b].sum().item())
            rep_s = Lp_ + Nv_ + Ls_
            if rep_s >= L_b:
                continue
            stacked = torch.stack([la[b, :, rep_s:L_b, vis_s:vis_e].mean(dim=0).float()
                                   for la in layer_attns], dim=0)            # (K, R, V)
            a = stacked.mean(dim=0)                                          # (R, V)
            a = a / (a.sum(dim=-1, keepdim=True) + 1e-9)
            ent = -(a * (a + 1e-12).log()).sum(dim=-1)                       # (R,)
            ent_terms.append(ent.mean())
            del stacked, a, ent
        if ent_terms:
            loss = loss + attn_entropy_weight * torch.stack(ent_terms).mean()
        del layer_attns, ent_terms
    # Drop the model output container so every tensor not retained by the loss
    # graph (logits, unused-layer attentions, hidden states) is freed now rather
    # than at the next Python GC cycle.
    del out
    return loss, n_target


def _assert_safe_compute_gpu(device: torch.device, allow_display_gpu: bool = False,
                             display_mem_threshold_mib: int = 40):
    """Refuse to run on the GPU that actually drives the desktop (Xorg/gnome).

    Running heavy CUDA workloads on the display GPU is the classic cause of
    Xid 8 ("GPU stopped processing") hangs that wedge the whole machine.

    Subtlety: on this box Xorg *binds* a tiny stub context (~4 MiB) to EVERY
    GPU, so merely "has a graphics process" is not enough to identify the real
    display GPU. The actual display GPU additionally hosts the compositor
    (gnome-shell) and a much larger Xorg framebuffer (tens of MiB). We therefore
    flag a GPU only when its total graphics memory exceeds a small threshold,
    which cleanly separates the display GPU from the bound-but-idle stubs.
    """
    if device.type != "cuda":
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        import pynvml  # bundled with recent nvidia drivers / nvidia-ml-py
        pynvml.nvmlInit()
        try:
            # torch's device index is remapped by CUDA_VISIBLE_DEVICES, so it does
            # NOT line up with NVML's global index. Match by UUID instead.
            handle = None
            try:
                torch_uuid = str(torch.cuda.get_device_properties(idx).uuid)
                count = pynvml.nvmlDeviceGetCount()
                for i in range(count):
                    h = pynvml.nvmlDeviceGetHandleByIndex(i)
                    nvml_uuid = pynvml.nvmlDeviceGetUUID(h)
                    if isinstance(nvml_uuid, bytes):
                        nvml_uuid = nvml_uuid.decode("utf-8", "ignore")
                    if torch_uuid and torch_uuid.replace("GPU-", "") in nvml_uuid:
                        handle = h
                        break
            except Exception:
                handle = None
            if handle is None:
                # Fall back to NVML index (best effort when no devices are hidden).
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            procs = pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle)
            # Sum graphics memory; ignore the bare Xorg stub that NVML reports on
            # every bound GPU. usedGpuMemory may be None for some procs.
            total_gfx_mib = 0.0
            names = []
            for p in procs:
                mem = getattr(p, "usedGpuMemory", None)
                if mem:
                    total_gfx_mib += mem / (1024 * 1024)
                try:
                    names.append(pynvml.nvmlSystemGetProcessName(p.pid).decode("utf-8", "ignore"))
                except Exception:
                    names.append(str(p.pid))
            is_display = total_gfx_mib >= display_mem_threshold_mib
            if is_display:
                msg = (f"[guard] CUDA device cuda:{idx} is the DISPLAY GPU: "
                       f"{len(procs)} graphics process(es) using {total_gfx_mib:.0f} MiB "
                       f"({', '.join(names) or 'unknown'}). Running compute here risks "
                       f"an Xid-8 GPU hang that requires a reboot.")
                if allow_display_gpu:
                    print(msg + " Continuing because --allow_display_gpu was set.")
                else:
                    raise RuntimeError(
                        msg + " Pick a clean GPU via CUDA_VISIBLE_DEVICES "
                        "(with CUDA_DEVICE_ORDER=PCI_BUS_ID), or pass "
                        "--allow_display_gpu to override.")
            else:
                print(f"[guard] cuda:{idx} graphics memory={total_gfx_mib:.0f} MiB "
                      f"(<{display_mem_threshold_mib} MiB stub) -- safe for compute.")
        finally:
            pynvml.nvmlShutdown()
    except RuntimeError:
        raise
    except Exception as e:
        # NVML missing/unavailable: warn but don't block.
        print(f"[guard] could not verify GPU display state ({e}); proceeding without the check.")


def train(args):
    device = torch.device(args.device)
    _assert_safe_compute_gpu(device, allow_display_gpu=args.allow_display_gpu)

    # Load index of cached pairs
    index_path = CACHE_DIR / f"{args.split}_index.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"{index_path} not found. Run with --cache_only first to build the cache."
        )
    pairs = [tuple(x) for x in json.loads(index_path.read_text())]
    pairs = [(n, r) for n, r in pairs if (CACHE_DIR / f"{Path(n).stem}.npz").exists()]
    print(f"[train] usable cached samples: {len(pairs)}")

    # Train/val split (just hold out a few for loss tracking)
    n_val = min(20, len(pairs) // 20)
    val_pairs = pairs[:n_val]
    tr_pairs  = pairs[n_val:]
    print(f"[train] train={len(tr_pairs)}  val={len(val_pairs)}")

    train_ds = CachedFeatureDataset(tr_pairs)
    val_ds   = CachedFeatureDataset(val_pairs)
    def collate(batch):
        names, reports, feats = zip(*batch)
        return list(names), list(reports), list(feats)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              collate_fn=collate, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            collate_fn=collate, num_workers=0)

    # Load LLM. NOTE: training uses SDPA (memory efficient); inference uses eager
    # so cross-attention can be extracted for XAI. Different attn impls produce
    # the SAME forward outputs to within numerics, so the trained projector is
    # transferable.
    print(f"[train] loading LLM {QWEN_REPO} ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(QWEN_REPO, trust_remote_code=True)
    # If we use attention-entropy regularization we need eager attention to expose
    # attention weights; otherwise SDPA is faster and memory cheaper.
    attn_impl = "eager" if args.attn_entropy_weight > 0.0 else "sdpa"
    print(f"[train]   attn_implementation = {attn_impl}")
    llm = AutoModelForCausalLM.from_pretrained(
        QWEN_REPO, dtype=torch.bfloat16, attn_implementation=attn_impl,
        trust_remote_code=True,
    ).to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    # Gradient checkpointing must be enabled in train mode.
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.enable_input_require_grads()
    llm.train()  # checkpointing only fires in train mode; weights are still frozen
    d_llm = int(llm.config.hidden_size)
    print(f"[train]   d_llm={d_llm}")

    # Projector
    projector = PoolingProjector(512, d_llm).to(device, dtype=torch.bfloat16)
    if args.resume and Path(args.resume).exists():
        sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
        projector.load_state_dict(sd)
        print(f"[train]   resumed projector from {args.resume}")
    n_params = sum(p.numel() for p in projector.parameters())
    print(f"[train]   projector params: {n_params/1e6:.2f} M")

    # Optimizer (only projector)
    opt = torch.optim.AdamW(projector.parameters(), lr=args.lr, weight_decay=0.0)
    n_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps))

    prefix_ids, suffix_ids = _build_prompt_segments(tokenizer, device)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    if LOG_FILE.exists() and not args.resume:
        LOG_FILE.unlink()

    global_step = 0
    for epoch in range(args.epochs):
        projector.train()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        running_n = 0
        micro_in_window = 0          # micro-batches accumulated since last opt.step()
        t0 = time.time()
        for step, (names, reports, feats) in enumerate(train_loader):
            # Forward + backward are guarded together: an OOM in EITHER must not
            # crash the run and must leave the optimizer/graph in a clean state.
            try:
                loss, n_tgt = _train_one_step(
                    llm, tokenizer, projector, feats, reports,
                    prefix_ids, suffix_ids, device, args.max_report_len,
                    attn_entropy_weight=args.attn_entropy_weight,
                    attn_entropy_last_k=args.attn_entropy_last_k,
                )
                (loss / args.grad_accum).backward()
                loss_val = float(loss.detach())
            except torch.cuda.OutOfMemoryError as e:
                # Drop any partial graph/activations, reset the accumulation
                # window so we never apply a half-filled gradient step.
                print(f"[train] OOM on step {step}, skipping. {e}")
                loss = None
                opt.zero_grad(set_to_none=True)
                micro_in_window = 0
                gc.collect()
                torch.cuda.empty_cache()
                continue

            running += loss_val * n_tgt
            running_n += n_tgt
            micro_in_window += 1
            # Free the autograd-tracked tensors from this micro-batch immediately
            # so peak VRAM doesn't drift upward across the accumulation window.
            del loss

            if micro_in_window == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                micro_in_window = 0
            if (step + 1) % args.log_every == 0:
                avg = running / max(running_n, 1)
                lr_now = sched.get_last_lr()[0]
                elapsed = time.time() - t0
                print(f"[ep{epoch} step{step+1}/{len(train_loader)}] loss={avg:.4f} lr={lr_now:.2e} ({(step+1)/elapsed:.2f} it/s)")
                with open(LOG_FILE, "a") as f:
                    f.write(json.dumps({"epoch": epoch, "step": step+1, "loss": avg,
                                        "lr": lr_now, "global_step": global_step}) + "\n")
                running = 0.0
                running_n = 0

        # Flush any leftover gradients from a partial accumulation window so the
        # epoch's last few micro-batches still contribute (and aren't carried over).
        if micro_in_window > 0:
            torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            micro_in_window = 0

        # Validation
        projector.eval()
        with torch.no_grad():
            v_loss, v_n = 0.0, 0
            for names, reports, feats in val_loader:
                try:
                    l, n = _train_one_step(
                        llm, tokenizer, projector, feats, reports,
                        prefix_ids, suffix_ids, device, args.max_report_len,
                        attn_entropy_weight=args.attn_entropy_weight,
                        attn_entropy_last_k=args.attn_entropy_last_k,
                    )
                    v_loss += float(l) * n
                    v_n += n
                    del l
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
            val_loss = v_loss / max(v_n, 1)
        # Reclaim validation activations before the next training epoch.
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[ep{epoch}] VAL loss={val_loss:.4f}  (n_target={v_n})")
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps({"epoch": epoch, "val_loss": val_loss}) + "\n")

        # Save
        ckpt_path = CKPT_DIR / f"projector_ep{epoch:02d}.pt"
        torch.save({"state_dict": projector.state_dict(),
                    "epoch": epoch, "val_loss": val_loss,
                    "config": vars(args)}, ckpt_path)
        latest = CKPT_DIR / "projector_latest.pt"
        torch.save({"state_dict": projector.state_dict()}, latest)
        print(f"[ep{epoch}] saved {ckpt_path}  and  {latest}")


# ===========================================================================
# CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_only", action="store_true",
                    help="Only build the feature cache and exit.")
    ap.add_argument("--overwrite_cache", action="store_true")
    ap.add_argument("--cache_max_samples", type=int, default=None,
                    help="Cap number of volumes to cache (smoke testing).")
    ap.add_argument("--split", default="train")
    ap.add_argument("--ct_volumes_dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_report_len", type=int, default=384)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--attn_entropy_weight", type=float, default=0.0,
                    help="Weight on attention-entropy regularizer for sharper, more localized cross-attention. "
                         "Recommended: 0.01-0.05. Requires eager attention (slower, more memory).")
    ap.add_argument("--attn_entropy_last_k", type=int, default=4,
                    help="Apply entropy regularizer on attention from the last K LLM layers.")
    ap.add_argument("--allow_display_gpu", action="store_true",
                    help="Override the safety guard that refuses to train on a GPU "
                         "with an attached display server (Xorg). Not recommended: "
                         "running compute on the display GPU can cause Xid-8 hangs.")
    args = ap.parse_args()

    if args.cache_only:
        cache_features_for_split(args.split, args.ct_volumes_dir, args.device,
                                 overwrite=args.overwrite_cache,
                                 max_samples=args.cache_max_samples,
                                 allow_display_gpu=args.allow_display_gpu)
    else:
        # Ensure cache exists; build any missing.
        idx = CACHE_DIR / f"{args.split}_index.json"
        if not idx.exists():
            print("[main] cache index missing -- building cache first.")
            cache_features_for_split(args.split, args.ct_volumes_dir, args.device,
                                     overwrite=args.overwrite_cache,
                                     max_samples=args.cache_max_samples,
                                     allow_display_gpu=args.allow_display_gpu)
        train(args)


if __name__ == "__main__":
    main()
