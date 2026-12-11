#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import re

import torch
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np

# LLaVA imports
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates

# Metrics
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import single_meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

# RadGraph (optional - will handle if not installed)
try:
    from radgraph import F1RadGraph
    RADGRAPH_AVAILABLE = True
except ImportError:
    RADGRAPH_AVAILABLE = False
    print("Warning: radgraph not installed. RadGraph F1 will be skipped.")


# -------------------------------
# JSONL Reader
# -------------------------------
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


# -------------------------------
# Extract Reference Text
# -------------------------------
def extract_reference_from_conversation(obj: Dict[str, Any]) -> Optional[str]:
    conv = obj.get("conversation")
    if not isinstance(conv, list):
        return None
    for turn in conv:
        if isinstance(turn, dict) and turn.get("from", "").lower() in {"assistant", "gpt", "ref"}:
            val = turn.get("value", "")
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


# -------------------------------
# Normalize Text
# -------------------------------
def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


# -------------------------------
# Metrics
# -------------------------------
def compute_bleu_scores(ref: str, hyp: str) -> Dict[str, float]:
    cc = SmoothingFunction()
    ref_tokens = nltk.word_tokenize(ref)
    hyp_tokens = nltk.word_tokenize(hyp)
    return {
        "bleu1": sentence_bleu([ref_tokens], hyp_tokens, weights=(1.0,), smoothing_function=cc.method3),
        "bleu2": sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5), smoothing_function=cc.method3),
        "bleu3": sentence_bleu([ref_tokens], hyp_tokens, weights=(1/3, 1/3, 1/3), smoothing_function=cc.method3),
        "bleu4": sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25,)*4, smoothing_function=cc.method3),
    }


def compute_rouge_scores(ref: str, hyp: str) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(ref, hyp)
    return {k: v.fmeasure for k, v in scores.items()}


def compute_meteor(ref: str, hyp: str) -> float:
    return single_meteor_score(nltk.word_tokenize(ref), nltk.word_tokenize(hyp))


# -------------------------------
# BERTScore (corpus level)
# -------------------------------
def compute_bertscore_batch(
    refs: List[str],
    hyps: List[str],
    model_type: str,
    device: str,
    num_layers: int = None,
) -> Dict[str, float]:
    try:
        if num_layers:
            P, R, F1 = bert_score_fn(hyps, refs, model_type=model_type, num_layers=num_layers, device=device, lang="en", verbose=False)
        else:
            P, R, F1 = bert_score_fn(hyps, refs, model_type=model_type, device=device, lang="en", verbose=False)
        return {
            "precision": float(P.mean().item()),
            "recall": float(R.mean().item()),
            "f1": float(F1.mean().item()),
        }
    except Exception as e:
        print(f"BERTScore computation failed for {model_type}: {e}")
        return {"precision": np.nan, "recall": np.nan, "f1": np.nan}


# -------------------------------
# Optional: RadGraph F1
# -------------------------------
def try_radgraph_f1(refs: List[str], hyps: List[str]) -> Optional[float]:
    """
    Attempts to compute RadGraph F1 using the radgraph package.
    If not available or API differs, returns None.
    """
    if not RADGRAPH_AVAILABLE:
        print("RadGraph not available, skipping...")
        return None
    try:
        scorer = F1RadGraph(reward_level="partial")
        # F1RadGraph expects (hyps, refs) and returns (mean_reward, rewards_list, hypothesis_annotations, reference_annotations)
        mean_f1, *_ = scorer(hyps=hyps, refs=refs)
        return float(mean_f1)
    except Exception as e:
        print(f"RadGraph F1 computation failed: {e}")
        return None


# -------------------------------
# Load Image
# -------------------------------
def load_image(path: Path) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# -------------------------------
# LLaVA-Med Inference
# -------------------------------
def generate_report_llava(
    model,
    tokenizer,
    image_processor,
    pil_image: Image.Image,
    conv_mode: str,
    device: torch.device,
    max_new_tokens: int = 384,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    """
    LLaVA-Med inference using manual autoregressive generation to avoid compatibility issues.
    """
    model.eval()

    # Process image
    image_tensor = process_images([pil_image], image_processor, model.config)
    if isinstance(image_tensor, list):
        image_tensor = [img.to(device, dtype=torch.float16) for img in image_tensor]
    else:
        image_tensor = image_tensor.to(device, dtype=torch.float16)

    # Build conversation
    prompt = (
        "Write a concise, structured chest X-ray radiology report with sections: "
        "Findings and Impression. Use standard radiology language."
    )

    # Add image token
    if model.config.mm_use_im_start_end:
        inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + prompt
    else:
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)
    prompt_text = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)

    with torch.no_grad():
        # Use model's prepare_inputs_labels_for_multimodal to get proper embeddings
        attention_mask = torch.ones_like(input_ids)

        (
            input_ids_mm,
            position_ids,
            attention_mask_mm,
            past_key_values,
            inputs_embeds,
            labels
        ) = model.prepare_inputs_labels_for_multimodal(
            input_ids,
            None,  # position_ids
            attention_mask,
            None,  # past_key_values
            None,  # labels
            image_tensor
        )

        # Manual autoregressive generation
        generated_ids = []
        past = None

        for step in range(max_new_tokens):
            if step == 0:
                # First step: use inputs_embeds
                outputs = model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask_mm,
                    past_key_values=None,
                    use_cache=True,
                    return_dict=True,
                )
            else:
                # Subsequent steps: use just the last token
                last_token_id = torch.tensor([[generated_ids[-1]]], device=device, dtype=torch.long)
                new_attention_mask = torch.cat([
                    attention_mask_mm,
                    torch.ones((1, len(generated_ids)), device=device, dtype=attention_mask_mm.dtype)
                ], dim=1)

                outputs = model(
                    input_ids=last_token_id,
                    attention_mask=new_attention_mask,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )

            past = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

            # Apply temperature and sampling
            if temperature > 0:
                logits = logits / temperature
                # Top-p sampling
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above top_p
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')

                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
            else:
                next_token = torch.argmax(logits, dim=-1).item()

            generated_ids.append(next_token)

            # Stop if EOS token
            if next_token == tokenizer.eos_token_id:
                break

        output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return output


# -------------------------------
# Main
# -------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--dataset-root", type=str, default="DATASET_NEED_TO_BE_INFERENCE/MIMIC_TEST")
    parser.add_argument("--images-subdir", type=str, default="images")
    parser.add_argument("--output-csv", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to process")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load model using LLaVA's loader
    model_name = get_model_name_from_path(args.model_id)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_id,
        model_base=None,
        model_name=model_name,
        device_map=f"cuda:{args.gpu}" if device.type == "cuda" else "cpu",
    )

    # Determine conversation mode
    if "mistral" in model_name.lower():
        conv_mode = "mistral_instruct"
    elif "llama-2" in model_name.lower():
        conv_mode = "llava_llama_2"
    elif "v1.6" in model_name.lower() or "34b" in model_name.lower():
        conv_mode = "chatml_direct"
    elif "v1" in model_name.lower():
        conv_mode = "llava_v1"
    else:
        conv_mode = "llava_v0"

    print(f"Using conversation mode: {conv_mode}")

    dataset_root = Path(args.dataset_root)
    images_dir = dataset_root / args.images_subdir
    test_jsonl = dataset_root / "test.jsonl"

    data = read_jsonl(test_jsonl)
    if args.limit:
        data = data[:args.limit]

    # Storage
    rows = []
    refs_all, hyps_all = [], []

    for obj in tqdm(data, desc="Inference"):
        image_path = images_dir / obj["image"]
        ref = extract_reference_from_conversation(obj)
        if not image_path.exists() or not ref:
            continue

        img = load_image(image_path)
        if img is None:
            continue

        hyp = generate_report_llava(model, tokenizer, image_processor, img, conv_mode, device)

        ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)

        # Compute per-sample metrics
        bleu = compute_bleu_scores(ref_n, hyp_n)
        rouge = compute_rouge_scores(ref_n, hyp_n)
        meteor = compute_meteor(ref_n, hyp_n)

        # Store for batch metrics later
        study_id = str(obj.get("id") or obj.get("study_id") or f"row_{len(rows)}")
        refs_all.append(ref_n)
        hyps_all.append(hyp_n)

        # Store report row with per-sample metrics
        row = {
            "study_id": study_id,
            "image_path": str(image_path),
            "reference_report": ref,
            "generated_report": hyp,
            "bleu1": bleu["bleu1"],
            "bleu2": bleu["bleu2"],
            "bleu3": bleu["bleu3"],
            "bleu4": bleu["bleu4"],
            "rouge1": rouge["rouge1"],
            "rouge2": rouge["rouge2"],
            "rougeL": rouge["rougeL"],
            "meteor": meteor,
        }
        rows.append(row)

    # Save per-sample CSV
    df = pd.DataFrame(rows)
    out_csv = Path(args.output_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved per-sample results: {out_csv}")

    # Free GPU memory before BERTScore computation
    del model
    del tokenizer
    del image_processor
    torch.cuda.empty_cache()
    import gc
    gc.collect()
    print("Cleared GPU memory, computing BERTScore...")

    # Corpus-level BERTScores
    device_str = "cuda" if device.type == "cuda" else "cpu"
    if len(refs_all) and len(hyps_all):
        print("Computing BERTScore with bert-base-uncased...")
        bert_base = compute_bertscore_batch(refs_all, hyps_all, "bert-base-uncased", device_str)
        torch.cuda.empty_cache()

        print("Computing BERTScore with Bio_ClinicalBERT (on CPU)...")
        # ClinicalBERT has 12 layers (like BERT-base)
        bert_clinical = compute_bertscore_batch(refs_all, hyps_all, "emilyalsentzer/Bio_ClinicalBERT", "cpu", num_layers=12)

        print("Computing BERTScore with BioBERT (on CPU)...")
        # BioBERT also has 12 layers
        bert_biobert = compute_bertscore_batch(refs_all, hyps_all, "dmis-lab/biobert-base-cased-v1.1", "cpu", num_layers=12)

        print("Computing RadGraph F1...")
        radgraph_f1 = try_radgraph_f1(refs_all, hyps_all)
    else:
        bert_base = bert_clinical = bert_biobert = {"precision": np.nan, "recall": np.nan, "f1": np.nan}
        radgraph_f1 = np.nan

    # Aggregate & print corpus metrics
    def avg(col): return float(np.mean(df[col])) if len(df) and col in df else float("nan")

    corpus = {
        "N_samples": int(len(df)),
        "BLEU-1": avg("bleu1"),
        "BLEU-2": avg("bleu2"),
        "BLEU-3": avg("bleu3"),
        "BLEU-4": avg("bleu4"),
        "ROUGE-1_F": avg("rouge1"),
        "ROUGE-2_F": avg("rouge2"),
        "ROUGE-L_F": avg("rougeL"),
        "METEOR": avg("meteor"),
        "BERTScore_base_F1": float(bert_base["f1"]) if bert_base["f1"] == bert_base["f1"] else np.nan,
        "BERTScore_ClinicalBERT_F1": float(bert_clinical["f1"]) if bert_clinical["f1"] == bert_clinical["f1"] else np.nan,
        "BERTScore_BioBERT_F1": float(bert_biobert["f1"]) if bert_biobert["f1"] == bert_biobert["f1"] else np.nan,
        "RadGraph_F1": float(radgraph_f1) if isinstance(radgraph_f1, (int, float)) else np.nan,
    }

    print("\n==== Corpus-level Metrics ====")
    for k, v in corpus.items():
        if isinstance(v, float) and (v == v):  # not NaN
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    # Save summary JSON
    summary_path = out_csv.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    nltk.download("punkt", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    main()