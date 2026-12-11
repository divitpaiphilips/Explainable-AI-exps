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

# >>>>>>>>>>>>>>>>>>>>>>>>>>
# BLIP-MIMIC-CXR (model + processor)
from transformers import BlipProcessor, BlipForConditionalGeneration
# <<<<<<<<<<<<<<<<<<<<<<<<<<

# Metrics
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import single_meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score


# -------------------------------
# JSONL Reader
# -------------------------------
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


# -------------------------------
# Extract Reference Text from "conversation"
# -------------------------------
def extract_reference_from_conversation(obj: Dict[str, Any]) -> Optional[str]:
    conv = obj.get("conversation")
    if not isinstance(conv, list):
        return None
    # Prefer the first assistant-like turn
    for turn in conv:
        if isinstance(turn, dict) and turn.get("from", "").lower() in {"gpt", "assistant", "ref", "reference"}:
            val = turn.get("value", "")
            if isinstance(val, str) and val.strip():
                return val.strip()
    # Fallback: if there's any 'value' string, take the last one
    for turn in reversed(conv):
        val = turn.get("value")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


# -------------------------------
# Prompt Builder
# -------------------------------
def build_prompt() -> str:
    # BLIP-MIMIC-CXR is a caption model, not instruction-following.
    # Use empty string for unconditional generation, or a simple caption starter.
    # Empty works best for pure image-to-text medical models.
    return ""


# -------------------------------
# Normalize Text
# -------------------------------
def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


# -------------------------------
# Per-sample Metrics
# -------------------------------
def compute_bleu_scores(ref: str, hyp: str) -> Dict[str, float]:
    cc = SmoothingFunction()
    ref_tokens = nltk.word_tokenize(ref)
    hyp_tokens = nltk.word_tokenize(hyp)
    scores = {}
    for n, weights in [
        (1, (1.0,)),
        (2, (0.5, 0.5)),
        (3, (1/3, 1/3, 1/3)),
        (4, (0.25, 0.25, 0.25, 0.25)),
    ]:
        scores[f"bleu{n}"] = sentence_bleu(
            [ref_tokens], hyp_tokens, weights=weights, smoothing_function=cc.method3
        )
    return scores


def compute_rouge_scores(ref: str, hyp: str) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    s = scorer.score(ref, hyp)
    return {
        "rouge1": s["rouge1"].fmeasure,
        "rouge2": s["rouge2"].fmeasure,
        "rougeL": s["rougeL"].fmeasure,
    }


def compute_meteor(ref: str, hyp: str) -> float:
    ref_tokens = nltk.word_tokenize(ref)
    hyp_tokens = nltk.word_tokenize(hyp)
    return single_meteor_score(ref_tokens, hyp_tokens)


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
            P, R, F1 = bert_score(hyps, refs, model_type=model_type, num_layers=num_layers, device=device, lang="en", verbose=False)
        else:
            P, R, F1 = bert_score(hyps, refs, model_type=model_type, device=device, lang="en", verbose=False)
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
    try:
        from radgraph import F1RadGraph
        scorer = F1RadGraph(reward_level="partial")
        mean_f1, *_ = scorer(hyps=hyps, refs=refs)
        return float(mean_f1)
    except Exception as e:
        print(f"RadGraph F1 computation failed: {e}")
        return None


# -------------------------------
# Load image helper
# -------------------------------
def load_image(path: Path) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# -------------------------------
# BLIP Inference (single image) — keeps original function name to avoid pipeline changes
# -------------------------------
def generate_report_llava(
    model,
    processor,  # BLIP requires a processor
    pil_image: Image.Image,
    device: torch.device,
    max_new_tokens: int = 384,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    """
    Use BLIP-MIMIC-CXR (encoder-decoder) to generate a report:
    processor encodes (image, prompt) -> model.generate -> decode to text.
    """
    model.eval()
    with torch.no_grad():
        prompt = build_prompt()
        # For BLIP unconditional generation, pass image only if prompt is empty
        if prompt:
            inputs = processor(images=pil_image, text=prompt, return_tensors="pt")
        else:
            inputs = processor(images=pil_image, return_tensors="pt")
        # move tensors to device
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)

        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        text = processor.decode(output_ids[0], skip_special_tokens=True)
    return text.strip()


# -------------------------------
# Main
# -------------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate BLIP-MIMIC-CXR on MIMIC_TEST JSONL (single-image per study).")
    parser.add_argument("--model-id", type=str, required=True,
                        help="Hugging Face repo or local path for BLIP-MIMIC-CXR (e.g., adibvafa/BLIP-MIMIC-CXR).")
    parser.add_argument("--dataset-root", type=str, default="local/DATASET_NEED_TO_BE_INFERENCE/MIMIC_TEST")
    parser.add_argument("--images-subdir", type=str, default="images",
                        help="Subdirectory under dataset-root where images are stored.")
    parser.add_argument("--test-jsonl", type=str, default=None,
                        help="If set, overrides dataset-root/test.jsonl")
    parser.add_argument("--output-csv", type=str, default="local/blipmimiccxrtest/blipmimiccxrop/blipmimiccxr_predictions_metrics.csv")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--limit", type=int, default=0, help="If >0, only evaluate the first N samples (debug).")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID to use (default: 0).")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    images_dir = (dataset_root / args.images_subdir).resolve()
    test_jsonl = Path(args.test_jsonl).expanduser().resolve() if args.test_jsonl else (dataset_root / "test.jsonl")

    assert images_dir.exists(), f"Images dir not found: {images_dir}"
    assert test_jsonl.exists(), f"test.jsonl not found: {test_jsonl}"

    # Device + dtype
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
        gpu_name = torch.cuda.get_device_name(args.gpu)
        gpu_mem = torch.cuda.get_device_properties(args.gpu).total_memory / (1024**3)
        print(f"\n{'='*60}")
        print(f"Using GPU {args.gpu}: {gpu_name}")
        print(f"GPU Memory: {gpu_mem:.1f} GB")
        print(f"{'='*60}\n")
    else:
        device = torch.device("cpu")
        print("\nUsing CPU (no GPU available)\n")
    if args.dtype == "float16":
        torch_dtype = torch.float16
    elif args.dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32

    # Load model + processor (BLIP-MIMIC-CXR)
    print(f"Loading model: {args.model_id}")
    print("Downloading/loading BLIP-MIMIC-CXR (this may take a few minutes on first run)...")
    processor = BlipProcessor.from_pretrained(args.model_id)
    model = BlipForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    print(f"Model loaded successfully on {device}")

    # Read dataset
    data = read_jsonl(test_jsonl)
    if args.limit and args.limit > 0:
        data = data[: args.limit]

    total_samples = len(data)
    print(f"\n{'='*60}")
    print(f"Total samples to process: {total_samples}")
    print(f"{'='*60}\n")

    # Storage
    rows = []
    refs_all, hyps_all = [], []
    processed_count = 0
    skipped_count = 0

    for idx, obj in enumerate(tqdm(data, desc="Inference Progress", unit="sample", dynamic_ncols=True)):
        study_id = str(obj.get("id") or obj.get("study_id") or f"row_{len(rows)}")

        # Image path from 'image'
        image_name = obj.get("image")
        if not isinstance(image_name, str):
            skipped_count += 1
            tqdm.write(f"[{idx+1}/{total_samples}] Skipped: {study_id} - No image path")
            continue
        image_path = (images_dir / image_name).resolve()
        if not image_path.exists():
            # Try absolute or relative fallback
            image_path2 = Path(image_name).expanduser().resolve()
            if image_path2.exists():
                image_path = image_path2
            else:
                skipped_count += 1
                tqdm.write(f"[{idx+1}/{total_samples}] Skipped: {study_id} - Image not found")
                continue

        # Reference text from conversation
        ref_text = extract_reference_from_conversation(obj)
        if not ref_text:
            skipped_count += 1
            tqdm.write(f"[{idx+1}/{total_samples}] Skipped: {study_id} - No reference text")
            continue

        # Load image
        img = load_image(image_path)
        if img is None:
            skipped_count += 1
            tqdm.write(f"[{idx+1}/{total_samples}] Skipped: {study_id} - Failed to load image")
            continue

        # Generate report (BLIP-based; function name unchanged for pipeline compatibility)
        hyp_text = generate_report_llava(
            model,
            processor,  # BLIP needs a processor
            img,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        # Normalize for metrics
        ref_norm = normalize_text(ref_text)
        hyp_norm = normalize_text(hyp_text)

        # Per-sample metrics
        bleu = compute_bleu_scores(ref_norm, hyp_norm)
        rouge = compute_rouge_scores(ref_norm, hyp_norm)
        meteor = compute_meteor(ref_norm, hyp_norm)

        row = {
            "study_id": study_id,
            "image_path": str(image_path),
            "reference_report": ref_text,
            "generated_report": hyp_text,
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
        refs_all.append(ref_norm)
        hyps_all.append(hyp_norm)
        processed_count += 1
        tqdm.write(f"[{idx+1}/{total_samples}] Processed: {study_id} | BLEU-4: {bleu['bleu4']:.4f} | ROUGE-L: {rouge['rougeL']:.4f}")

    print(f"\n{'='*60}")
    print(f"Inference Complete!")
    print(f"Processed: {processed_count} | Skipped: {skipped_count} | Total: {total_samples}")
    print(f"{'='*60}\n")

    # Save per-sample CSV
    df = pd.DataFrame(rows)
    out_csv = Path(args.output_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved per-sample results: {out_csv}")

    # Free GPU memory before BERTScore computation
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()
    print("Cleared GPU memory, computing BERTScore...")

    # Corpus-level BERTScores
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if len(refs_all) and len(hyps_all):
        print("Computing BERTScore with bert-base-uncased...")
        bert_base = compute_bertscore_batch(refs_all, hyps_all, "bert-base-uncased", device_str)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("Computing BERTScore with Bio_ClinicalBERT (on CPU)...")
        bert_clinical = compute_bertscore_batch(refs_all, hyps_all, "emilyalsentzer/Bio_ClinicalBERT", "cpu", num_layers=12)

        print("Computing BERTScore with BioBERT (on CPU)...")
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
    # Ensure NLTK resources available (safe to re-call)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")
    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download("omw-1.4")

    main()