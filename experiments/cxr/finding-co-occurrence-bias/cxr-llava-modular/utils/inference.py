"""Model loading and inference with checkpointing."""
import json
from pathlib import Path

from .extraction import extract_findings

# ================================================================
# LLaMA-2 chat template (needed by CXR-LLaVA-v2)
# ================================================================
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


def run_inference(records, results_json, model_id, batch_save_every=50):
    """
    Run CXR-LLaVA inference on image records with checkpointing.

    Parameters
    ----------
    records : list of dict
        Each must have 'image_path'. All other keys are preserved in output.
    results_json : pathlib.Path
        Where to save final results. Checkpoint uses .checkpoint.json suffix.
    model_id : str
        HuggingFace model identifier.
    batch_save_every : int
        Checkpoint frequency.

    Returns
    -------
    list of dict
        Results in same order as input records, with generated_findings
        and generated_report added.
    """
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    from PIL import Image
    from transformers import AutoModel

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    # Check for checkpoint
    checkpoint_path = results_json.with_suffix('.checkpoint.json')
    done = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            done_list = json.load(f)
        for r in done_list:
            done[r['image_path']] = r
        print(f"Resuming from checkpoint: {len(done)} already processed")

    remaining = [r for r in records if r['image_path'] not in done]
    if not remaining:
        print("All images already processed. Skipping inference.")
        results = [done[r['image_path']] for r in records
                   if r['image_path'] in done]
        results_json.write_text(json.dumps(results, indent=2))
        return results

    total = len(records)
    print(f"Total images: {total}, remaining: {len(remaining)}")
    print(f"Loading CXR-LLaVA: {model_id}")
    print(f"Device: {DEVICE}")

    # Patch for newer transformers
    import transformers.modeling_utils as _mu
    if hasattr(_mu, 'get_total_byte_count'):
        _orig = _mu.get_total_byte_count
        def _patched(model_obj, device_map, hf_quantizer):
            if not hasattr(model_obj, 'all_tied_weights_keys'):
                model_obj.all_tied_weights_keys = {}
            return _orig(model_obj, device_map, hf_quantizer)
        _mu.get_total_byte_count = _patched

    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=TORCH_DTYPE,
        low_cpu_mem_usage=True,
        device_map={"": 0} if DEVICE.type == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.eval()
    if hasattr(model, "llama") and hasattr(model.llama, "config"):
        model.llama.config._attn_implementation = "eager"
    if not getattr(model.tokenizer, 'chat_template', None):
        model.tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE

    print("Model loaded.\n")

    results_list = list(done.values())
    processed = len(done)

    for i, rec in enumerate(remaining):
        processed += 1
        img_path = rec['image_path']
        print(f"[{processed}/{total}] {Path(img_path).name}")

        try:
            pil = Image.open(img_path).convert("RGB")
            with torch.no_grad():
                report = model.write_radiologic_report(
                    image=pil, temperature=0.2, top_p=0.9,
                )
            report = report.strip()
        except Exception as e:
            print(f"  ERROR: {e}")
            report = ""

        gen_findings = extract_findings(report)
        if not gen_findings:
            gen_findings = ["no finding"]

        result = {k: v for k, v in rec.items()}
        result["generated_findings"] = gen_findings
        result["generated_report"] = report
        results_list.append(result)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Checkpoint
        if processed % batch_save_every == 0:
            checkpoint_path.write_text(json.dumps(results_list, indent=2))
            print(f"  Checkpoint saved ({processed}/{total})")

    # Final save — rebuild in original image order
    path_to_result = {r['image_path']: r for r in results_list}
    ordered = [path_to_result[r['image_path']] for r in records
               if r['image_path'] in path_to_result]

    results_json.write_text(json.dumps(ordered, indent=2))
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"\nInference complete. {len(ordered)} results saved to {results_json}")
    return ordered
