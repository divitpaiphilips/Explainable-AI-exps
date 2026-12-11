"""
Explanation Engine for the CXR 4-XAI Agent.

Generates textual explanations of heatmaps by combining:
  - Heatmap spatial analysis (activation statistics)
  - Population statistics (positive vs negative comparisons)
  - XAI method descriptions (what each method reveals)
  - Anatomical validation (does the activation make sense?)
  - Normal comparison (how does this differ from a healthy image?)

Uses Azure OpenAI to generate natural-language narratives grounded
in the actual heatmap data and medical knowledge.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np

from agent import knowledge_base as kb
from agent.stats_context import (
    get_finding_stats,
    build_positive_context,
    build_negative_context,
    build_comparison_context,
)


# ── Heatmap spatial analysis helpers ──────────────────────────


def analyze_heatmap_spatial(heatmap_array: np.ndarray) -> Dict:
    """
    Extract spatial statistics from a heatmap numpy array.

    Returns a dict with:
      - mean_activation: float
      - max_activation: float
      - activation_area_percent: float (% of image above 50% threshold)
      - peak_location: (row_frac, col_frac) as fraction of image dimensions
      - peak_quadrant: str (e.g., "upper-left", "lower-right")
      - spatial_distribution: str (e.g., "focal", "diffuse", "bilateral")
      - intensity_histogram: list of 5 bin counts
    """
    h, w = heatmap_array.shape[:2]
    # If 3-channel, take the max across channels
    if heatmap_array.ndim == 3:
        arr = heatmap_array.max(axis=2).astype(np.float32)
    else:
        arr = heatmap_array.astype(np.float32)

    # Normalize to [0, 1]
    lo, hi = arr.min(), arr.max()
    if hi - lo > 1e-12:
        norm = (arr - lo) / (hi - lo)
    else:
        norm = np.zeros_like(arr)

    mean_act = float(norm.mean())
    max_act = float(norm.max())

    # Activation area: fraction above 50% threshold
    threshold = 0.5
    active_mask = norm > threshold
    activation_area = float(active_mask.sum()) / (h * w) * 100.0

    # Peak location
    peak_idx = np.unravel_index(norm.argmax(), norm.shape)
    peak_row_frac = peak_idx[0] / h
    peak_col_frac = peak_idx[1] / w

    # Quadrant
    v = "upper" if peak_row_frac < 0.5 else "lower"
    horiz = "left" if peak_col_frac < 0.5 else "right"
    quadrant = f"{v}-{horiz}"

    # Spatial distribution analysis
    if activation_area < 5.0:
        distribution = "focal"
    elif activation_area < 20.0:
        distribution = "moderate"
    else:
        distribution = "diffuse"

    # Check for bilateral pattern (activation on both sides)
    left_act = norm[:, :w // 2].mean()
    right_act = norm[:, w // 2:].mean()
    if left_act > 0.1 and right_act > 0.1:
        ratio = min(left_act, right_act) / max(left_act, right_act)
        if ratio > 0.5:
            distribution = "bilateral-symmetric"
        elif ratio > 0.25:
            distribution = "bilateral-asymmetric"

    # Intensity histogram (5 bins)
    hist, _ = np.histogram(norm.flatten(), bins=5, range=(0.0, 1.0))
    histogram = [int(x) for x in hist]

    return {
        "mean_activation": round(mean_act, 4),
        "max_activation": round(max_act, 4),
        "activation_area_percent": round(activation_area, 2),
        "peak_location": (round(peak_row_frac, 3), round(peak_col_frac, 3)),
        "peak_quadrant": quadrant,
        "spatial_distribution": distribution,
        "intensity_histogram": histogram,
    }


def _quadrant_to_anatomy(quadrant: str) -> str:
    """Map image quadrant to rough anatomical region."""
    mapping = {
        "upper-left": "right upper lung zone / right clavicle area (radiographic left)",
        "upper-right": "left upper lung zone / left clavicle area (radiographic right)",
        "lower-left": "right lower lung / right costophrenic angle (radiographic left)",
        "lower-right": "left lower lung / left costophrenic angle / cardiac apex (radiographic right)",
    }
    return mapping.get(quadrant, quadrant)


# Mapping from finding to expected quadrant(s) — used for smarter validation
_FINDING_QUADRANTS: Dict[str, set] = {
    "cardiomegaly": {"lower-left", "lower-right"},
    "enlarged cardiomediastinum": {"upper-left", "upper-right"},
    "pleural effusion": {"lower-left", "lower-right"},
    "edema": {"lower-left", "lower-right", "upper-left", "upper-right"},
    "consolidation": {"lower-left", "lower-right", "upper-left", "upper-right"},
    "pneumonia": {"lower-left", "lower-right", "upper-left", "upper-right"},
    "atelectasis": {"lower-left", "lower-right"},
    "pneumothorax": {"upper-left", "upper-right"},
    "lung opacity": {"lower-left", "lower-right", "upper-left", "upper-right"},
    "lung lesion": {"lower-left", "lower-right", "upper-left", "upper-right"},
    "fracture": {"upper-left", "upper-right", "lower-left", "lower-right"},
    "support devices": {"upper-left", "upper-right", "lower-left", "lower-right"},
    "pleural other": {"lower-left", "lower-right"},
    "no finding": {"upper-left", "upper-right", "lower-left", "lower-right"},
}


def _has_real_spatial_stats(spatial_stats: Dict) -> bool:
    """Check if spatial stats contain real data vs. placeholder zeros."""
    return (spatial_stats.get("max_activation", 0) > 0
            or spatial_stats.get("activation_area_percent", 0) > 0)


# ── Explanation generation ────────────────────────────────────


def generate_heatmap_explanation(
    finding: str,
    method: str,
    spatial_stats: Dict,
    is_positive: bool = True,
) -> str:
    """
    Generate a textual explanation of a heatmap WITHOUT calling Azure OpenAI.
    Uses template-based generation for fast, deterministic explanations.
    """
    method_info = kb.XAI_METHODS.get(method, {})
    method_name = method_info.get("full_name", method)
    how_to_read = method_info.get("how_to_read", "")
    stats = get_finding_stats(finding)
    has_spatial = _has_real_spatial_stats(spatial_stats)

    lines = [f"### {method_name} — {finding}", ""]

    # Method interpretation (always shown)
    lines.append(f"**What this method reveals:** {how_to_read}")
    lines.append("")

    # Spatial analysis — only if real data is available
    if has_spatial:
        area = spatial_stats["activation_area_percent"]
        distribution = spatial_stats["spatial_distribution"]
        quadrant = spatial_stats["peak_quadrant"]
        anatomy = _quadrant_to_anatomy(quadrant)

        lines.append(f"**Activation pattern:** {distribution.capitalize()} activation "
                     f"covering ~{area:.1f}% of the image. "
                     f"Peak activation is in the {quadrant} quadrant "
                     f"({anatomy}).")
        lines.append("")

    if stats:
        if is_positive:
            expected = stats.get("heatmap_expectation_positive", "")
            lines.append(f"**Expected pattern for {finding}:** {expected}")
            lines.append("")

            # Validation — use quadrant mapping for smarter check
            if has_spatial:
                quadrant = spatial_stats.get("peak_quadrant", "")
                expected_quads = _FINDING_QUADRANTS.get(finding.lower(), set())
                if not expected_quads or quadrant in expected_quads:
                    lines.append(
                        f"**Validation:** ✅ The activation is **anatomically consistent** "
                        f"with the expected region for {finding.lower()} "
                        f"({stats.get('anatomical_region', '')}).")
                else:
                    lines.append(
                        f"**Validation:** The peak activation is in the {quadrant} "
                        f"quadrant. {finding} is typically associated with the "
                        f"{stats.get('anatomical_region', '')}. The model may be "
                        f"using correlated features or the finding may span "
                        f"multiple regions.")
            else:
                lines.append(
                    f"**Anatomical region:** {stats.get('anatomical_region', 'N/A')}. "
                    f"The heatmap should show activation in this area if the model "
                    f"is correctly identifying {finding.lower()}.")
            lines.append("")

            # Comparison to normal
            lines.append(f"**Normal comparison:** In a healthy patient, "
                         f"{stats.get('description_negative', 'no abnormality is present')} "
                         f"This image instead shows: "
                         f"{stats.get('description_positive', finding.lower())}")
        else:
            expected = stats.get("heatmap_expectation_negative", "")
            lines.append(f"**Expected pattern (true negative):** {expected}")
            lines.append("")

            if has_spatial:
                area = spatial_stats["activation_area_percent"]
                if area < 15.0:
                    lines.append(
                        f"**True negative validation:** ✅ Low activation "
                        f"({area:.1f}% coverage) is consistent with the absence "
                        f"of {finding.lower()}.")
                else:
                    lines.append(
                        f"**Note:** The heatmap shows {area:.1f}% activation. "
                        f"This may reflect the model examining the relevant anatomy "
                        f"during its assessment rather than detecting the condition.")
            else:
                lines.append(
                    f"**Assessment:** The model did not detect {finding.lower()}. "
                    f"In a true negative, heatmap activation over the "
                    f"{stats.get('anatomical_region', 'relevant region').lower()} "
                    f"should be low and diffuse.")

    lines.append("")
    lines.append("*AI-generated explanation — clinical correlation recommended.*")
    return "\n".join(lines)


def generate_llm_explanation(
    finding: str,
    method: str,
    spatial_stats: Dict,
    report: str,
    is_positive: bool = True,
) -> str:
    """
    Generate a rich textual explanation using Azure OpenAI.
    Falls back to template-based explanation if Azure is unavailable.
    """
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")

    if not api_key or not endpoint or not deployment:
        return generate_heatmap_explanation(finding, method, spatial_stats, is_positive)

    method_info = kb.XAI_METHODS.get(method, {})
    stats = get_finding_stats(finding)

    # Build context for the LLM
    context_parts = [
        f"Finding: {finding}",
        f"Detection Status: {'POSITIVE (detected)' if is_positive else 'NEGATIVE (not detected)'}",
        f"XAI Method: {method_info.get('full_name', method)}",
        f"Method Description: {method_info.get('plain_english', '')}",
        f"How to Read: {method_info.get('how_to_read', '')}",
        f"",
        f"Heatmap Spatial Statistics:",
        f"  - Mean activation: {spatial_stats.get('mean_activation', 'N/A')}",
        f"  - Max activation: {spatial_stats.get('max_activation', 'N/A')}",
        f"  - Active area: {spatial_stats.get('activation_area_percent', 'N/A')}% of image",
        f"  - Peak location: {spatial_stats.get('peak_quadrant', 'N/A')} quadrant",
        f"  - Spatial distribution: {spatial_stats.get('spatial_distribution', 'N/A')}",
        f"  - Anatomical region (approximate): {_quadrant_to_anatomy(spatial_stats.get('peak_quadrant', ''))}",
    ]

    if stats:
        context_parts.extend([
            f"",
            f"Population Statistics for {finding}:",
            f"  - Prevalence: {stats.get('prevalence_percent', 'N/A')}%",
            f"  - Key Metric: {stats.get('key_metric', 'N/A')}",
            f"  - Positive range: {stats.get('positive_range', 'N/A')}",
            f"  - Negative range: {stats.get('negative_range', 'N/A')}",
            f"  - Expected heatmap (positive): {stats.get('heatmap_expectation_positive', 'N/A')}",
            f"  - Expected heatmap (negative): {stats.get('heatmap_expectation_negative', 'N/A')}",
            f"  - Anatomical region: {stats.get('anatomical_region', 'N/A')}",
            f"  - Positive description: {stats.get('description_positive', 'N/A')}",
            f"  - Negative description: {stats.get('description_negative', 'N/A')}",
        ])

    if report:
        context_parts.extend([
            f"",
            f"AI Radiology Report:",
            report[:1500],
        ])

    system_prompt = (
        "You are a radiologist AI assistant. Generate a clear, concise explanation "
        "of a chest X-ray heatmap visualization. Your explanation should:\n"
        "1. Describe what the heatmap activation pattern shows\n"
        "2. Validate whether the activation is anatomically appropriate for the finding\n"
        "3. Compare the image to what a normal (disease-free) X-ray would show\n"
        "4. Reference population statistics to contextualize the finding\n"
        "5. If the finding is NOT detected, explain the true negative analysis\n\n"
        "Use markdown formatting. Be concise but thorough. Include a validation "
        "verdict (✅ consistent or ⚠️ review recommended). "
        "Always remind that AI findings require clinical correlation."
    )

    url = (
        f"{endpoint}/openai/deployments/{deployment}"
        f"/chat/completions?api-version={api_version}"
    )

    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(context_parts)},
        ],
        "temperature": 0.2,
        "max_completion_tokens": 1024,
    }

    headers = {
        "Content-Type": "application/json",
        "api-key": api_key,
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()

        body = resp.json()
        content = (
            body.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        return content or generate_heatmap_explanation(finding, method, spatial_stats, is_positive)

    except Exception:
        return generate_heatmap_explanation(finding, method, spatial_stats, is_positive)


# ── Visual (GPT-4o Vision) explanation ────────────────────────


_VISUAL_SYSTEM_PROMPT = """\
You are a radiology AI assistant helping a radiologist understand and trust \
an AI model's chest X-ray analysis. You will receive two images:

1. The original chest X-ray
2. A heatmap overlay showing where the AI model focused its attention \
   for a specific clinical finding, generated using a specific XAI \
   (Explainable AI) method.

Your job is to write a clear, easy-to-understand explanation that gives the \
radiologist confidence in the model's performance. Structure your response \
EXACTLY as follows:

## Where to Look for {finding}
Start by explaining where on a chest X-ray this finding is normally assessed. \
Describe the anatomical landmarks a radiologist would typically examine. \
Keep it conversational — assume the reader is a radiologist who knows anatomy \
but wants confirmation of what the AI looked at.

## Key Indicators
Describe the visual signs and indicators of this finding on a chest X-ray. \
What would a radiologist look for? What makes it different from normal?

## What the Heatmap Shows
Look at the heatmap overlay image. Describe where the bright/warm regions are. \
Explain whether this matches the expected anatomical location for this finding. \
If it does, emphasize that the model is looking in the right place. \
This is the confidence-building part.

## Report Correlation
Reference the relevant portion of the AI-generated report. Show how the \
report's text matches what the heatmap highlights. This connects the dots \
between the written report and the visual evidence.

## Normal vs. This Patient
Briefly compare: what would a normal patient look like in this region vs. \
what this image shows. Use population statistics if provided.

IMPORTANT GUIDELINES:
- Write in plain, accessible language. Avoid excessive jargon.
- Be confident but honest — if the heatmap focus seems off, say so gently.
- Keep each section to 2-4 sentences.
- End with a single line: "AI-generated explanation — clinical correlation recommended."
- Do NOT use the technical name of the XAI method in the explanation. \
  Just refer to it as "the model's attention" or "the heatmap".
"""


def generate_visual_explanation(
    finding: str,
    method: str,
    xray_b64: str,
    heatmap_b64: str,
    report: str,
    is_positive: bool = True,
) -> str:
    """
    Generate a radiologist-friendly explanation using GPT-4o vision.

    Sends both the original X-ray and the heatmap overlay to the LLM
    so it can visually assess where the model focused.

    Args:
        finding: Clinical finding name (e.g., "Cardiomegaly")
        method: XAI method key (e.g., "vit_gradcam")
        xray_b64: Base64-encoded original X-ray image (JPEG/PNG)
        heatmap_b64: Base64-encoded heatmap overlay image (PNG)
        report: The AI-generated radiology report text
        is_positive: Whether this finding was detected

    Returns:
        Markdown-formatted explanation string
    """
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    # Allow a separate vision deployment; fall back to the default one
    deployment = os.environ.get(
        "AZURE_OPENAI_VISION_DEPLOYMENT",
        os.environ.get("AZURE_OPENAI_DEPLOYMENT", ""),
    )
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")

    if not api_key or not endpoint or not deployment:
        return ("⚠️ Azure OpenAI is not configured. Please set "
                "AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and "
                "AZURE_OPENAI_DEPLOYMENT (or AZURE_OPENAI_VISION_DEPLOYMENT) "
                "environment variables.")

    method_info = kb.XAI_METHODS.get(method, {})
    stats = get_finding_stats(finding)

    # Build the user message with context + images
    context_lines = [
        f"**Finding:** {finding}",
        f"**Detection status:** {'Detected (positive)' if is_positive else 'Not detected (negative)'}",
        f"**XAI Method used:** {method_info.get('full_name', method)}",
        "",
    ]

    if report:
        # Include just the report (truncated for token safety)
        context_lines.append(f"**AI-Generated Report:**\n{report[:2000]}")
        context_lines.append("")

    if stats:
        context_lines.extend([
            f"**Population Statistics:**",
            f"- Prevalence: {stats.get('prevalence_percent', 'N/A')}%",
            f"- Anatomical region: {stats.get('anatomical_region', 'N/A')}",
            f"- In a positive patient: {stats.get('description_positive', 'N/A')}",
            f"- In a normal patient: {stats.get('description_negative', 'N/A')}",
            f"- Positive range: {stats.get('positive_range', 'N/A')}",
            f"- Normal range: {stats.get('negative_range', 'N/A')}",
            "",
        ])

    context_lines.append(
        "Below are two images:\n"
        "1. The original chest X-ray\n"
        "2. The heatmap overlay showing where the AI model focused for this finding\n\n"
        "Please generate the explanation following the structure in your instructions."
    )

    system_prompt = _VISUAL_SYSTEM_PROMPT.replace("{finding}", finding)

    user_content = [
        {"type": "text", "text": "\n".join(context_lines)},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{xray_b64}", "detail": "high"},
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{heatmap_b64}", "detail": "high"},
        },
    ]

    url = (
        f"{endpoint}/openai/deployments/{deployment}"
        f"/chat/completions?api-version={api_version}"
    )

    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.3,
        "max_completion_tokens": 1500,
    }

    headers = {
        "Content-Type": "application/json",
        "api-key": api_key,
    }

    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()

        body = resp.json()
        content = (
            body.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        return content or "No explanation was generated. Please try again."

    except httpx.HTTPStatusError as e:
        return (f"⚠️ Azure OpenAI returned an error (HTTP {e.response.status_code}). "
                f"This may mean the deployment doesn't support vision. "
                f"Set AZURE_OPENAI_VISION_DEPLOYMENT to a GPT-4o deployment name.")
    except Exception as e:
        return f"⚠️ Could not generate visual explanation: {e}"


def generate_finding_explanation(
    finding: str,
    method_stats: Dict[str, Dict],
    report: str,
    is_positive: bool = True,
    use_llm: bool = False,
) -> Dict[str, str]:
    """
    Generate explanations for one finding across all available XAI methods.

    Args:
        finding: The finding name (e.g., "Cardiomegaly")
        method_stats: Dict mapping method name -> spatial_stats dict
        report: The AI radiology report text
        is_positive: Whether this finding was detected
        use_llm: Whether to use Azure OpenAI for richer explanations

    Returns:
        Dict mapping method name -> explanation text
    """
    explanations = {}
    for method, stats in method_stats.items():
        if use_llm:
            explanations[method] = generate_llm_explanation(
                finding, method, stats, report, is_positive)
        else:
            explanations[method] = generate_heatmap_explanation(
                finding, method, stats, is_positive)
    return explanations


def generate_overall_summary(
    detected_findings: List[str],
    report: str,
    all_method_stats: Optional[Dict[str, Dict[str, Dict]]] = None,
) -> str:
    """
    Generate an overall summary explaining the analysis results,
    including true negative analysis for findings NOT detected.

    Args:
        detected_findings: List of detected finding names
        report: The AI radiology report
        all_method_stats: Optional nested dict: finding -> method -> spatial_stats

    Returns:
        A markdown summary string
    """
    all_labels = [
        "Enlarged Cardiomediastinum", "Cardiomegaly",
        "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
        "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
        "Pleural Other", "Fracture", "Support Devices",
    ]

    detected_lower = {f.lower() for f in detected_findings}
    not_detected = [l for l in all_labels if l.lower() not in detected_lower]

    lines = [
        "# Analysis Summary",
        "",
        f"The AI model analyzed this chest X-ray and detected "
        f"**{len(detected_findings)} finding(s)**: "
        f"{', '.join(detected_findings) if detected_findings else 'No Finding'}.",
        "",
    ]

    # Positive findings summary
    if detected_findings and detected_findings != ["no finding"]:
        lines.append("## Detected Findings")
        lines.append("")
        for finding in detected_findings:
            ctx = build_positive_context(finding)
            lines.append(ctx)
            lines.append("")

    # True negative summary
    if not_detected:
        lines.append("## True Negative Analysis")
        lines.append("")
        lines.append("The following findings were screened for and **not detected**:")
        lines.append("")
        for finding in not_detected:
            ctx = build_negative_context(finding)
            lines.append(ctx)
            lines.append("")

    lines.append("---")
    lines.append("*Note: AI findings require clinical correlation. "
                 "This analysis is for decision support only.*")

    return "\n".join(lines)
