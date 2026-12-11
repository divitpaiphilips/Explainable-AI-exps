"""
Statistical Context Module for CXR 4-XAI Agent.

Provides population-level statistics for each CheXpert finding,
enabling contextual explanations like:
  - What the average positive vs negative patient looks like
  - Where the input image falls on that spectrum
  - True negative analysis and validation
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

_STATS_PATH = Path(__file__).parent / "population_stats.json"
_STATS_CACHE: Optional[Dict] = None


def _load_stats() -> Dict:
    global _STATS_CACHE
    if _STATS_CACHE is None:
        with open(_STATS_PATH, "r", encoding="utf-8") as f:
            _STATS_CACHE = json.load(f)
    return _STATS_CACHE


def get_finding_stats(finding: str) -> Optional[Dict]:
    """Get population statistics for a specific finding."""
    stats = _load_stats()
    findings = stats.get("findings", {})
    # Try exact match first, then case-insensitive
    if finding in findings:
        return findings[finding]
    for key, val in findings.items():
        if key.lower() == finding.lower():
            return val
    return None


def get_all_findings_stats() -> Dict:
    """Get population statistics for all findings."""
    return _load_stats().get("findings", {})


def build_positive_context(finding: str) -> str:
    """
    Build a textual context paragraph for a DETECTED (positive) finding.
    Describes what positive cases typically look like and what to expect
    on the heatmap.
    """
    stats = get_finding_stats(finding)
    if not stats:
        return f"{finding} was detected. No population statistics available for this finding."

    parts = [
        f"**{finding} — Detected (Positive)**",
        "",
        f"**Population prevalence:** {stats['prevalence_percent']}% of chest X-rays in large public datasets show this finding.",
        "",
        f"**What positive cases typically look like:** {stats['description_positive']}",
        "",
        f"**Key metric — {stats['key_metric']}:** Positive range: {stats['positive_range']}; "
        f"Normal range: {stats['negative_range']}.",
        "",
        f"**Expected heatmap pattern:** {stats['heatmap_expectation_positive']}",
        "",
        f"**Anatomical region of interest:** {stats['anatomical_region']}.",
    ]

    co = stats.get("common_co_findings", [])
    if co:
        parts.append("")
        parts.append(f"**Commonly co-occurring findings:** {', '.join(co)}.")

    demo = stats.get("demographic_note", "")
    if demo:
        parts.append("")
        parts.append(f"**Demographic context:** {demo}")

    return "\n".join(parts)


def build_negative_context(finding: str) -> str:
    """
    Build a textual context paragraph for a NOT-DETECTED (negative) finding.
    Useful for true negative analysis — explains what the model looked for
    and why it concluded the finding is absent.
    """
    stats = get_finding_stats(finding)
    if not stats:
        return f"{finding} was not detected. No population statistics available for this finding."

    parts = [
        f"**{finding} — Not Detected (Negative)**",
        "",
        f"**What normal (negative) cases look like:** {stats['description_negative']}",
        "",
        f"**Key metric — {stats['key_metric']}:** Normal range: {stats['negative_range']}; "
        f"Positive cases would show: {stats['positive_range']}.",
        "",
        f"**Expected heatmap pattern for true negatives:** {stats['heatmap_expectation_negative']}",
        "",
        f"**Anatomical region examined:** {stats['anatomical_region']}.",
        "",
        f"**Interpretation:** The model examined the {stats['anatomical_region'].lower()} "
        f"and did not find patterns consistent with {finding.lower()}. "
        f"The heatmap for this finding (if generated) should show low, diffuse activation "
        f"over the relevant region, confirming a true negative assessment.",
    ]

    return "\n".join(parts)


def build_comparison_context(finding: str, is_positive: bool) -> str:
    """
    Build a side-by-side comparison of positive vs negative for a finding,
    highlighting where the input stands.
    """
    stats = get_finding_stats(finding)
    if not stats:
        return f"No comparison data available for {finding}."

    status = "DETECTED" if is_positive else "NOT DETECTED"

    parts = [
        f"**{finding} — Comparative Analysis ({status})**",
        "",
        "| Aspect | Positive Cases | Negative Cases | This Image |",
        "|--------|---------------|----------------|------------|",
        f"| {stats['key_metric']} | {stats['positive_range']} | {stats['negative_range']} | {'Within positive range' if is_positive else 'Within normal range'} |",
        f"| Prevalence | {stats['prevalence_percent']}% of CXRs | {100 - stats['prevalence_percent']:.1f}% of CXRs | {'Minority group' if stats['prevalence_percent'] < 50 else 'Common finding'} |",
        f"| Heatmap Pattern | {stats['heatmap_expectation_positive'][:80]}... | {stats['heatmap_expectation_negative'][:80]}... | See heatmaps |",
        "",
    ]

    if is_positive:
        parts.append(
            f"**Your image shows {finding.lower()}.** "
            f"This finding is present in approximately {stats['prevalence_percent']}% of chest X-rays. "
            f"{stats['description_positive']}"
        )
    else:
        parts.append(
            f"**Your image does NOT show {finding.lower()}.** "
            f"The model examined the {stats['anatomical_region'].lower()} and found patterns "
            f"consistent with a negative case. {stats['description_negative']}"
        )

    return "\n".join(parts)


def build_full_analysis_context(
    detected_findings: List[str],
    all_labels: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Build a complete statistical context for all findings.
    Returns a dict mapping finding name -> context paragraph.

    For detected findings: positive context.
    For non-detected findings from the standard 14 labels: negative context
    (true negative analysis).
    """
    if all_labels is None:
        all_labels = [
            "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
            "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
            "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
            "Pleural Other", "Fracture", "Support Devices",
        ]

    detected_lower = {f.lower() for f in detected_findings}
    context = {}

    for label in all_labels:
        if label.lower() in detected_lower:
            context[label] = build_comparison_context(label, is_positive=True)
        elif label.lower() != "no finding":
            context[label] = build_comparison_context(label, is_positive=False)

    return context
