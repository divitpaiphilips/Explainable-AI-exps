"""
GPT-augmented finding extraction from radiology reports.
"""
import json
import re
from typing import List

from .labels import LABEL_VARIATIONS, PATHOLOGY_LABELS
from .llm_client import call_gpt

_VALID_LABELS = set(PATHOLOGY_LABELS) | {"no finding"}


def _build_variation_reference() -> str:
    lines = []
    for label, variations in LABEL_VARIATIONS.items():
        if label == "no finding":
            continue
        lines.append(f"  {label}: {', '.join(variations)}")
    return "\n".join(lines)


SYSTEM_PROMPT = """You are an expert CheXpert-14 radiology finding extractor. Your task is to read a chest X-ray report and classify which of the 14 CheXpert pathology labels are PRESENT.

You must use your full medical knowledge to identify findings — not just keyword matching. Understand the clinical meaning of each sentence."""

EXTRACTION_PROMPT = """Extract all CheXpert-14 pathology findings that are PRESENT in the report below.

## Valid Labels (use ONLY these exact strings)
{labels}

If no pathology is present, use: no finding

## Reference: common terms that map to each label
{variations}
Note: This is a reference, not an exhaustive list. Use your medical knowledge to identify findings even when described with terms not listed above.

## Extraction Rules

**Negation**: A finding is NEGATED if the sentence conveys its absence (e.g. "no effusion", "without consolidation", "lungs are clear", "no evidence of pneumothorax"). Do NOT extract negated findings.

**Uncertainty**: Treat uncertain/hedged mentions as POSITIVE. Examples: "possible pneumonia", "cannot exclude effusion", "questionable opacity", "may represent atelectasis", "findings suggestive of edema" → all count as PRESENT.

**Temporal/Comparison**: A finding described as "stable", "unchanged", "worsening", "improved", or "decreased" is still PRESENT. A finding described as "resolved" or "no longer seen" is NOT present.

**Hierarchy**: Only extract the most specific applicable label. If the report says "consolidation", extract only `consolidation` — do NOT also add `lung opacity`. If the report says "opacity" without specifying consolidation or atelectasis, extract `lung opacity`.

**Impression vs Findings**: If both sections exist, prioritize the Impression section as the authoritative summary. Include findings from the body only if they add information not contradicted by the Impression.

## Output Format
Think step by step, then output a JSON object on the LAST line:

ANALYSIS:
<For each mentioned finding, state: finding term → canonical label, status (positive/negated/resolved)>

RESULT:
{{"findings": ["label1", "label2"]}}

## Few-shot Examples

### Example 1: Normal study
Report: "The heart is normal in size. Lungs are clear bilaterally. No pleural effusion or pneumothorax. No acute osseous abnormality."

ANALYSIS:
- "heart is normal in size" → cardiomegaly, NEGATED (normal)
- "lungs are clear" → no pathology
- "no pleural effusion" → pleural effusion, NEGATED
- "no pneumothorax" → pneumothorax, NEGATED
- "no acute osseous abnormality" → fracture, NEGATED

RESULT:
{{"findings": ["no finding"]}}

### Example 2: Multiple findings with negation
Report: "Moderate cardiomegaly with bilateral pleural effusions, left greater than right. Patchy bibasilar opacities likely representing atelectasis. No pneumothorax. Possible pulmonary edema."

ANALYSIS:
- "moderate cardiomegaly" → cardiomegaly, POSITIVE
- "bilateral pleural effusions" → pleural effusion, POSITIVE
- "patchy bibasilar opacities likely representing atelectasis" → atelectasis, POSITIVE (most specific; do not also add lung opacity)
- "no pneumothorax" → pneumothorax, NEGATED
- "possible pulmonary edema" → edema, POSITIVE (uncertain = positive)

RESULT:
{{"findings": ["atelectasis", "cardiomegaly", "edema", "pleural effusion"]}}

### Example 3: Temporal language and devices
Report: "Stable cardiomegaly. Endotracheal tube in satisfactory position. Previously seen right pleural effusion has resolved. Worsening left basilar consolidation concerning for pneumonia."

ANALYSIS:
- "stable cardiomegaly" → cardiomegaly, POSITIVE (stable = still present)
- "endotracheal tube" → support devices, POSITIVE
- "right pleural effusion has resolved" → pleural effusion, RESOLVED (not present)
- "worsening left basilar consolidation" → consolidation, POSITIVE
- "concerning for pneumonia" → pneumonia, POSITIVE (uncertain = positive)

RESULT:
{{"findings": ["cardiomegaly", "consolidation", "pneumonia", "support devices"]}}

## Report to analyze
\"\"\"
{report}
\"\"\""""


def extract_findings_gpt(
    report: str,
    api_key: str,
    endpoint: str,
    deployment: str,
    api_version: str,
) -> List[str]:
    """
    Use GPT to extract CheXpert findings from a radiology report.
    Returns a sorted list of canonical finding labels.
    """
    if not report or not report.strip():
        return ["no finding"]

    labels_str = ", ".join(PATHOLOGY_LABELS)
    variations_str = _build_variation_reference()

    prompt = EXTRACTION_PROMPT.format(
        labels=labels_str,
        variations=variations_str,
        report=report.strip(),
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    try:
        response = call_gpt(
            messages,
            api_key=api_key,
            endpoint=endpoint,
            deployment=deployment,
            api_version=api_version,
            temperature=0.0,
            max_tokens=512,
        )
    except Exception as e:
        logger.error("GPT extraction failed: %s", e)
        raise RuntimeError(f"GPT extraction failed: {e}") from e

    findings = _parse_response(response)
    return sorted(findings) if findings else ["no finding"]


def _parse_response(response: str) -> List[str]:
    json_matches = re.findall(r'\{[^{}]*\}', response)
    for candidate in reversed(json_matches):
        try:
            obj = json.loads(candidate)
            if "findings" in obj and isinstance(obj["findings"], list):
                return [
                    f.lower().strip()
                    for f in obj["findings"]
                    if f.lower().strip() in _VALID_LABELS
                ]
        except (json.JSONDecodeError, TypeError):
            continue
    return []
