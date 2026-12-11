"""
Rule-based finding extraction from radiology report text.
"""
import re
from typing import Dict, List

from .labels import LABEL_VARIATIONS

# Build flat term list and reverse mapping
MEDICAL_FINDINGS: List[str] = []
FINDING_TO_LABEL: Dict[str, str] = {}
for _label, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        MEDICAL_FINDINGS.append(_v)
        FINDING_TO_LABEL[_v.lower()] = _label

NEGATION_CUES = [
    "no ", "no evidence of", "without", "negative for", "absence of",
    "not ", "ruled out", "denies", "no acute", "no focal", "no overt",
    "clear of", "free of", "nor ", "neither", "absent",
]


def _is_negated(text: str, start: int, end: int, window: int = 60) -> bool:
    s = max(0, start - window)
    ctx = text[s:start].lower()
    for delimiter in ['. ', '.\n', '; ']:
        i = ctx.rfind(delimiter)
        if i >= 0:
            ctx = ctx[i + len(delimiter):]
            break
    return any(c in ctx for c in NEGATION_CUES)


def extract_findings(report: str) -> List[str]:
    """
    Extract CheXpert-14 findings from a radiology report using regex matching.
    Returns sorted list of canonical labels found.
    """
    if not report or not report.strip():
        return ["no finding"]

    text = report.lower()
    found = set()

    # Sort by length descending to avoid partial matches
    sorted_terms = sorted(MEDICAL_FINDINGS, key=len, reverse=True)

    for term in sorted_terms:
        pattern = r'\b' + re.escape(term.lower()) + r'\b'
        for match in re.finditer(pattern, text):
            if not _is_negated(text, match.start(), match.end()):
                label = FINDING_TO_LABEL[term.lower()]
                found.add(label)

    if not found:
        return ["no finding"]
    found.discard("no finding")
    return sorted(found) if found else ["no finding"]
