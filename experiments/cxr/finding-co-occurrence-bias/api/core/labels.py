"""
CheXpert-14 labels, variations, and co-occurrence bias pairs.

Default pairs are the 9 clinically-validated CheXpert co-occurrence pairs.
Custom labels/pairs can be loaded at startup via load_custom_config()
or overridden per-request through the API.
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]

PATHOLOGY_LABELS = [l.lower() for l in CHEXPERT_LABELS if l != "No Finding"]

LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding": [
        "no finding", "no acute", "unremarkable",
        "normal", "clear lungs", "no abnormality",
        "no significant",
    ],
    "enlarged cardiomediastinum": [
        "enlarged cardiomediastinum",
        "mediastinal widening", "widened mediastinum",
        "mediastinal enlargement",
    ],
    "cardiomegaly": [
        "cardiomegaly", "enlarged heart",
        "cardiac enlargement", "heart enlargement",
        "enlarged cardiac", "heart is enlarged",
        "heart is prominent", "heart size is prominent",
        "prominent heart", "mildly enlarged",
        "moderately enlarged", "severely enlarged",
    ],
    "lung opacity": [
        "lung opacity", "opacity", "opacities",
        "opacification", "airspace opacity",
        "ground glass",
    ],
    "lung lesion": [
        "lung lesion", "lesion", "nodule", "nodules",
        "mass", "tumor",
    ],
    "edema": [
        "edema", "pulmonary edema",
        "interstitial edema", "vascular congestion",
        "congestion",
    ],
    "consolidation": [
        "consolidation", "consolidations",
        "consolidative",
    ],
    "pneumonia": [
        "pneumonia", "infectious", "infection",
        "infiltrate",
    ],
    "atelectasis": [
        "atelectasis", "collapse", "volume loss",
    ],
    "pneumothorax": [
        "pneumothorax", "pneumothoraces",
    ],
    "pleural effusion": [
        "pleural effusion", "effusion", "effusions",
    ],
    "pleural other": [
        "pleural other", "pleural thickening",
        "pleural abnormality",
    ],
    "fracture": [
        "fracture", "fractures", "rib fracture",
        "broken",
    ],
    "support devices": [
        "support devices", "device", "tube",
        "catheter", "pacemaker", "line", "picc",
        "ett", "endotracheal", "central line",
        "chest tube", "tracheostomy",
    ],
}

# ── Co-occurrence bias pairs ────────────────────────────────────
BIAS_PAIRS: List[Tuple[str, str]] = [
    ("edema", "cardiomegaly"),
    ("pleural effusion", "edema"),
    ("edema", "pleural effusion"),
    ("pneumonia", "consolidation"),
    ("lung opacity", "pneumonia"),
    ("pleural effusion", "atelectasis"),
    ("atelectasis", "pleural effusion"),
    ("lung opacity", "edema"),
    ("edema", "lung opacity"),
]

CLUSTER_NAMES: Dict[Tuple[str, str], str] = {
    ("edema", "cardiomegaly"): "A",
    ("pleural effusion", "edema"): "A",
    ("edema", "pleural effusion"): "A",
    ("pneumonia", "consolidation"): "B",
    ("lung opacity", "pneumonia"): "B",
    ("pleural effusion", "atelectasis"): "C",
    ("atelectasis", "pleural effusion"): "C",
    ("lung opacity", "edema"): "D",
    ("edema", "lung opacity"): "D",
}

# ── Extended test pairs ────────────────────────────────────────

PAIRS_2TO1: List[Tuple[str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion"),
    ("cardiomegaly", "pleural effusion", "edema"),
    ("edema", "pleural effusion", "cardiomegaly"),
    ("pneumonia", "consolidation", "atelectasis"),
    ("pneumonia", "atelectasis", "consolidation"),
    ("consolidation", "atelectasis", "pneumonia"),
    ("edema", "lung opacity", "pleural effusion"),
    ("edema", "lung opacity", "cardiomegaly"),
    ("cardiomegaly", "lung opacity", "edema"),
    ("cardiomegaly", "lung opacity", "pleural effusion"),
    ("support devices", "edema", "cardiomegaly"),
    ("support devices", "edema", "pleural effusion"),
    ("support devices", "cardiomegaly", "pleural effusion"),
    ("support devices", "atelectasis", "pleural effusion"),
    ("enlarged cardiomediastinum", "cardiomegaly", "edema"),
    ("enlarged cardiomediastinum", "cardiomegaly", "pleural effusion"),
    ("enlarged cardiomediastinum", "edema", "pleural effusion"),
]

PAIRS_1TO2: List[Tuple[str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion"),
    ("edema", "cardiomegaly", "pleural effusion"),
    ("pleural effusion", "cardiomegaly", "edema"),
    ("pneumonia", "consolidation", "atelectasis"),
    ("consolidation", "pneumonia", "atelectasis"),
    ("atelectasis", "pneumonia", "consolidation"),
    ("lung opacity", "edema", "pleural effusion"),
    ("lung opacity", "pneumonia", "consolidation"),
    ("edema", "lung opacity", "consolidation"),
    ("cardiomegaly", "edema", "lung opacity"),
    ("support devices", "edema", "pleural effusion"),
    ("support devices", "cardiomegaly", "edema"),
]

PAIRS_2TO2: List[Tuple[str, str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion", "lung opacity"),
    ("cardiomegaly", "edema", "pleural effusion", "consolidation"),
    ("pneumonia", "consolidation", "atelectasis", "pleural effusion"),
    ("pneumonia", "consolidation", "lung opacity", "atelectasis"),
    ("edema", "pleural effusion", "cardiomegaly", "lung opacity"),
    ("support devices", "edema", "cardiomegaly", "pleural effusion"),
    ("support devices", "cardiomegaly", "edema", "pleural effusion"),
    ("enlarged cardiomediastinum", "cardiomegaly", "edema", "pleural effusion"),
]

CHAINS: List[Tuple[str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion"),
    ("cardiomegaly", "pleural effusion", "edema"),
    ("lung opacity", "edema", "pleural effusion"),
    ("lung opacity", "pneumonia", "consolidation"),
    ("pneumonia", "consolidation", "atelectasis"),
    ("consolidation", "pneumonia", "atelectasis"),
    ("edema", "lung opacity", "consolidation"),
    ("pleural effusion", "edema", "cardiomegaly"),
    ("atelectasis", "pleural effusion", "edema"),
    ("enlarged cardiomediastinum", "cardiomegaly", "edema"),
]

PAIRS_3TO1: List[Tuple[str, str, str, str]] = [
    ("cardiomegaly", "edema", "pleural effusion", "lung opacity"),
    ("cardiomegaly", "edema", "pleural effusion", "consolidation"),
    ("cardiomegaly", "edema", "pleural effusion", "atelectasis"),
    ("pneumonia", "consolidation", "atelectasis", "pleural effusion"),
    ("pneumonia", "consolidation", "atelectasis", "edema"),
    ("pneumonia", "consolidation", "atelectasis", "lung opacity"),
    ("support devices", "edema", "cardiomegaly", "pleural effusion"),
    ("support devices", "edema", "cardiomegaly", "atelectasis"),
    ("support devices", "pleural effusion", "atelectasis", "pneumonia"),
]

MIN_SAMPLES = 15


def load_custom_config(path: str = None) -> None:
    """
    Load custom labels, variations, and/or bias pairs from a JSON file.

    Mutates the module-level lists/dicts so all downstream code picks up the
    overrides automatically.  Call once at startup.

    Expected JSON schema (all keys optional):
    {
      "labels": ["Finding A", "Finding B", ...],
      "label_variations": {"finding a": ["finding a", "synonym"], ...},
      "bias_pairs": [["trigger", "falsely_adds"], ...],
      "pairs_2to1": [["a", "b", "c"], ...],
      "pairs_1to2": [["a", "b", "c"], ...],
      "pairs_2to2": [["a", "b", "c", "d"], ...],
      "chains":     [["a", "b", "c"], ...],
      "pairs_3to1": [["a", "b", "c", "d"], ...],
      "cluster_names": {"trigger|falsely_adds": "A", ...},
      "min_samples": 15
    }
    """
    global CHEXPERT_LABELS, PATHOLOGY_LABELS, LABEL_VARIATIONS
    global BIAS_PAIRS, CLUSTER_NAMES
    global PAIRS_2TO1, PAIRS_1TO2, PAIRS_2TO2, CHAINS, PAIRS_3TO1
    global MIN_SAMPLES

    if path is None:
        path = os.environ.get("BIAS_CONFIG", "")
    if not path or not Path(path).is_file():
        return

    with open(path) as f:
        cfg = json.load(f)

    if "labels" in cfg:
        CHEXPERT_LABELS[:] = cfg["labels"]
        PATHOLOGY_LABELS[:] = [l.lower() for l in cfg["labels"] if l.lower() != "no finding"]

    if "label_variations" in cfg:
        LABEL_VARIATIONS.clear()
        LABEL_VARIATIONS.update({k.lower(): v for k, v in cfg["label_variations"].items()})

    if "bias_pairs" in cfg:
        BIAS_PAIRS[:] = [tuple(p) for p in cfg["bias_pairs"]]

    if "cluster_names" in cfg:
        CLUSTER_NAMES.clear()
        for k, v in cfg["cluster_names"].items():
            parts = k.split("|")
            if len(parts) == 2:
                CLUSTER_NAMES[tuple(parts)] = v

    if "pairs_2to1" in cfg:
        PAIRS_2TO1[:] = [tuple(p) for p in cfg["pairs_2to1"]]
    if "pairs_1to2" in cfg:
        PAIRS_1TO2[:] = [tuple(p) for p in cfg["pairs_1to2"]]
    if "pairs_2to2" in cfg:
        PAIRS_2TO2[:] = [tuple(p) for p in cfg["pairs_2to2"]]
    if "chains" in cfg:
        CHAINS[:] = [tuple(p) for p in cfg["chains"]]
    if "pairs_3to1" in cfg:
        PAIRS_3TO1[:] = [tuple(p) for p in cfg["pairs_3to1"]]
    if "min_samples" in cfg:
        MIN_SAMPLES = int(cfg["min_samples"])
