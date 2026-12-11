"""CheXpert-14 label definitions and variation mappings."""
from typing import Dict, List

CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices",
]

PATHOLOGY_LABELS = [l.lower() for l in CHEXPERT_LABELS if l != "No Finding"]

CANONICAL_LABELS = [l.lower() for l in CHEXPERT_LABELS]

LABEL_TO_IDX = {l: i for i, l in enumerate(CANONICAL_LABELS)}

LABEL_VARIATIONS: Dict[str, List[str]] = {
    "no finding":                ["no finding", "no acute", "unremarkable",
                                  "normal", "clear lungs", "no abnormality",
                                  "no significant"],
    "enlarged cardiomediastinum":["enlarged cardiomediastinum",
                                  "mediastinal widening", "widened mediastinum",
                                  "mediastinal enlargement"],
    "cardiomegaly":              ["cardiomegaly", "enlarged heart",
                                  "cardiac enlargement", "heart enlargement",
                                  "enlarged cardiac", "heart is enlarged",
                                  "heart is prominent", "heart size is prominent",
                                  "prominent heart", "mildly enlarged",
                                  "moderately enlarged", "severely enlarged"],
    "lung opacity":              ["lung opacity", "opacity", "opacities",
                                  "opacification", "airspace opacity",
                                  "ground glass"],
    "lung lesion":               ["lung lesion", "lesion", "nodule", "nodules",
                                  "mass", "tumor"],
    "edema":                     ["edema", "pulmonary edema",
                                  "interstitial edema", "vascular congestion",
                                  "congestion"],
    "consolidation":             ["consolidation", "consolidations",
                                  "consolidative"],
    "pneumonia":                 ["pneumonia", "infectious", "infection",
                                  "infiltrate"],
    "atelectasis":               ["atelectasis", "collapse", "volume loss"],
    "pneumothorax":              ["pneumothorax", "pneumothoraces"],
    "pleural effusion":          ["pleural effusion", "effusion", "effusions"],
    "pleural other":             ["pleural other", "pleural thickening",
                                  "pleural abnormality"],
    "fracture":                  ["fracture", "fractures", "rib fracture",
                                  "broken"],
    "support devices":           ["support devices", "device", "tube",
                                  "catheter", "pacemaker", "line", "picc",
                                  "ett", "endotracheal", "central line",
                                  "chest tube", "tracheostomy"],
}

# Build flat lookup tables
MEDICAL_FINDINGS: List[str] = []
FINDING_TO_LABEL: Dict[str, str] = {}
for _label, _vars in LABEL_VARIATIONS.items():
    for _v in _vars:
        MEDICAL_FINDINGS.append(_v)
        FINDING_TO_LABEL[_v.lower()] = _label
