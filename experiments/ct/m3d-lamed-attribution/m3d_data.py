"""
Data utilities for the M3D-LaMed grounding pipeline.

Covers:
    - CT volume IO + preprocessing to the M3D input (1, 1, 32, 256, 256) in [0,1]
    - rex80 split (read from the existing 3dvit JSON so train/val/test are
      identical to every prior 3dvit run -> apples-to-apples comparison)
    - 18-class CT-RATE label set + per-class GT mask cache
      (chestctdataset/seg_cache_48_per_class/<stem>_96_C18.npz)
    - Free-text finding -> class regex mapper (verbatim from 3dvit9.py)
    - Report parser: greedy split of a generated paragraph into per-finding
      sentences + their (class_idx, char_start, char_end) tags
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_THIS_DIR        = Path(__file__).resolve().parent                  # 3dxai/m3dlamed
_REPO_ROOT       = _THIS_DIR.parent.parent                          # Divit/
CHESTCT_DIR      = _REPO_ROOT / "chestctdataset"
CHESTCT_SEG_DIR  = CHESTCT_DIR / "segmentations"
DATASET_JSON     = CHESTCT_DIR / "dataset.json"
REPORTS_JSON     = CHESTCT_DIR / "reports_dataset.json"
FINDING_MAP_JSON = CHESTCT_DIR / "finding_to_class.json"
PERCLASS_GT_DIR  = CHESTCT_DIR / "seg_cache_48_per_class"
REX80_SPLIT_JSON = _REPO_ROOT / "3dxai" / "3dvit" / "rex80_split.json"

CTRATE_REPO  = "ibrahimhamamci/CT-RATE"

# 18 CT-RATE pathology classes, order matches 3dvit (run3..run10).
CATEGORIES: List[str] = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]
NUM_CLASSES = len(CATEGORIES)
CATEGORY_TO_IDX: Dict[str, int] = {n: i for i, n in enumerate(CATEGORIES)}

# Per-class GT cache native shape: (18, 96, 96, 96)
PERCLASS_GT_GRID = (96, 96, 96)


# ---------------------------------------------------------------------------
# CT volume IO (download from CT-RATE on demand, prune HF cache after read)
# ---------------------------------------------------------------------------
def ctrate_volume_name_to_path(name: str) -> str:
    """'train_0001_b_2.nii.gz' -> 'dataset/train/train_0001/train_0001_b/train_0001_b_2.nii.gz'"""
    base = name.replace(".nii.gz", "")
    parts = base.split("_")
    split, patient_id, series = parts[0], parts[1], parts[2]
    return f"dataset/{split}/{split}_{patient_id}/{split}_{patient_id}_{series}/{name}"


def load_ct_volume(name: str, ct_volumes_dir: Optional[str] = None) -> np.ndarray:
    """Returns (H, W, D) float32. Downloads from HF if not local; prunes cache."""
    if ct_volumes_dir:
        for cand in (Path(ct_volumes_dir) / name,
                     Path(ct_volumes_dir) / ctrate_volume_name_to_path(name)):
            if cand.exists():
                return nib.load(str(cand)).get_fdata().astype(np.float32)

    print(f"  [data] downloading {name} ...")
    local_file = hf_hub_download(
        CTRATE_REPO, ctrate_volume_name_to_path(name), repo_type="dataset")
    arr = nib.load(local_file).get_fdata().astype(np.float32)

    # Free disk: unlink BOTH the snapshot symlink and the underlying blob.
    try:
        cached = Path(local_file)
        blob_target = None
        if cached.is_symlink():
            tgt = Path(os.readlink(cached))
            blob_target = tgt if tgt.is_absolute() else (cached.parent / tgt).resolve()
        if cached.exists() or cached.is_symlink():
            cached.unlink()
        if blob_target is not None and blob_target.exists():
            blob_target.unlink()
        for parent in cached.parents:
            if parent.name.startswith("datasets--"):
                break
            try:
                parent.rmdir()
            except OSError:
                break
    except Exception:
        pass
    return arr


# ---------------------------------------------------------------------------
# Preprocessing to the M3D-LaMed input  (1, 1, 32, 256, 256) in [0, 1]
# ---------------------------------------------------------------------------
# M3D quickstart: shape 1*32*256*256, min-max normalize to [0, 1]. We use the
# raw HU values (the M3D authors do not apply a specific lung/mediastinal
# window before min-max, per the README).
TARGET_SHAPE = (32, 256, 256)         # (D, H, W)


def preprocess_for_m3d(volume_hwd: np.ndarray) -> torch.Tensor:
    """(H, W, D) float HU -> (1, 1, 32, 256, 256) float32 in [0, 1]."""
    vol_dhw = np.transpose(volume_hwd, (2, 0, 1)).astype(np.float32)
    t = torch.from_numpy(vol_dhw)[None, None]                    # (1, 1, D, H, W)
    t = F.interpolate(t, size=TARGET_SHAPE, mode="trilinear", align_corners=False)
    mn = t.min()
    mx = t.max()
    t = (t - mn) / (mx - mn + 1e-8)
    return t


def load_and_preprocess(name: str, ct_volumes_dir: Optional[str] = None
                        ) -> Tuple[torch.Tensor, np.ndarray]:
    """Returns (image_pt for M3D, raw_hwd HU array for visualization)."""
    raw_hwd = load_ct_volume(name, ct_volumes_dir)
    image_pt = preprocess_for_m3d(raw_hwd)
    return image_pt, raw_hwd


# ---------------------------------------------------------------------------
# Cheap lung-FIELD mask  (intensity threshold + largest-CC + hole-fill)
# ---------------------------------------------------------------------------
def make_lung_mask(volume_hwd: np.ndarray,
                   target_dhw: Tuple[int, int, int] = (96, 96, 96)
                   ) -> np.ndarray:
    """Per-volume lung-FIELD mask returned at `target_dhw`.

    CT-RATE NIfTIs are stored as raw int16 (slope/intercept live in CSV)
    so we cannot rely on the canonical HU lung window (-1000..-400). Instead
    we (a) take a robust low-intensity threshold (bottom 25% of the volume)
    to capture air-equivalent voxels and (b) suppress the outside-the-body
    background via a body-bbox extracted from the >2-percentile mass.

    CRITICAL: a raw air threshold keeps only AERATED voxels, which EXCLUDES
    dense pathology (opacities, nodules, effusion) that sits *inside* the lung
    field — exactly the regions we want to keep. We therefore convert the air
    mask into a filled lung *field*: keep the two largest interior air
    components (the lungs), then morphologically close + fill holes so dense
    lesions enclosed by aerated lung are retained. Without this step the mask
    is anti-correlated with the target and zeroes the heatmap on the lesion.

    The output is a binary `{0,1}` uint8 array in the M3D image space. It is
    used ONLY to skip out-of-lung occlusion blocks (a pure speed-up); it never
    enters the attribution math and is never compared against the GT.
    """
    from scipy import ndimage as ndi
    # (H, W, D) -> (D, H, W) to match heatmap/GT orientation.
    vol_dhw = np.transpose(volume_hwd, (2, 0, 1)).astype(np.float32)
    # 1) downsample to target shape (lung mask doesn't need full resolution).
    t = torch.from_numpy(vol_dhw)[None, None]
    t = F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    v = t.squeeze().numpy()                              # (D_t, H_t, W_t)
    # 2) body mask: voxels above the 2nd percentile are "inside the patient";
    #    everything below is air outside the body OR lung air. Build a coarse
    #    bbox around the >2nd-percentile region.
    p2 = float(np.percentile(v, 2.0))
    body = v > p2
    if body.sum() == 0:
        return np.zeros(target_dhw, dtype=np.uint8)
    z_any = body.any(axis=(1, 2)); y_any = body.any(axis=(0, 2)); x_any = body.any(axis=(0, 1))
    z0, z1 = int(z_any.argmax()), int(len(z_any) - z_any[::-1].argmax())
    y0, y1 = int(y_any.argmax()), int(len(y_any) - y_any[::-1].argmax())
    x0, x1 = int(x_any.argmax()), int(len(x_any) - x_any[::-1].argmax())
    body_bbox = np.zeros_like(body, dtype=bool)
    body_bbox[z0:z1, y0:y1, x0:x1] = True
    # 3) lung-candidate = low-intensity (aerated) voxels INSIDE the body bbox.
    lung_thr = float(np.percentile(v[body_bbox], 25.0))
    lung = (v <= lung_thr) & body_bbox
    if lung.sum() == 0:
        return np.zeros(target_dhw, dtype=np.uint8)
    # 4) close + fill so dense lesions ENCLOSED by aerated lung are retained.
    #    This is the critical step: a raw air threshold drops dense pathology
    #    (opacity/nodule/effusion) that sits inside the lung; closing bridges
    #    the lesion and fill_holes re-includes it. We deliberately do NOT do
    #    connected-component / border pruning here -- at 96^3 the lungs touch
    #    the apex/base axial border and would be wrongly removed.
    lung = ndi.binary_closing(lung, iterations=2)
    lung = ndi.binary_fill_holes(lung)
    # per-axial-slice fill as well, to catch lesions abutting the hilum/mediastinum.
    for zi in range(lung.shape[0]):
        if lung[zi].any():
            lung[zi] = ndi.binary_fill_holes(lung[zi])
    return lung.astype(np.uint8)


# ---------------------------------------------------------------------------
# rex80 split
# ---------------------------------------------------------------------------
def get_rex80_split() -> Dict[str, List[str]]:
    """Read the 3dvit-cached patient-grouped 80/20 split. Falls back to the
    dataset.json train/val/test split if rex80 is absent."""
    if REX80_SPLIT_JSON.exists():
        with open(REX80_SPLIT_JSON) as f:
            return json.load(f)
    with open(DATASET_JSON) as f:
        data = json.load(f)
    out: Dict[str, List[str]] = {}
    for split in ("train", "val", "test"):
        out[split] = [e["name"] for e in data.get(split, [])
                      if isinstance(e, dict) and "name" in e]
    return out


# ---------------------------------------------------------------------------
# Per-class GT mask cache  (built by 3dvit9.py at 96^3)
# ---------------------------------------------------------------------------
def perclass_cache_path(name: str) -> Path:
    stem = Path(name).stem        # 'train_0001_b_2'
    return PERCLASS_GT_DIR / f"{stem}_{PERCLASS_GT_GRID[0]}_C{NUM_CLASSES}.npz"


def load_perclass_gt(name: str
                     ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Returns (mask[18, 96, 96, 96] float32 in [0,1], present[18] bool) or None
    if the cache file is missing (means: this volume has no seg file)."""
    p = perclass_cache_path(name)
    if not p.exists():
        return None
    with np.load(p) as nz:
        mask = nz["mask"].astype(np.float32, copy=False)
        present = nz["present"].astype(bool, copy=False)
    return mask, present


def resize_gt_to_shape(gt: np.ndarray, target_dhw: Tuple[int, int, int]) -> np.ndarray:
    """Resize a per-class GT volume from (C, D, H, W) or (D, H, W) -> match
    `target_dhw` via nearest-neighbour (preserves binary labels)."""
    if gt.ndim == 3:
        t = torch.from_numpy(gt.astype(np.float32))[None, None]
        t = F.interpolate(t, size=target_dhw, mode="nearest").squeeze().numpy()
        return (t > 0.5).astype(np.uint8)
    elif gt.ndim == 4:
        t = torch.from_numpy(gt.astype(np.float32))[None]
        t = F.interpolate(t, size=target_dhw, mode="nearest").squeeze(0).numpy()
        return (t > 0.5).astype(np.uint8)
    else:
        raise ValueError(f"resize_gt_to_shape: bad ndim {gt.ndim}")


# ---------------------------------------------------------------------------
# Free-text finding -> class regex mapper  (verbatim from 3dvit9.py)
# ---------------------------------------------------------------------------
_FINDING_RULES: List[Tuple[str, List[str]]] = [
    (r"\bpericardial effusion\b",                      ["Pericardial effusion"]),
    (r"\bcardiomegal\w*\b",                            ["Cardiomegaly"]),
    (r"\bcardiothoracic ratio\b[^\n]{0,40}\b(increas\w*|enlarg\w*|prominent|elevat\w*|wide\w*)\b|\b(increas\w*|enlarg\w*|prominent|elevat\w*|wide\w*)\b[^\n]{0,40}\bcardiothoracic ratio\b",
                                                        ["Cardiomegaly"]),
    (r"\bpleural effusion\b|\bhydrothorax\b",          ["Pleural effusion"]),
    (r"\bcoronary\b[^\n]*\bcalcif|\bcalcif[^\n]*\bcoronary\b",
                                                        ["Coronary artery wall calcification"]),
    (r"\baort\w*\b[^\n]*\bcalcif|\bcalcif[^\n]*\baort\w*\b",
                                                        ["Arterial wall calcification"]),
    (r"\b(arter\w*|vascular)\b[^\n]*\bcalcif|\bcalcif[^\n]*\b(arter\w*|vascular)\b",
                                                        ["Arterial wall calcification"]),
    (r"\bhiatal hernia\b|\bhiatus hernia\b",            ["Hiatal hernia"]),
    (r"\blymphadenopath\w*\b|\b(enlarged|prominent) lymph node\w*\b",
                                                        ["Lymphadenopathy"]),
    (r"\bemphysema\w*\b|\bbull(a|ae|ous)\b|\bblebs?\b", ["Emphysema"]),
    (r"\batelecta\w*\b|\b(lobar|subsegmental) collapse\b",
                                                        ["Atelectasis"]),
    (r"\bground.?glass\b|\bggo\b",                     ["Lung opacity"]),
    (r"\b(nodul\w*|micronodul\w*)\b",                  ["Lung nodule"]),
    (r"\bperipheral lesion\b|\bsolitary mass\b|\bpulmonary mass\b",
                                                        ["Lung nodule"]),
    (r"\bmosaic\b|\bair.?trapping\b",                  ["Mosaic attenuation pattern"]),
    (r"\bperibronchial thicken\w*\b|\bbronchial wall thicken\w*\b|\bthicken\w* bronchial wall\w*\b|\btree.?in.?bud\b|\bbud branch\w*\b|\bperibronchovascular\b|\bperibronchial\b|\bbronchovascular\b[^\n]{0,40}\bthicken\w*\b|\bthicken\w*\b[^\n]{0,40}\bbronchovascular\b",
                                                        ["Peribronchial thickening"]),
    (r"\bbronchiect\w*\b|\bectatic bronch\w*\b|\bbronchial ectasi\w*\b|\bectasi\w*\b[^\n]{0,60}\bbronch\w*\b|\bbronch\w*\b[^\n]{0,60}\bectasi\w*\b",
                                                        ["Bronchiectasis"]),
    (r"\b(interlobular )?septal thicken\w*\b",         ["Interlobular septal thickening"]),
    (r"\bcrazy.?paving\b",                             ["Lung opacity",
                                                        "Interlobular septal thickening"]),
    (r"\bhoneycomb\w*\b",                              ["Pulmonary fibrotic sequela"]),
    (r"\b(reticulonodular|reticulation|reticular)\b",  ["Pulmonary fibrotic sequela"]),
    (r"\b(fibrosis|fibrotic|fibroatelecta\w*)\b",      ["Pulmonary fibrotic sequela"]),
    (r"\b(scarring|fibrotic scar|scar(s|red)?)\b",     ["Pulmonary fibrotic sequela"]),
    (r"\b(old (involvement|sequela|inflammation)|sequel\w* of (tuberculosis|tb)|(tuberculosis|tb) sequel\w*|parenchymal band\w*|subpleural striation\w*)\b",
                                                        ["Pulmonary fibrotic sequela"]),
    (r"\b(consolidat\w*|infiltrat\w*|bronchopneumon\w*|pneumon\w*|air.?bronchogram\w*)\b",
                                                        ["Consolidation"]),
    (r"\b(opacit\w*|density|densities|infiltrat\w*)\b", ["Lung opacity"]),
    (r"\bhalo sign\b|\binverted halo\b",               ["Lung opacity"]),
    (r"\bparenchymal (finding|spread|involvement|change|infiltrat\w*)\b",
                                                        ["Lung opacity"]),
    (r"\beffusion\w*\b[^\n]*\bpleural\b|\bpleural\b[^\n]*\beffusion\w*\b",
                                                        ["Pleural effusion"]),
    (r"\b(metasta\w*|mass(es)?|pulmonary lesion|lesion)\b",
                                                        ["Lung nodule"]),
    (r"\b(atelecta\w*|volume loss|loss of aeration|aeration loss|collapse(d)?)\b",
                                                        ["Atelectasis"]),
    (r"\b(emphysem\w*|bulla(e)?|bullou\w*|air cyst|cavitat\w*|hyperinflat\w*)\b",
                                                        ["Emphysema"]),
    (r"\bstructural distortion\b|\barchitectural distortion\b|\bsequel\w* change\w*\b|\bfissural thicken\w*\b",
                                                        ["Pulmonary fibrotic sequela"]),
    (r"\b(stent|graft|coil|clip|prosthes\w*|surgical (material|clip|staple)s?|hardware|wire|tube|catheter|line|port|pacemaker|icd|implant|metal\w*|valve replacement|nephrostomy)\b",
                                                        ["Medical material"]),
]


# Per-class "distinctive keyword" fallback. Used when the regex rules above
# don't match the model's free-text. Each entry is (class_idx, [keywords]);
# any keyword substring (case-insensitive) in the sentence triggers that class.
#
# Coverage policy: exhaustive — every phrasing we have seen in (a) CT-RATE
# ground-truth reports, (b) M3D-LaMed generated reports, and (c) the
# CheXpert-style 5xai.py LABEL_VARIATIONS list (where it overlaps a CT-RATE
# class). Substring match so morphological variants (-s, -ing, -ed, -ic)
# need not be enumerated. New variants observed in future runs should be
# appended here, NOT only to the regex layer.
_CLASS_KEYWORDS: List[Tuple[int, List[str]]] = [
    # 0 — Medical material
    (0,  ["medical material", "stent", "catheter", "tube", "tubes",
          "pacemaker", "implant*", "prosthe*", "hardware",
          "surgical clip", "surgical staple", "surgical material",
          "metal", "metallic", "wire", "wires", "port", "ports",
          "central line", "picc", "ett", "endotracheal", "chest tube",
          "tracheostomy", "drainage tube", "nasogastric tube", "ng tube",
          "feeding tube", "valve replacement", "coil", "coils",
          "graft", "support device", "support devices",
          "nephrostomy", "icd", "lead", "leads",
          "foreign body", "foreign material"]),
    # 1 — Arterial wall calcification
    (1,  ["arterial calcif*", "vascular calcif*", "aortic calcif*",
          "aorta calcif*", "calcified aorta", "calcified vessel",
          "calcified vasculature", "wall calcification",
          "arterial wall calcif*", "vessel wall calcif*",
          "atherosclerotic calcif*", "atheromatous calcif*",
          "calcific atheroma", "mural calcif*"]),
    # 2 — Cardiomegaly
    (2,  ["cardiomegaly", "cardiomegalic", "enlarged heart",
          "heart enlargement", "cardiac enlargement", "enlarged cardiac",
          "heart is enlarged", "heart is prominent", "prominent heart",
          "prominent cardiac silhouette", "cardiac silhouette is enlarged",
          "enlarged cardiac silhouette", "increased cardiac size",
          "increased heart size", "heart size is increased",
          "heart size is prominent", "cardiothoracic ratio is increased"]),
    # 3 — Pericardial effusion
    (3,  ["pericardial effusion", "effusion in the pericardium",
          "fluid in the pericardium", "fluid around the heart",
          "pericardial fluid", "pericardial collection",
          "peri-cardial effusion"]),
    # 4 — Coronary artery wall calcification
    (4,  ["coronary calcif*", "coronary artery calcif*",
          "coronary arterial calcif*", "calcified coronary",
          "calcification of the coronary", "lad calcif*", "rca calcif*",
          "left anterior descending calcif*", "coronary atheroscleros*",
          "coronary plaque"]),
    # 5 — Hiatal hernia
    (5,  ["hiatal hernia", "hiatus hernia", "hiatal herniation",
          "diaphragmatic hernia at the hiatus", "sliding hernia"]),
    # 6 — Lymphadenopathy
    (6,  ["lymphadenopathy", "adenopathy", "enlarged lymph node",
          "enlarged lymph nodes", "prominent lymph node",
          "prominent lymph nodes", "lymph node enlargement",
          "lymph nodes are enlarged", "mediastinal lymphadenopathy",
          "hilar lymphadenopathy", "supraclavicular lymphadenopathy",
          "axillary lymphadenopathy", "borderline lymph node",
          "pathologic lymph node", "pathological lymph node",
          "bulky lymph node", "lymph nodes measuring"]),
    # 7 — Emphysema
    (7,  ["emphysema", "emphysematous", "bulla", "bullae", "bullous",
          "bleb", "blebs", "hyperinflat", "hyperinflation",
          "air cyst", "air cysts", "cavitation", "cavitary",
          "paraseptal emphysema", "centrilobular emphysema",
          "panlobular emphysema"]),
    # 8 — Atelectasis
    (8,  ["atelecta*", "atelectatic", "atelectases",
          "collapse", "collapsed", "lobar collapse",
          "subsegmental collapse", "segmental collapse",
          "volume loss", "loss of aeration", "loss of volume",
          "passive atelecta*", "compressive atelecta*",
          "rounded atelecta*", "discoid atelecta*",
          "platelike atelecta*", "plate-like atelecta*",
          "linear atelecta*"]),
    # 9 — Lung nodule
    (9,  ["nodule", "nodules", "nodular", "micronodule", "micronodules",
          "pulmonary nodule", "lung nodule", "pulmonary lesion",
          "lung lesion", "pulmonary mass", "lung mass",
          "solitary mass", "solitary pulmonary nodule", "spn",
          "tumor", "tumour", "metasta*", "metastatic lesion",
          "secondary deposit", "satellite nodule", "cavitary nodule",
          "spiculated lesion", "spiculated nodule"]),
    # 10 — Lung opacity
    (10, ["opacity", "opacities", "opacification",
          "ground glass", "ground-glass", "ggo",
          "airspace opacity", "airspace disease",
          "alveolar opacity", "patchy opacity",
          "hyperdense foc*", "hyperdensity", "hypodensity",
          "density", "densities", "halo sign", "inverted halo",
          "infiltrat*",
          "parenchymal opacity", "parenchymal density",
          "increased attenuation", "increased density",
          "patchy areas of increased attenuation", "nodular opacity"]),
    # 11 — Pulmonary fibrotic sequela
    (11, ["fibrosis", "fibrotic", "fibroatelecta*",
          "honeycomb", "honeycombing", "reticulation",
          "reticular", "reticulonodular", "reticulonodular pattern",
          "scarring", "scar", "scars", "scarred",
          "fibrotic scar", "fibrotic change", "fibrotic sequel*",
          "post-inflammatory change", "post-inflammatory scarring",
          "parenchymal band", "subpleural striation",
          "subpleural reticulation", "architectural distortion",
          "structural distortion", "traction bronchiect*",
          "tuberculosis sequel*", "tb sequel*",
          "old tb", "old tuberculosis", "sequel of tuberculosis",
          "post tb change", "post-tb change"]),
    # 12 — Pleural effusion
    (12, ["pleural effusion", "pleural effusions", "hydrothorax",
          "effusion in the pleural", "pleural fluid",
          "pleural fluid collection", "free pleural fluid",
          "loculated pleural", "loculated effusion",
          "subpulmonic effusion", "minimal effusion",
          "trace effusion", "small effusion", "moderate effusion",
          "large effusion", "bilateral effusion",
          "unilateral effusion"]),
    # 13 — Mosaic attenuation pattern
    (13, ["mosaic", "mosaic attenuation", "mosaic pattern",
          "mosaic perfusion", "air trapping", "air-trapping",
          "patchy attenuation", "geographic attenuation",
          "geographic perfusion"]),
    # 14 — Peribronchial thickening
    (14, ["peribronchial thicken*", "peribronchial thickening",
          "peribronchial", "bronchial wall thicken*",
          "bronchial wall thickening", "thickened bronchial wall",
          "thickened bronchi", "wall thickening of bronchi",
          "tree-in-bud", "tree in bud", "tree-in-bud nodules",
          "peribronchovascular", "peribronchovascular thicken*",
          "bronchovascular thicken*", "bronchovascular bundle thicken*",
          "thickening of bronchovascular", "centrilobular nodul*",
          "centrilobular branching"]),
    # 15 — Consolidation
    (15, ["consolidat*",
          "pneumonia", "pneumonic", "bronchopneumonia",
          "lobar pneumonia", "infectious", "infection", "infective",
          "air bronchogram", "air-bronchogram", "air bronchograms",
          "dense opacification", "dense consolidation",
          "alveolar consolidation", "patchy consolidation"]),
    # 16 — Bronchiectasis
    (16, ["bronchiect*",
          "ectatic bronch*",
          "bronchial ectasi*", "cylindric bronchiect*",
          "varicose bronchiect*", "cystic bronchiect*",
          "traction bronchiect*", "dilated bronchi", "dilated bronchus",
          "dilatation of bronchi", "bronchial dilatation"]),
    # 17 — Interlobular septal thickening
    (17, ["interlobular septal thicken*", "interlobular septal thickening",
          "septal thicken*", "septal thickening",
          "thickened interlobular septa", "thickened septa",
          "crazy paving", "crazy-paving", "crazy pavement",
          "smooth septal thicken*", "nodular septal thicken*",
          "kerley", "kerley b line", "kerley b lines",
          "kerley-b line"]),
]


# Phrases that negate everything in the same clause (lowercased).
_NEGATION_PATTERNS = [
    re.compile(r"\bno\s+(?:evidence\s+of\s+|definite\s+|significant\s+|acute\s+)?"),
    re.compile(r"\bnot\s+(?:seen|present|identified|appreciated|noted|evident|observed)\b"),
    re.compile(r"\bwithout\s+(?:any\s+|evidence\s+of\s+)?"),
    re.compile(r"\bnegative\s+for\b"),
    re.compile(r"\bfree\s+of\b"),
    re.compile(r"\bruled?\s+out\b"),
    re.compile(r"\babsent\b"),
    re.compile(r"\bunremarkable\b"),
    re.compile(r"\bnormal\s+(?:appearance|appearing|in\s+appearance)\b"),
]
_CLAUSE_SPLIT = re.compile(r"\s*[;,]\s+|\s+\bbut\b\s+|\s+\bhowever\b\s+|\s+\bwhereas\b\s+")


def _kw_pattern(kw: str) -> re.Pattern:
    """Compile a whole-word regex for a keyword. Substring matching caused
    false positives on short acronyms (e.g. 'ett' inside 'silhouette',
    'icd' inside 'incidental'); requiring `\\b` boundaries on each side
    eliminates that class of error.

    Trailing `*` (e.g. 'infiltrat*', 'consolidat*', 'bronchiect*') means
    "stem — allow any morphological suffix": compiles to `\\bSTEM\\w*\\b`
    so `'consolidat*'` matches consolidation/consolidative/consolidated etc.
    Use `*` for medical word stems that have many morphological variants;
    keep the bare form for whole words and short tokens where suffix-bleed
    would cause false positives (e.g. 'tube' must not match 'tubular').
    Hyphens are preserved via re.escape, so 'tree-in-bud' works as-is.
    """
    kw = kw.lower()
    if kw.endswith("*"):
        return re.compile(r"\b" + re.escape(kw[:-1]) + r"\w*\b")
    return re.compile(r"\b" + re.escape(kw) + r"\b")


_CLASS_KW_PATTERNS: Dict[int, List[Tuple[str, re.Pattern]]] = {}


def _is_negated_clause(clause_lower: str) -> bool:
    for pat in _NEGATION_PATTERNS:
        if pat.search(clause_lower):
            return True
    return False


def apply_finding_rules(text: str) -> List[int]:
    """text -> list of CT-RATE class indices, de-duplicated.

    Two passes per (non-negated) clause:
      1. The regex rule set (`_FINDING_RULES`) — strict, originally tuned for
         CT-RATE-style report sentences.
      2. Class-keyword substring fallback (`_CLASS_KEYWORDS`) — adds matches
         from VLM free-text that doesn't follow the radiology dictation style.

    Clauses split on `, ; but however whereas`; clauses containing a negation
    phrase (e.g. "no pleural effusion", "without consolidation", "ruled out
    pneumothorax") are dropped before matching.
    """
    classes: List[int] = []
    for clause in _CLAUSE_SPLIT.split(text):
        c = clause.strip().lower()
        if not c or _is_negated_clause(c):
            continue
        for pattern, class_names in _FINDING_RULES:
            if re.search(pattern, c):
                for cn in class_names:
                    ci = CATEGORY_TO_IDX.get(cn)
                    if ci is not None and ci not in classes:
                        classes.append(ci)
        for ci, kws in _CLASS_KEYWORDS:
            if ci in classes:
                continue
            for kw, pat in _CLASS_KW_PATTERNS[ci]:
                if pat.search(c):
                    classes.append(ci)
                    break
    return classes


def load_finding_mapping() -> Optional[Dict[str, List[int]]]:
    """Load the precomputed finding -> class mapping (built by 3dvit9.py)."""
    if not FINDING_MAP_JSON.exists():
        return None
    with open(FINDING_MAP_JSON) as f:
        raw = json.load(f)
    return {k.strip().lower(): v for k, v in raw.items()}


_CLASS_KW_LOOKUP: Dict[int, List[str]] = {ci: kws for ci, kws in _CLASS_KEYWORDS}
_CLASS_KW_PATTERNS = {ci: [(kw, _kw_pattern(kw)) for kw in kws]
                      for ci, kws in _CLASS_KEYWORDS}


def find_class_keyword_span(text: str, class_idx: int
                            ) -> Optional[Tuple[int, int]]:
    """Locate the first occurrence of any keyword for `class_idx` in `text`.

    Returns (char_start, char_end) in `text` or None if nothing matches.
    Used by the XAI driver to target *only* the disease span (e.g. "lung
    opacity"), not the whole finding sentence which would dilute attribution
    onto generic report phrasing.
    """
    if class_idx is None:
        return None
    lower = text.lower()
    cat_name = CATEGORIES[class_idx].lower() if 0 <= class_idx < len(CATEGORIES) else None
    candidates: List[str] = []
    if cat_name:
        candidates.append(cat_name)
    candidates.extend(_CLASS_KW_LOOKUP.get(class_idx, []))
    best: Optional[Tuple[int, int]] = None
    for kw in candidates:
        if not kw:
            continue
        m = _kw_pattern(kw).search(lower)
        if m is None:
            continue
        if best is None or m.start() < best[0]:
            best = (m.start(), m.end())
    return best


# ---------------------------------------------------------------------------
# Report parsing: split a generated paragraph into (sentence, classes, span)
# ---------------------------------------------------------------------------
# Split on whitespace/newline after terminal punctuation OR on a period that
# is immediately followed by a capital letter (handles VLM outputs that emit
# ".The left lung..." with no space).
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])")


def parse_report_findings(report_text: str
                          ) -> List[Dict]:
    """Greedy sentence-split; tag each sentence with its matched class indices.

    Returns a list of dicts:
        [{ 'text': '...', 'classes': [3, 12], 'char_start': 0, 'char_end': 84 }, ...]

    Sentences with NO class match are dropped. Spans are absolute character
    offsets in the original `report_text`, suitable for token-mapping with
    `m3d_model.char_span_to_token_span`.
    """
    out = []
    pos = 0
    parts = _SENT_BOUNDARY.split(report_text)
    cursor = 0
    for sent in parts:
        if not sent or not sent.strip():
            cursor += len(sent) + 1
            continue
        # Locate this sentence in the original text starting from `pos`.
        idx = report_text.find(sent, pos)
        if idx < 0:
            pos += len(sent)
            continue
        classes = apply_finding_rules(sent)
        if classes:
            out.append({
                "text": sent.strip(),
                "classes": classes,
                "char_start": idx,
                "char_end": idx + len(sent),
            })
        pos = idx + len(sent)
    return out


# ---------------------------------------------------------------------------
# Ground-truth reports (for control: feed GT report into the XAI loop)
# ---------------------------------------------------------------------------
def load_ground_truth_reports() -> Dict:
    with open(REPORTS_JSON) as f:
        return json.load(f)


def get_report_key(volume_name: str) -> str:
    """'train_0001_b_2.nii.gz' -> 'train_0001_b.nii.gz' (reports are per-series)."""
    base = volume_name.replace(".nii.gz", "")
    parts = base.split("_")
    return "_".join(parts[:-1]) + ".nii.gz"


def format_ground_truth_report(report: Dict) -> str:
    lines = []
    findings = report.get("Findings", {})
    for section, sentences in findings.items():
        if sentences:
            lines.append(f"{section}:")
            for s in sentences:
                lines.append(f"  {s}")
    impressions = report.get("Impressions", "")
    if impressions:
        lines.append(f"\nImpressions: {impressions}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lightweight quick-look (used by smoke test)
# ---------------------------------------------------------------------------
def list_test_with_gt(max_n: Optional[int] = None) -> List[str]:
    """Test-split volumes that have a per-class GT cache on disk."""
    split = get_rex80_split()
    test = split.get("test") or split.get("val") or []
    out = [n for n in test if perclass_cache_path(n).exists()]
    if max_n is not None:
        out = out[:max_n]
    return out
