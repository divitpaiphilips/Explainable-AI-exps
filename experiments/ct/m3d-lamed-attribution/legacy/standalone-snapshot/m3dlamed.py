"""
m3dlamed.py
===========

Dataset / IO utilities for the chest-CT pipeline. Only the data-handling
helpers are exposed here; the original full module also contained an M3DLaMed
model wrapper that is no longer needed by customvlm.py.

Exports:
    DATASET_JSON, REPORTS_JSON, CTRATE_REPO, DATASET_DIR
    ctrate_volume_name_to_path
    load_ct_volume               (downloads, returns numpy, frees disk after read)
    load_ground_truth_reports    (returns split-nested dict)
    get_report_key
    format_ground_truth_report
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

import nibabel as nib
import numpy as np
from huggingface_hub import hf_hub_download


DATASET_DIR  = "local/chestctdataset"
DATASET_JSON = f"{DATASET_DIR}/dataset.json"
REPORTS_JSON = f"{DATASET_DIR}/reports_dataset.json"
CTRATE_REPO  = "ibrahimhamamci/CT-RATE"


# ============================================================================
# CT volume IO
# ============================================================================
def ctrate_volume_name_to_path(name: str) -> str:
    """'train_0001_b_2.nii.gz' -> 'dataset/train/train_0001/train_0001_b/train_0001_b_2.nii.gz'"""
    base = name.replace(".nii.gz", "")
    parts = base.split("_")
    split, patient_id, series = parts[0], parts[1], parts[2]
    return f"dataset/{split}/{split}_{patient_id}/{split}_{patient_id}_{series}/{name}"


def load_ct_volume(name: str, ct_volumes_dir: Optional[str] = None) -> np.ndarray:
    """Load a CT volume from a local CT-RATE mirror or download it from HF.

    Returns a (H, W, D) float32 array.

    After download, BOTH the snapshot symlink and the underlying blob are
    removed from the HF cache so disk usage stays bounded across long runs.
    """
    if ct_volumes_dir:
        local_path = Path(ct_volumes_dir) / name
        if local_path.exists():
            return nib.load(str(local_path)).get_fdata().astype(np.float32)
        local_path2 = Path(ct_volumes_dir) / ctrate_volume_name_to_path(name)
        if local_path2.exists():
            return nib.load(str(local_path2)).get_fdata().astype(np.float32)

    print(f"  Downloading {name} from CT-RATE ...")
    local_file = hf_hub_download(
        CTRATE_REPO, ctrate_volume_name_to_path(name), repo_type="dataset",
    )
    data = nib.load(local_file).get_fdata().astype(np.float32)

    # Free disk after read. HF cache stores the real bytes in blobs/<sha> and
    # exposes them as a symlink under snapshots/. We must unlink BOTH or the
    # ~300 MB blob stays on disk forever.
    try:
        cached = Path(local_file)
        blob_target = None
        try:
            if cached.is_symlink():
                blob_target = Path(os.readlink(cached))
                if not blob_target.is_absolute():
                    blob_target = (cached.parent / blob_target).resolve()
        except Exception:
            blob_target = None
        if cached.exists() or cached.is_symlink():
            cached.unlink()
        if blob_target is not None and blob_target.exists():
            blob_target.unlink()
        # Prune now-empty snapshot subdirs up to the dataset root.
        for parent in cached.parents:
            if parent.name.startswith("datasets--"):
                break
            try:
                parent.rmdir()
            except OSError:
                break
    except Exception:
        pass
    return data


# ============================================================================
# Ground-truth reports
# ============================================================================
def load_ground_truth_reports() -> Dict:
    """Returns the split-nested dict {train: {key: report}, val: {...}, test: {...}}."""
    with open(REPORTS_JSON) as f:
        return json.load(f)


def get_report_key(volume_name: str) -> str:
    """'train_0001_b_2.nii.gz' -> 'train_0001_b.nii.gz'"""
    base = volume_name.replace(".nii.gz", "")
    parts = base.split("_")
    return "_".join(parts[:-1]) + ".nii.gz"


def format_ground_truth_report(report: Dict) -> str:
    """Convert the structured report dict into a flat readable string."""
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
