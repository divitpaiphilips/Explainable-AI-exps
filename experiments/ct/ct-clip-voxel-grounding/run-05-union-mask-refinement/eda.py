"""EDA for the run5 dataset (rex80 split of CT-RATE + ReXGroundingCT GT masks)."""
from __future__ import annotations
import json, sys, os, glob
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent                                # local
CHEST = ROOT / "chestctdataset"
SEG_DIR = CHEST / "segmentations"
SEG48_DIR = CHEST / "seg_cache_48"
FEAT_CACHE = ROOT / "3dxai/customvlm/feature_cache"
SPLIT_JSON = HERE.parent / "rex80_split.json"
DATASET_JSON = CHEST / "dataset.json"

# Re-use the CT-RATE category list and label loader from 3dvit2.py
sys.path.insert(0, str(HERE.parent / "run3"))
import importlib.util
spec = importlib.util.spec_from_file_location("_v2", str(HERE.parent / "run3" / "3dvit2.py"))
v2 = importlib.util.module_from_spec(spec); sys.modules["_v2"] = v2
spec.loader.exec_module(v2)
CATEGORIES = v2.CATEGORIES

print("="*80); print("RUN5 EDA — Dataset Overview"); print("="*80)

# ----- 1. Splits -----
split = json.load(open(SPLIT_JSON))
tr, va = split["train"], split["val"]
def pid(n): return "_".join(n.split("_")[:2])
tr_pats, va_pats = {pid(n) for n in tr}, {pid(n) for n in va}
print(f"\n[1] rex80_split.json")
print(f"  train volumes: {len(tr)}   train patients: {len(tr_pats)}")
print(f"  val   volumes: {len(va)}   val   patients: {len(va_pats)}")
print(f"  patient overlap (should be 0): {len(tr_pats & va_pats)}")
print(f"  total volumes: {len(tr)+len(va)}   total patients: {len(tr_pats|va_pats)}")
print(f"  scans/patient mean: train={len(tr)/len(tr_pats):.2f}  val={len(va)/len(va_pats):.2f}")

# scans per patient distribution
from collections import Counter
ctr_tr = Counter(Counter(pid(n) for n in tr).values())
ctr_va = Counter(Counter(pid(n) for n in va).values())
print(f"  train scans/patient hist: {dict(sorted(ctr_tr.items()))}")
print(f"  val   scans/patient hist: {dict(sorted(ctr_va.items()))}")

# ----- 2. Feature cache + GT availability -----
feat_files = {p.stem.replace(".nii","") for p in FEAT_CACHE.glob("*.npz")}
seg_files  = {p.name for p in SEG_DIR.glob("*.nii.gz")}
seg48_files= {p.name for p in SEG48_DIR.glob("*_48.npz")}

def stem(n): return n.replace(".nii.gz","")
def seg48(n): return f"{n.replace('.nii.gz','.nii')}_48.npz"
tr_feat = sum(1 for n in tr if stem(n) in feat_files)
va_feat = sum(1 for n in va if stem(n) in feat_files)
tr_seg  = sum(1 for n in tr if n in seg_files)
va_seg  = sum(1 for n in va if n in seg_files)
tr_seg48= sum(1 for n in tr if seg48(n) in seg48_files)
va_seg48= sum(1 for n in va if seg48(n) in seg48_files)

print(f"\n[2] Cache + GT coverage")
print(f"  feature cache total files: {len(feat_files)}   train hit: {tr_feat}/{len(tr)}   val hit: {va_feat}/{len(va)}")
print(f"  raw seg .nii.gz total:     {len(seg_files)}   train hit: {tr_seg}/{len(tr)}    val hit: {va_seg}/{len(va)}")
print(f"  seg_cache_48 total:        {len(seg48_files)}  train hit: {tr_seg48}/{len(tr)}  val hit: {va_seg48}/{len(va)}")

# ----- 3. CT-RATE multi-abnormality labels -----
print(f"\n[3] CT-RATE multi-abnormality labels ({len(CATEGORIES)} classes)")
labels = v2._load_ctrate_labels()
def label_matrix(names):
    rows, miss = [], 0
    for n in names:
        v = labels.get(n)
        if v is None: miss += 1; continue
        rows.append(v)
    return np.stack(rows) if rows else np.zeros((0,len(CATEGORIES))), miss
Ytr, miss_tr = label_matrix(tr)
Yva, miss_va = label_matrix(va)
print(f"  labelled: train {Ytr.shape[0]}/{len(tr)} (missing {miss_tr})   "
      f"val {Yva.shape[0]}/{len(va)} (missing {miss_va})")
print(f"  labels per volume mean: train={Ytr.sum(1).mean():.2f}   val={Yva.sum(1).mean():.2f}")
print(f"  fraction of all-negative volumes: train={(Ytr.sum(1)==0).mean():.3f}   "
      f"val={(Yva.sum(1)==0).mean():.3f}")

print(f"\n  per-class prevalence (positive fraction):")
print(f"  {'class':40s}  {'train':>8s}  {'val':>8s}")
for i, c in enumerate(CATEGORIES):
    print(f"  {c:40s}  {Ytr[:,i].mean():8.3f}  {Yva[:,i].mean():8.3f}")

# ----- 4. ReXGroundingCT mask statistics (run5's training signal) -----
print(f"\n[4] ReXGroundingCT seg_cache_48 (the actual run5 voxel-level target)")
print(f"    Each .npz holds 'gt' soft mask at the head output resolution (48^3).")
# sample probe a subset for speed
sample_train = [n for n in tr if seg48(n) in seg48_files]
sample_val   = [n for n in va if seg48(n) in seg48_files]
def gt_stats(names, k=400):
    rng = np.random.default_rng(0); idx = rng.choice(len(names), size=min(k,len(names)), replace=False)
    pos_fracs, empty = [], 0; shapes=set()
    for j in idx:
        n = names[j]
        with np.load(SEG48_DIR / seg48(n)) as nz:
            gt = nz["gt"].astype(np.float32)
        shapes.add(gt.shape)
        pf = (gt > 0.5).mean()
        if pf == 0: empty += 1
        pos_fracs.append(pf)
    pf = np.asarray(pos_fracs)
    return dict(n=len(pf), shapes=shapes, empty_frac=empty/len(pf),
                pos_mean=pf.mean(), pos_median=np.median(pf),
                pos_p90=np.percentile(pf,90), pos_max=pf.max())
print(f"  train sample: {gt_stats(sample_train)}")
print(f"  val   sample: {gt_stats(sample_val)}")

# ----- 5. Source of volumes (train_/valid_) -----
print(f"\n[5] Source bucket (CT-RATE original split origin):")
def bucket(names): return Counter(n.split("_")[0] for n in names)
print(f"  train: {dict(bucket(tr))}    val: {dict(bucket(va))}")

# ----- 6. dataset.json sanity -----
ds = json.load(open(DATASET_JSON))
print(f"\n[6] dataset.json (pool feeding rex80 split):")
for k,v in ds.items():
    print(f"  {k}: {len(v)}")

print("\n[done]")
