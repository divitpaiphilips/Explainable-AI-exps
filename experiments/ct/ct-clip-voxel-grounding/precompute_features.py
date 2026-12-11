"""
precompute_features.py
======================

One-time pass that extracts CT-CLIP CTViT features for every train + val
volume in the ReXGroundingCT split and saves them to disk so the
classifier-head trainer can do many fast epochs without ever touching the
encoder.

Output: <CACHE_DIR>/<scan_stem>.npz with key 'feats' shape (24, 24, 24, 512)
        fp16, ~12 MB per scan.

The cache is shared with `customvlm/feature_cache/` (1763 train scans were
already extracted there for the VLM work). We only fill in what's missing.

Resumable: skips files that already exist.

Usage
-----
    # Extract everything missing for train + val on GPU 1:
    python precompute_features.py --gpu 1

    # Smoke (just 4 scans):
    python precompute_features.py --gpu 1 --max 4
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

_THIS_DIR = Path(__file__).resolve().parent
_CUSTOMVLM_DIR = _THIS_DIR.parent / "customvlm"

# Reuse the IO + preprocessing + vision-tower from customvlm.
sys.path.insert(0, str(_CUSTOMVLM_DIR))
_spec = importlib.util.spec_from_file_location(
    "_customvlm", str(_CUSTOMVLM_DIR / "customvlm.py")
)
_cvlm = importlib.util.module_from_spec(_spec)
sys.modules["_customvlm"] = _cvlm   # required for dataclass introspection
_spec.loader.exec_module(_cvlm)

CTCLIPVisionTower             = _cvlm.CTCLIPVisionTower
preprocess_volume_for_ctclip  = _cvlm.preprocess_volume_for_ctclip
load_ct_volume                = _cvlm.load_ct_volume
DATASET_JSON                  = _cvlm.DATASET_JSON

# Use the existing shared cache so we don't re-extract the 1763 already done.
CACHE_DIR = _CUSTOMVLM_DIR / "feature_cache"


def _load_split_names(split: str):
    if split == "ctrate-val":
        # Pull the leakage-free CT-RATE valid name list from 3dvit.py.
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_three_dvit", str(_THIS_DIR / "3dvit.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_three_dvit"] = mod
        spec.loader.exec_module(mod)
        return mod.get_ctrate_clean_val_names()
    with open(DATASET_JSON) as f:
        data = json.load(f)
    # dedup by 'name' preserving order
    seen, out = set(), []
    for it in data[split]:
        nm = it["name"]
        if nm not in seen:
            seen.add(nm)
            out.append(nm)
    return out


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{Path(name).stem}.npz"


def _missing(names):
    return [n for n in names if not _cache_path(n).exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    choices=["train", "val", "test", "ctrate-val"],
                    help="ctrate-val = full leakage-free CT-RATE valid set (~2062 vols)")
    ap.add_argument("--max", type=int, default=None,
                    help="Cap the number of NEW scans extracted this run (debug).")
    ap.add_argument("--ct-volumes-dir", type=str, default=None)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for CTViT feature extraction.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    todo = []
    for sp in args.splits:
        names = _load_split_names(sp)
        miss  = _missing(names)
        print(f"[plan] {sp}: total={len(names)}  cached={len(names)-len(miss)}  missing={len(miss)}")
        todo.extend(miss)

    if args.max is not None:
        todo = todo[: args.max]

    print(f"[plan] will extract {len(todo)} scans into {CACHE_DIR}")
    if not todo:
        print("[plan] nothing to do.")
        return

    print("[init] building CT-CLIP vision tower ...")
    vit = CTCLIPVisionTower(device="cuda:0", dtype=torch.float32)
    vit.eval()

    t0 = time.time()
    n_ok = n_fail = 0
    pbar = tqdm(todo, desc="extract", unit="vol", dynamic_ncols=True, mininterval=0.5)
    for name in pbar:
        cp = _cache_path(name)
        if cp.exists():
            continue
        try:
            vol_hwd = load_ct_volume(name, ct_volumes_dir=args.ct_volumes_dir)
        except Exception as e:
            tqdm.write(f"  {name}  LOAD FAIL: {type(e).__name__}: {e}")
            n_fail += 1
            continue
        try:
            vol_t = preprocess_volume_for_ctclip(vol_hwd)        # (1,1,240,480,480)
            with torch.no_grad():
                feats = vit(vol_t)                               # (1,24,24,24,512)
            feats = feats[0].to(torch.float16).cpu().numpy()
            tmp = cp.with_name(cp.name + ".tmp")  # write to a real file handle to avoid numpy's .npz auto-suffix
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, feats=feats)
            os.replace(tmp, cp)
            n_ok += 1
        except Exception as e:
            tqdm.write(f"  {name}  EXTRACT FAIL: {type(e).__name__}: {e}")
            n_fail += 1
            continue
        finally:
            del vol_hwd
            torch.cuda.empty_cache()
            gc.collect()
        pbar.set_postfix(ok=n_ok, fail=n_fail)

    print(f"[done] extracted={n_ok} failed={n_fail} elapsed={(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
