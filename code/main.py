#!/usr/bin/env python3

import argparse
import glob
import os
import re
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def features_from_array(arr):
    """arr: any numeric ndarray for one sample. Returns 1-D feature vector."""
    a = np.abs(np.asarray(arr, dtype=np.float64)).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.zeros(8)
    pcts = np.percentile(a, [10, 25, 50, 75, 90])
    return np.array([a.mean(), a.std(), a.min(), a.max(), *pcts])


def _label_from_name(path):
    """Widar convention: user1-1-2-3-1.mat -> location is the 3rd numeric field."""
    name = os.path.basename(path)
    nums = re.findall(r"\d+", name)
    # nums[0]=user, [1]=gesture, [2]=location, [3]=orientation, ...
    return int(nums[2]) if len(nums) >= 3 else None


def load_widar_bvp(root):
    from scipy.io import loadmat
    files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))
    X, y = [], []
    for f in files:
        loc = _label_from_name(f)
        if loc is None:
            continue
        try:
            md = loadmat(f)
        except Exception:
            continue
        arrs = [v for k, v in md.items()
                if not k.startswith("__") and isinstance(v, np.ndarray)]
        if not arrs:
            continue
        arr = max(arrs, key=lambda v: v.size)
        X.append(features_from_array(arr))
        y.append(loc)
    return np.array(X), np.array(y)


def load_widar_raw(root):
    import csiread
    files = sorted(glob.glob(os.path.join(root, "**", "*.dat"), recursive=True))
    X, y = [], []
    for f in files:
        loc = _label_from_name(f)
        if loc is None:
            continue
        try:
            csidata = csiread.Intel(f, nrxnum=3, ntxnum=1)
            csidata.read()
            csi = csidata.get_scaled_csi()     
        except Exception:
            continue
        if csi is None or csi.size == 0:
            continue
        X.append(features_from_array(csi))
        y.append(loc)
    return np.array(X), np.array(y)


def make_synthetic(n_locations=5, samples_per_loc=120, seed=0):
    rng = np.random.default_rng(seed)
    n_ant, n_sub, n_pkt = 3, 30, 60

    shared = rng.normal(1.0, 0.15, size=(n_ant, n_sub))         
    sigs = [shared + rng.normal(0, 0.6, size=(n_ant, n_sub))    
            for _ in range(n_locations)]

    X, y = [], []
    for loc in range(n_locations):
        base = sigs[loc]
        for _ in range(samples_per_loc):
            fading = rng.normal(1.0, 0.25, size=(n_ant, n_sub, 1))
            noise = rng.normal(0, 0.4, size=(n_ant, n_sub, n_pkt))
            sample = base[..., None] * fading + noise        
            X.append(features_from_array(np.abs(sample)))
            y.append(loc + 1)
    return np.array(X), np.array(y)


def pick_loader(data_dir):
    if data_dir and os.path.isdir(data_dir):
        if glob.glob(os.path.join(data_dir, "**", "*.mat"), recursive=True):
            return "Widar 3.0 BVP (.mat)", lambda: load_widar_bvp(data_dir)
        if glob.glob(os.path.join(data_dir, "**", "*.dat"), recursive=True):
            return "Widar 3.0 raw CSI (.dat)", lambda: load_widar_raw(data_dir)
    return "SYNTHETIC (no real data found)", make_synthetic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    args = ap.parse_args()

    source, loader = pick_loader(args.data)
    print(f"[data source] {source}")
    X, y = loader()

    if X.size == 0:
        print("No samples loaded. Check the path / filename format.")
        sys.exit(1)

    print(f"[loaded] {X.shape[0]} samples, {X.shape[1]} features, "
          f"{len(np.unique(y))} location classes")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=0)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    acc = accuracy_score(yte, pred)
    chance = 1.0 / len(np.unique(y))
    print(f"\n[accuracy] {acc:.3f}   (chance ~ {chance:.3f})")
    print("\n[confusion matrix] rows=true, cols=pred")
    print(confusion_matrix(yte, pred))
    print("\n[report]")
    print(classification_report(yte, pred, zero_division=0))


if __name__ == "__main__":
    main()