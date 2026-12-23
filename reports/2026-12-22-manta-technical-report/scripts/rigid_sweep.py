"""Rigid alignment of 75 -> 76 for rotated copies of the source: error against the run on the unrotated source.

tolerance 0.1 is what align_rigid uses with the default configuration; 0.5 is the value of ransac_threshold."""
import json
import pickle

import numpy as np
from joblib import Parallel, delayed

import manta
from common import RAW, pair_config
from run_pair import rotate

d = pickle.load(open(RAW / "pair_75_76.pkl", "rb"))
source, target = d["raw_coords"]
features = [np.concatenate(e, 1) for e in d["embeddings"]]


def run(angle, tolerance, seed):
    moved = rotate(source, angle, np.zeros(2))
    r = manta.align_rigid(moved, target, *features, pair_config(fold_threshold=tolerance, seed=seed), verbose=False)
    total = float(np.degrees(np.arctan2(r.R[1, 0], r.R[0, 0]))) + angle          # rotation applied to the original source
    return dict(angle=angle, tolerance=tolerance, seed=seed, net_angle=(total + 180) % 360 - 180,
                net_shift=r.t.tolist(), inliers=[h.get("n_inliers", 0) for h in r.history],
                matches=[h["n_matches"] for h in r.history], xy=r.source_transformed[::50].tolist())


jobs = [(a, t, s) for t in (0.1, 0.5) for a in range(-180, 180, 15) for s in (42, 43, 44)]
rows = Parallel(n_jobs=16)(delayed(run)(*j) for j in jobs)
json.dump(rows, open(RAW / "rigid_sweep.json", "w"))
for t in (0.1, 0.5):
    net = np.array([r["net_angle"] for r in rows if r["tolerance"] == t])
    print(t, "median", np.median(net), "IQR", np.percentile(net, [25, 75]), "within 2 deg of median", (abs(net - np.median(net)) < 2).mean(),
          "max dev", abs(net - np.median(net)).max(), "zero angle", [r["net_angle"] for r in rows if r["tolerance"] == t and r["angle"] == 0])
