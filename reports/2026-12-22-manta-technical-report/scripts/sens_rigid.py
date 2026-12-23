"""One-at-a-time changes of the rigid parameters: net angle for 24 rotated copies of section 75 and three seeds."""
import time

import numpy as np
from joblib import Parallel, delayed

import manta
from run_pair import rotate
from sens_common import make_config, save, worked_example

SETTINGS = [{}] + [{k: v} for k, values in (
    ("scales", ((1000.0,), (500.0,), (250.0,), (2000.0, 1000.0, 500.0, 250.0), (1000.0, 500.0, 250.0, 125.0))), ("min_bin_points", (4, 64)),
    ("min_similarity", (0.7, 0.9)), ("mutual_match", (False,)), ("ransac_min_samples", (2, 6)), ("ransac_iter", (200, 10000)),
    ("fold_threshold", (0.05, 0.2, 0.5, 1.0)), ("ransac_threshold", (0.05, None)), ("allow_scaling", (True,)), ("weigh_voxel_count", (False,))) for v in values]
d = worked_example()
source, target = d["raw_coords"]
features = [np.concatenate(e, 1) for e in d["embeddings"]]


def run(setting, angle, seed):
    t = time.perf_counter()
    try:
        r = manta.align_rigid(rotate(source, angle, np.zeros(2)), target, *features, make_config(seed=seed, **setting), verbose=False)
    except Exception as e:
        return dict(setting=repr(setting), angle=angle, seed=seed, failed=f"{type(e).__name__}: {e}")
    net = float(np.degrees(np.arctan2(r.R[1, 0], r.R[0, 0]))) + angle
    return dict(setting=repr(setting), angle=angle, seed=seed, net=(net + 180) % 360 - 180, scale=float(r.s), seconds=time.perf_counter() - t,
                inliers=[h.get("n_inliers", 0) for h in r.history], matches=[h["n_matches"] for h in r.history])


rows = Parallel(n_jobs=16)(delayed(run)(s, a, seed) for s in SETTINGS for a in range(-180, 180, 15) for seed in (42, 43, 44))
save("rigid", rows)
for s in SETTINGS:
    own = [r for r in rows if r["setting"] == repr(s)]
    net = np.abs([r["net"] for r in own if "net" in r])
    print(s, "failed", sum("failed" in r for r in own), "within 2", np.round((net <= 2).mean(), 2), "median", np.round(np.median(net), 2), "max", np.round(net.max(), 1),
          "s", round(np.median([r["seconds"] for r in own if "net" in r]), 2), "scale", np.round(np.ptp([r["scale"] for r in own if "net" in r]), 3))
