"""Settings of sens_pair.py that need backend=None: passing a backend to _select_deformation_scale lands in ``callback``."""
import pickle
import time

import numpy as np
from joblib import Parallel, delayed

import manta
from sens_common import CACHE, WARP_SEEDS, Atlas, describe, make_config, save, warp_scores

pair = pickle.load(open(CACHE / "pair.pkl", "rb"))
atlas, setting = Atlas(pair["target"]), {"auto_deformation_scale": (0.003, 0.01, 0.03)}


def run(kind):
    if kind == "pair":
        source, target, inputs = pair["rigid"], pair["target"], pair["domains"]
    else:
        source, target, inputs, truth = pickle.load(open(CACHE / f"{kind}.pkl", "rb"))
    t = time.perf_counter()
    r = manta.align_non_rigid(source, target, *inputs, config=make_config(**setting), verbose=False)
    row = dict(kind=kind, setting=repr(setting), task=-1, seconds=time.perf_counter() - t, **describe(r))
    if kind == "pair":
        xy = r.transform()
        row.update(atlas(xy), change=float(np.median(np.linalg.norm(xy - pair["default"], axis=1))))
    else:
        row.update(warp_scores(r, truth))
    print(row)
    return row


save("pair_extra", Parallel(n_jobs=4)(delayed(run)(k) for k in ("pair", *(f"warp_{i}" for i in WARP_SEEDS))))
