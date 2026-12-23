"""Does the posterior sd rank cells by their true error? Known deformation of 100 um, three splits (inputs of sens_pair.py)."""
import json
import pickle

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

import manta
from common import RAW
from sens_common import CACHE, WARP_SEEDS, make_config


def run(seed):
    source, target, inputs, truth = pickle.load(open(CACHE / f"warp_{seed}.pkl", "rb"))
    r = manta.align_non_rigid(source, target, *inputs, config=make_config(), backend="numpy", verbose=False)
    error, sd = np.linalg.norm(r.transform() - truth, axis=1), r.disp_sd
    quarter = np.digitize(sd, np.percentile(sd, [25, 50, 75]))
    return dict(seed=seed, spearman=float(spearmanr(sd, error)[0]), median_error_by_sd_quarter=[float(np.median(error[quarter == q])) for q in range(4)])


rows = Parallel(n_jobs=3)(delayed(run)(s) for s in WARP_SEEDS)
json.dump(rows, open(RAW / "sd_ranking.json", "w"), indent=1)
print(rows)
