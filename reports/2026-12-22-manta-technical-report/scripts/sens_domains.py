"""One-at-a-time changes of the representation and domain parameters, followed by the default non-rigid registration.
usage: sens_domains.py <task> <n_tasks>"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import normalized_mutual_info_score

import manta
from common import load_slice, pair_config
from manta.core.graph import random_walk
from sens_common import WARP_SEEDS, Atlas, describe, domain_inputs, halves, save, warp_scores, worked_example

REP = [("n_pcs", (10, 50)), ("n_nmf", (6, 25)), ("target_sum", (1e3, 1e5)), ("max_fit_cells", (5000, 200000)), ("nmf_solver", ("sklearn",)), ("nnls_iter", (20,)),
       ("nmf_kwargs", (dict(max_epochs=1), dict(max_epochs=20)))]
DOM = [("n_domains", (8, 32)), ("levels", ((4,), (8,), (2, 4, 8))), ("beta", (0.0, 4.0)), ("n_iter", (1, 20)), ("n_features", (8, 40)), ("n_diffusion", (0, 4)),
       ("k_graph", (5, 30)), ("balanced", (True,)), ("max_fit_cells", (5000, 200000))]
SETTINGS = [({}, {}, 42)] + [({k: v}, {}, 42) for k, values in REP for v in values] + [({}, {k: v}, 42) for k, values in DOM for v in values] + \
           [({}, {}, s) for s in (1, 2, 3, 4)]
task, n_tasks = int(sys.argv[1]), int(sys.argv[2])
jobs = [(kind, s) for s in SETTINGS for kind in ("pair", *(f"warp_{i}" for i in WARP_SEEDS))][task::n_tasks]
d = worked_example()
atlas = Atlas(d["raw_coords"][1])
start, default = d["rigid"].source_transformed, d["result"].transform()


def atlas_information(labels):
    """Normalised mutual information between domains and CCF regions over the annotated cells of both sections."""
    region = np.concatenate([o[0] for o in atlas.obs])
    known = ~pd.isna(region)
    return float(normalized_mutual_info_score(region[known].astype(str), labels[known]))


def run(kind, setting):
    rep, dom, seed = setting
    row = dict(kind=kind, rep=repr(rep), dom=repr(dom), seed=seed)
    try:
        if kind == "pair":
            slices = [load_slice(75, 0.0), load_slice(76, 100.0)]
            manta.center(slices, verbose=False)
            source = start
        else:
            slices, source = halves(int(kind[-1]))
        t = time.perf_counter()
        _, embeddings = manta.fit_joint_representation(slices, **{**dict(normalized_input=False, seed=seed, nmf_solver="online", verbose=False), **rep})
        row["seconds_rep"], t = time.perf_counter() - t, time.perf_counter()
        domains = manta.DomainModel(**{**dict(n_domains=16, levels=(4, 8), seed=seed), **dom}).fit(slices, embeddings)
        row["seconds_dom"], t = time.perf_counter() - t, time.perf_counter()
        r = manta.align_non_rigid(source, slices[1].coords, *domain_inputs(domains), config=pair_config(), backend="numpy", verbose=False)
        row["seconds"] = time.perf_counter() - t
        row.update(describe(r))
        labels = [domains.labels(i) for i in (0, 1)]
        W = random_walk(domains.graphs[0])
        rows = np.repeat(np.arange(W.shape[0]), np.diff(W.indptr))
        row["agreement"] = float((labels[0][rows] == labels[0][W.indices]).mean())
        if kind == "pair":
            xy = r.transform()
            row.update(atlas(xy), change=float(np.median(np.linalg.norm(xy - default, axis=1))),
                       nmi=atlas_information(np.concatenate(labels)))
        else:
            row.update(warp_scores(r, slices[0].coords))
    except Exception as e:
        row["failed"] = f"{type(e).__name__}: {e}"
    print(kind, rep, dom, seed, {k: round(v, 3) for k, v in row.items() if k in ("seconds_rep", "seconds_dom", "region", "error", "cover", "change", "nmi", "agreement")}, row.get("failed", ""), flush=True)
    return row


save(f"domains_{task}", Parallel(n_jobs=5)(delayed(run)(*j) for j in jobs))
