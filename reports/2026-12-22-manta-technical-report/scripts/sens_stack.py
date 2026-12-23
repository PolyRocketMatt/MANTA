"""One-at-a-time changes of StackConfig on the common-frame stack. usage: sens_stack.py prepare | <task> <n_tasks>"""
import pickle
import sys
import time
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed

import manta
from common import RAW, load_slice, pair_config
from manta.core.graph import median_spacing
from manta.metrics.stack_metrics import correction_smoothness, loso_divergence
from manta.reconstruction.reconcile import _common_frame, _pair_list, reconcile_pairs
from manta.reconstruction.stack import assemble
from sens_common import CACHE, save

if sys.argv[1] == "prepare":
    s = pickle.load(open(RAW / "stack_common_frame.pkl", "rb"))
    slices = [load_slice(k, z) for k, z in zip(s["sections"], s["z"])]
    manta.center(slices, verbose=False)
    _, embeddings = manta.fit_joint_representation(slices, normalized_input=False, seed=42, nmf_solver="online", verbose=False)
    domains = manta.DomainModel(seed=42).fit(slices, embeddings)
    posteriors, cfg, start = [domains.posteriors(k) for k in range(len(slices))], pair_config(), s["start"]
    lattice, extent = _common_frame(start, cfg)
    spacing, memberships = float(np.median([median_spacing(c) for c in start])), [domains.membership(level) for level in domains.levels]
    jobs = _pair_list(len(slices), 1, "forward") + _pair_list(len(slices), 1, "backward")
    results = Parallel(n_jobs=8)(delayed(manta.align_non_rigid)(start[a], start[b], posteriors[a], posteriors[b], domains.prior(), memberships, cfg,
                                                                lattice=lattice, extent=extent, spacing=spacing, verbose=False) for a, b in jobs)
    pickle.dump(dict(results=dict(zip(jobs, results)), posteriors=posteriors, start=start, centred=s["centred"], z=s["z"], extent=extent,
                     default=s["aligned"]), open(CACHE / "stack.pkl", "wb"))
    sys.exit()

BASE = manta.StackConfig(artefact_scale=0.05)
SETTINGS = [(k, v) for k, values in (
    ("default", (None,)), ("artefact_scale", (0.01, 0.02, 0.2)), ("ridge_scale", (0.01, 0.5)), ("learn_ridge", (True,)), ("anatomy_scale", (0.01, 0.25)),
    ("anatomy_spatial", (0.01, 1.0)), ("robust", (False,)), ("pair_dof", (0.5, 100.0)), ("n_iter", (1, 15)), ("n_samples", (2, 32)), ("info_tol", (1e-4, 1e-2)),
    ("solver", ("cg",)), ("learn", (False,)), ("auto_scales", (True,)), ("calibrate", (True,)), ("seed", (1, 2)), ("skip", (0,)),
    ("mode", ("forward", "backward", "product"))) for v in values]
task, n_tasks = int(sys.argv[1]), int(sys.argv[2])
c = pickle.load(open(CACHE / "stack.pkl", "rb"))
forward = {p: r for p, r in c["results"].items() if p[0] < p[1]}
backward = {p: r for p, r in c["results"].items() if p[0] > p[1]}
rows = []
for name, value in SETTINGS[task::n_tasks]:
    row = dict(name=name, value=repr(value))
    try:
        t = time.perf_counter()
        pairs = reconcile_pairs(forward, backward, value if name == "mode" else "consensus")
        if name == "skip":
            pairs = {p: r for p, r in pairs.items() if p[1] - p[0] <= value + 1}
        cfg = replace(BASE, **{name: value}) if name not in ("default", "skip", "mode") else BASE
        stack = assemble(c["start"], c["z"], pairs, cfg, extent=c["extent"])
        row["seconds"] = time.perf_counter() - t
        aligned = [stack.aligned(k, x) for k, x in enumerate(c["start"])]
        loso, smooth = loso_divergence(c["centred"], aligned, c["posteriors"], c["z"]), correction_smoothness(c["start"], aligned, c["z"])
        rms = lambda f: float(np.sqrt(np.mean([(stack.lattice.displacement(x, f[k]) ** 2).sum(1).mean() for k, x in enumerate(c["start"])])))
        row.update(loso=1e3 * loso["mean_excess"], smooth=smooth["smooth_fraction"], u=rms(stack.u), M=rms(stack.M), beta=stack.beta, eta=float(np.mean(stack.eta)),
                   sd=float(np.median(np.concatenate([stack.aligned_sd(k, x) for k, x in enumerate(c["start"])]))), tau_low=int(sum(v < 0.5 for v in stack.tau.values())),
                   change=float(np.median(np.concatenate([np.linalg.norm(a - b, axis=1) for a, b in zip(aligned, c["default"])]))), dispersion=stack.dispersion,
                   scale_um=stack.artefact_scale_um)
    except Exception as e:
        row["failed"] = f"{type(e).__name__}: {e}"
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    rows.append(row)
    save(f"stack_{task}", rows)
