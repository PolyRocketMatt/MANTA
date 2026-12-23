"""One-at-a-time changes of PairwiseConfig (non-rigid part). usage: sens_pair.py prepare | <task> <n_tasks>"""
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

import manta
from sens_common import CACHE, WARP_SEEDS, Atlas, describe, domain_inputs, halves, make_config, save, warp_scores, worked_example

SETTINGS = [{}] + [{k: v} for k, values in (
    ("lattice_start", (0.125, 0.5)), ("deformation_scale", (0.003, 0.03, 0.1)), ("magnitude_scale", (0.05, 1.0)), ("max_control_points", (400, 4000)),
    ("image_sigma_start", (0.04, 0.16)), ("image_sigma_floor", (1.25, 5.0, 10.0)), ("lattice_per_sigma", (2.0, 8.0)), ("image_max_domain_level", (0, 2)),
    ("schedule", ("fixed",)), ("affine_stage", (False,)), ("affine_replaces_first_level", (False,)), ("pixels_per_sigma", (1.0, 4.0)),
    ("image_max_iter", (20, 400)), ("image_outer", (1, 6)), ("image_dof", (1.0, None)), ("image_precondition", (None, "always")),
    ("prior_on_residual", (True,)), ("overlap_mask", (True,)), ("auto_deformation_scale", ((0.003, 0.01, 0.03),)),
    ("point_mode", ("never", "always")), ("point_gate_tol", (0.0, 0.5)), ("point_refinements", (1,)), ("point_domain_level", (0, 2)),
    ("point_sigma_start", (1.0, 4.0)), ("point_sigma_min", (0.25, 3.0)), ("point_max_iter", (5, 100)), ("point_tol", (0.001, 0.2)),
    ("w_init", (0.01, 0.3)), ("w_prior", ((1.0, 1.0), (1.0, 1e5))), ("nu_init", (0.05, 0.8)), ("learn_nu", (False,)),
    ("alpha_prior_shape", (0.01, 1e4)), ("learn_alpha", (False,)), ("tears", (True,)), ("k_min", (2, 32)), ("k_max", (16, 128)),
    ("fold_threshold", (0.0, 0.8)), ("deflate_information", (False,)), ("max_posterior_points", (300, 4000)), ("use_domains", (False,))) for v in values]
SETTINGS += [{"tears": True, "tears_dof": 10.0}]
ROTATED = [{}, {"rotation_search": True}, {"rotation_search": True, "rotation_step": 5.0}, {"rotation_search": True, "rotation_range": 10.0}]


def prepare(seed):
    slices, displaced = halves(seed)
    _, embeddings = manta.fit_joint_representation(slices, normalized_input=False, seed=42, nmf_solver="online", verbose=False)
    domains = manta.DomainModel(n_domains=16, levels=(4, 8), seed=42).fit(slices, embeddings)
    pickle.dump((displaced, slices[1].coords, domain_inputs(domains), slices[0].coords), open(CACHE / f"warp_{seed}.pkl", "wb"))


if sys.argv[1] == "prepare":
    Parallel(n_jobs=3)(delayed(prepare)(s) for s in WARP_SEEDS)
    d = worked_example()
    centred = d["perturbed"] - d["perturbed"].mean(0)
    pickle.dump(dict(rigid=d["rigid"].source_transformed, rotated=centred, target=d["raw_coords"][1], domains=domain_inputs(d["domains"]),
                     default=d["result"].transform()), open(CACHE / "pair.pkl", "wb"))
    sys.exit()

task, n_tasks = int(sys.argv[1]), int(sys.argv[2])
pair = pickle.load(open(CACHE / "pair.pkl", "rb"))
atlas = Atlas(pair["target"])
jobs = [("pair", s) for s in SETTINGS] + [("rotated", s) for s in ROTATED] + [(f"warp_{i}", s) for s in SETTINGS for i in WARP_SEEDS]
jobs = [("pair", {})] * (task > 0) + jobs[task::n_tasks]                          # every task times the default itself


def run(kind, setting):
    cfg = make_config(**setting)
    row = dict(kind=kind, setting=repr(setting), task=task)
    try:
        if kind.startswith("warp"):
            source, target, inputs, truth = pickle.load(open(CACHE / f"{kind}.pkl", "rb"))
        else:
            source, target, inputs = pair["rigid" if kind == "pair" else "rotated"], pair["target"], pair["domains"]
        t = time.perf_counter()
        r = manta.align_non_rigid(source, target, *inputs, config=cfg, backend="numpy", verbose=False)
        row["seconds"] = time.perf_counter() - t
        row.update(describe(r))
        if kind.startswith("warp"):
            row.update(warp_scores(r, truth))
        else:
            xy = r.transform()
            row.update(atlas(xy), change=float(np.median(np.linalg.norm(xy - pair["default"], axis=1))))
    except Exception as e:                                                            # a setting that fails is itself a result
        row["failed"] = f"{type(e).__name__}: {e}"
    print(row["kind"], row["setting"], {k: round(v, 3) for k, v in row.items() if k in ("seconds", "region", "error", "cover", "change", "sd")}, row.get("failed", ""), flush=True)
    return row


save(f"pair_{task}", Parallel(n_jobs=5)(delayed(run)(*j) for j in jobs))
