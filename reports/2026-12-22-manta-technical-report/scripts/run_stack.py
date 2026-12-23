"""Ten-section stack (71-80). usage: run_stack.py <reconstruct|common_frame>

reconstruct   manta.reconstruct exactly as in the project notebook (bidirectional, artefact_scale 0.05)
common_frame  sections first chained into one rigid frame with align_rigid; pair fields, reconciliation and assembly
              then operate in that frame (the precondition stated by the assembly model)"""
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

import manta
from common import RAW, load_slice, pair_config
from manta.core.graph import median_spacing
from manta.metrics.stack_metrics import correction_smoothness, loso_divergence
from manta.reconstruction.reconcile import _common_frame, _pair_list, reconcile_pairs
from manta.reconstruction.stack import assemble

mode, SECTIONS, JOBS = sys.argv[1], list(range(71, 81)), 8
slices = [load_slice(k, 100.0 * i) for i, k in enumerate(SECTIONS)]
manta.center(slices, verbose=False)
z = np.array([s.z for s in slices])
centred = [s.coords.copy() for s in slices]
cfg, stack_cfg, out = pair_config(), manta.StackConfig(artefact_scale=0.05), {}
t0 = time.perf_counter()

if mode == "reconstruct":
    rec = manta.reconstruct(slices, z, pair_config=cfg, stack_config=stack_cfg, bidirectional=True, n_jobs=JOBS, verbose=True)
    posteriors = [rec.domains.posteriors(k) for k in range(len(slices))]
    aligned, stack, constraints = [rec.aligned(k) for k in range(len(slices))], rec.stack, rec.pairs
    refined, start, table = [p.argmax(1) for p in rec.refined_posteriors], centred, rec.pair_table()
    out["timings"] = rec.timings
else:
    _, embeddings = manta.fit_joint_representation(slices, normalized_input=False, seed=42, nmf_solver="online", verbose=False)
    domains = manta.DomainModel(seed=42).fit(slices, embeddings)
    posteriors = [domains.posteriors(k) for k in range(len(slices))]
    features = [np.concatenate(e, 1) for e in embeddings]
    middle, start, angles = len(slices) // 2, [c.copy() for c in centred], np.zeros(len(slices))
    for order in (range(middle + 1, len(slices)), range(middle - 1, -1, -1)):
        for k in order:
            anchor = k - 1 if k > middle else k + 1
            r = manta.align_rigid(centred[k], start[anchor], features[k], features[anchor], cfg, verbose=False)
            start[k], angles[k] = r.source_transformed, np.degrees(np.arctan2(r.R[1, 0], r.R[0, 0]))
    out["angles"] = angles
    lattice, extent = _common_frame(start, cfg)
    spacing = float(np.median([median_spacing(c) for c in start]))
    memberships = [domains.membership(level) for level in domains.levels]
    jobs = _pair_list(len(slices), 1, "forward") + _pair_list(len(slices), 1, "backward")

    def register(pair):
        a, b = pair
        return manta.align_non_rigid(start[a], start[b], posteriors[a], posteriors[b], domains.prior(), memberships, cfg,
                                     lattice=lattice, extent=extent, spacing=spacing, verbose=False)
    results = dict(zip(jobs, Parallel(n_jobs=JOBS)(delayed(register)(p) for p in jobs)))
    forward = {p: r for p, r in results.items() if p[0] < p[1]}
    constraints = reconcile_pairs(forward, {p: r for p, r in results.items() if p[0] > p[1]}, "consensus")
    stack = assemble(start, z, constraints, stack_cfg, extent=extent)
    aligned = [stack.aligned(k, start[k]) for k in range(len(slices))]
    refined = [p.argmax(1) for p in domains.refine_3d([np.c_[a, np.full(len(a), h)] for a, h in zip(aligned, z)])]
    table = [dict(source=a, target=b, tau=stack.tau[(a, b)], score=r.score, w=r.w, point_accepted=r.point_accepted,
                  inverse_consistency_um=constraints[(a, b)].inverse_consistency_um) for (a, b), r in sorted(forward.items())]
out["seconds"] = time.perf_counter() - t0

for name, xy in (("centred", centred), ("start", start), ("aligned", aligned)):
    s = loso_divergence(centred, xy, posteriors, z)
    out[f"loso_{name}"] = dict(jsd=s["jsd"], excess=s["excess"], floor=s["floor"])
    print(name, "LOSO excess", np.round(s["excess"], 4), "mean", round(s["mean_excess"], 4), "jsd", round(s["mean_jsd"], 4))
out["smoothness"] = correction_smoothness(start, aligned, z)
out.update(sections=SECTIONS, z=z, centred=centred, start=start, aligned=aligned, labels=[p.argmax(1) for p in posteriors], refined=refined,
           sd=[stack.aligned_sd(k, start[k]) for k in range(len(slices))], u=stack.u, M=stack.M, lattice=stack.lattice,
           tau=stack.tau, history=stack.history, table=table, beta=stack.beta, eta=stack.eta)
pickle.dump(out, open(RAW / f"stack_{mode}.pkl", "wb"))
print("seconds", out["seconds"], "smooth", {k: round(v, 3) for k, v in out["smoothness"].items()}, "angles", out.get("angles"))
for row in table:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k in ("source", "target", "tau", "score", "w", "point_accepted", "inverse_consistency_um")})
print(stack.history[-1])
