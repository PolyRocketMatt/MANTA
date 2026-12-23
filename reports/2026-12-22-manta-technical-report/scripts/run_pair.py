"""Worked example of the report: slice 75 (source) registered onto slice 76 (target); all intermediate states saved."""
import pickle
import sys

import numpy as np

import manta
from common import RAW, Sampler, load_slice, pair_config

ANGLE, SHIFT = 25.0, np.array([900.0, -600.0])          # known rigid perturbation applied to the source


def rotate(coords, degrees, shift):
    t = np.deg2rad(degrees)
    return coords @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T + shift


def main():
    out = {"angle": ANGLE, "shift": SHIFT}
    with Sampler() as sampler:
        with sampler.stage("load"):
            slices = [load_slice(75, 0.0), load_slice(76, 100.0)]
        manta.center(slices, verbose=False)
        out["raw_coords"] = [s.coords.copy() for s in slices]
        with sampler.stage("representation"):
            model, embeddings = manta.fit_joint_representation(slices, normalized_input=False, seed=42,
                                                               nmf_solver="online", verbose=True)
        with sampler.stage("domains"):
            domains = manta.DomainModel(n_domains=16, levels=(4, 8), seed=42).fit(slices, embeddings)
        cfg = pair_config()
        features = [np.concatenate(e, 1) for e in embeddings]
        reference = manta.align_rigid(slices[0].coords, slices[1].coords, *features, cfg)      # unperturbed input
        perturbed = rotate(slices[0].coords, ANGLE, SHIFT)
        with sampler.stage("rigid"):
            rigid = manta.align_rigid(perturbed, slices[1].coords, *features, cfg)
        snapshots = []
        memberships = [domains.membership(level) for level in domains.levels]
        with sampler.stage("nonrigid"):
            result = manta.align_non_rigid(
                rigid.source_transformed, slices[1].coords, domains.posteriors(0), domains.posteriors(1),
                domains.prior(), memberships, config=cfg, backend="numpy",
                callback=lambda stage, step, lattice, theta: snapshots.append((stage, step, lattice, theta.copy())))
    out.update(perturbed=perturbed, embeddings=embeddings, domains=domains, rigid=rigid, reference=reference,
               result=result, snapshots=snapshots, model=model, config=cfg, timings=sampler.summary(),
               names=[s.name for s in slices], n_genes=slices[0].X.shape[1])
    pickle.dump(out, open(RAW / "pair_75_76.pkl", "wb"))
    for name, row in sampler.summary().items():
        print(name, {k: round(v, 2) for k, v in row.items()})
    print("perturbed", rigid.history, "\nreference", reference.history)
    for r in (rigid, reference):
        print("angle", np.degrees(np.arctan2(r.R[1, 0], r.R[0, 0])), "t", r.t)
    for h in result.history_image + result.history_point:
        print(h)
    print("dof", result.dof, "deff", result.deff, "clipped", result.clipped_information, "accepted", result.point_accepted)


if __name__ == "__main__":
    sys.exit(main())
