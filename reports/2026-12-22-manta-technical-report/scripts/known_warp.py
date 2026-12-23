"""Recovery of a known deformation. Section 75 is split into two disjoint random halves; one half is displaced by a known
smooth field and registered onto the other. Representation and domains are fitted on the two halves as separate sections.

usage: known_warp.py <seed>"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

import manta
from common import RAW, load_slice, pair_config

seed = int(sys.argv[1])
AMPLITUDES = (0.0, 25.0, 50.0, 100.0, 200.0)                       # rms displacement (um)


def smooth_field(points, extent, amplitude, rng, n_waves=4):
    """Random sum of plane waves with wavelengths of 0.6 to 1.2 extents, scaled to the requested rms displacement."""
    field = np.zeros_like(points)
    for component in (0, 1):
        for _ in range(n_waves):
            direction, phase = rng.uniform(0, 2 * np.pi, 2)
            k = 2 * np.pi / (rng.uniform(0.6, 1.2) * extent)
            field[:, component] += np.sin(k * (points @ [np.cos(direction), np.sin(direction)]) + phase)
    field -= field.mean(0)
    return field * amplitude / max(np.sqrt((field ** 2).sum(1).mean()), 1e-12)


def main():
    rng = np.random.default_rng(seed)
    full = load_slice(75)
    full.coords -= full.coords.mean(0)
    order = rng.permutation(full.n_cells)
    halves = [np.sort(order[::2]), np.sort(order[1::2])]
    slices = [manta.Slice(coords=full.coords[h], X=full.X[h], z=100.0 * i) for i, h in enumerate(halves)]
    _, embeddings = manta.fit_joint_representation(slices, normalized_input=False, seed=42, nmf_solver="online", verbose=False)
    domains = manta.DomainModel(n_domains=16, levels=(4, 8), seed=42).fit(slices, embeddings)
    truth, target = slices[0].coords, slices[1].coords
    extent = float(np.ptp(full.coords, axis=0).max())

    def run(amplitude):
        displaced = truth + smooth_field(truth, extent, amplitude, np.random.default_rng(1000 + seed))
        r = manta.align_non_rigid(displaced, target, domains.posteriors(0), domains.posteriors(1), domains.prior(),
                                  [domains.membership(level) for level in domains.levels], config=pair_config(),
                                  backend="numpy", verbose=False)
        a, b = displaced - displaced.mean(0), truth - truth.mean(0)                       # best rigid map, known pairs
        U, _, Vt = np.linalg.svd(b.T @ a)
        rigid = a @ (U @ Vt).T + truth.mean(0)
        error = {name: manta.metrics.registration_error(xy, truth) for name, xy in
                 (("before", displaced), ("rigid", rigid), ("manta", r.transform()))}
        z = (r.transform() - truth) / r.disp_sd[:, None]
        return dict(seed=seed, amplitude=amplitude, accepted=bool(r.point_accepted), deff=float(r.deff),
                    sd_median=float(np.median(r.disp_sd)), within_2sd=float((np.abs(z) < 2).mean()),
                    z_std=float(z.std()), spacing=float(np.median(r.disp_sd)),
                    **{f"{n}_{q}": float(np.percentile(e, q)) for n, e in error.items() for q in (25, 50, 75, 95)}), \
            (displaced, r.transform(), r.disp_sd)

    results = Parallel(n_jobs=len(AMPLITUDES))(delayed(run)(a) for a in AMPLITUDES)
    json.dump([r for r, _ in results], open(RAW / f"known_warp_{seed}.json", "w"), indent=1)
    if seed == 0:
        displaced, mapped, sd = results[3][1]
        np.savez_compressed(RAW / "known_warp_example.npz", truth=truth, target=target, displaced=displaced, mapped=mapped, sd=sd)
    for r, _ in results:
        print({k: round(v, 2) for k, v in r.items() if k in ("amplitude", "before_50", "rigid_50", "manta_50", "manta_95", "sd_median", "within_2sd", "z_std")}, r["accepted"])


main()
