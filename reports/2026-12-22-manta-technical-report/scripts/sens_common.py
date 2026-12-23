"""Shared parts of the parameter-sensitivity sweeps: settings, inputs and scores."""
import json
import pickle

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import manta
from common import BASE, DATA, RAW, load_slice, pair_config

CACHE = BASE / "scratch/manta-doc-85a6/sens"
CACHE.mkdir(parents=True, exist_ok=True)
(RAW / "sensitivity").mkdir(exist_ok=True)
WARP_AMPLITUDE, WARP_SEEDS = 100.0, (0, 1, 2)


def make_config(**changes):
    """pair_config with changes; attributes that are not constructor arguments are set afterwards."""
    fields = manta.PairwiseConfig.__dataclass_fields__
    cfg = pair_config(**{k: v for k, v in changes.items() if k in fields})
    for k, v in changes.items():
        if k not in fields:
            setattr(cfg, k, v)
    return cfg


def smooth_field(points, extent, amplitude, rng, n_waves=4):
    """Same random field as known_warp.py."""
    field = np.zeros_like(points)
    for component in (0, 1):
        for _ in range(n_waves):
            direction, phase = rng.uniform(0, 2 * np.pi, 2)
            k = 2 * np.pi / (rng.uniform(0.6, 1.2) * extent)
            field[:, component] += np.sin(k * (points @ [np.cos(direction), np.sin(direction)]) + phase)
    field -= field.mean(0)
    return field * amplitude / max(np.sqrt((field ** 2).sum(1).mean()), 1e-12)


def halves(seed):
    """Two disjoint random halves of section 75 and the displaced copy of the first."""
    full = load_slice(75)
    full.coords -= full.coords.mean(0)
    order = np.random.default_rng(seed).permutation(full.n_cells)
    parts = [np.sort(order[::2]), np.sort(order[1::2])]
    slices = [manta.Slice(coords=full.coords[h], X=full.X[h], z=100.0 * i) for i, h in enumerate(parts)]
    extent = float(np.ptp(full.coords, axis=0).max())
    displaced = slices[0].coords + smooth_field(slices[0].coords, extent, WARP_AMPLITUDE, np.random.default_rng(1000 + seed))
    return slices, displaced


def domain_inputs(domains):
    return domains.posteriors(0), domains.posteriors(1), domains.prior(), [domains.membership(level) for level in domains.levels]


class Atlas:
    """Agreement of mapped cells of section 75 with their nearest cells of section 76 (as in eval_pair.py)."""

    def __init__(self, target):
        self.tree, self.obs = cKDTree(target), []
        for k in (75, 76):
            a = ad.read_h5ad(DATA / f"slice_{k}.h5ad", backed="r")
            self.obs.append((a.obs["ccf_region_name"].astype(object).to_numpy(), np.asarray(a.obsm["X_CCF"], float)))

    def __call__(self, xy):
        distance, i = self.tree.query(xy)
        (region_a, ccf_a), (region_b, ccf_b) = self.obs
        delta = np.linalg.norm((ccf_a - ccf_b[i])[:, 1:], axis=1)
        inside = distance < 100
        known = inside & ~pd.isna(region_a) & ~pd.isna(region_b[i])                  # both cells annotated
        return dict(region=float((region_a == region_b[i])[known].mean()), ccf=float(np.median(delta[inside & np.isfinite(delta)])))


def describe(r):
    """Scalars of a pairwise result."""
    points = [h for h in r.history_point if "iter" in h]
    return dict(sd=float(np.median(r.disp_sd)), sigma=float(np.sqrt(r.sigma2)), w=float(r.w), nu=float(r.nu), alpha=float(r.alpha), dof=float(r.dof),
                deff=float(r.deff), accepted=bool(r.point_accepted), iterations=len(points), evaluations=int(sum(h.get("nfev", 0) for h in r.history_image)),
                levels=len(r.history_image), P=int(r.lattice.P), P_post=int(r.post_lattice.P), k=points[-1]["k"] if points else None,
                min_det=float(r.lattice.jacobian_det(r.source_coords, r.theta).min()))


def warp_scores(r, truth):
    xy = r.transform()
    error, z = np.linalg.norm(xy - truth, axis=1), (xy - truth) / r.disp_sd[:, None]
    return dict(error=float(np.median(error)), error95=float(np.percentile(error, 95)), cover=float((np.abs(z) < 2).mean()))


def worked_example():
    return pickle.load(open(RAW / "pair_75_76.pkl", "rb"))


def save(name, rows):
    json.dump(rows, open(RAW / "sensitivity" / f"{name}.json", "w"), indent=1)
