"""Quantities that the registration computes but does not store, recomputed with the package's own functions."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import PairwiseConfig
from ..core.graph import median_spacing
from ..core.mesh import Mesh
from ..registration import pairwise_rigid as _rigid
from ..registration._common import _channels, _occupied_area
from ..registration._estep import _estep_knn
from ..registration.pairwise_non_rigid import _n_neighbours


__all__ = ["rigid_trace", "density_level", "correspondences"]


def rigid_trace(source, target, source_embedding, target_embedding, config: PairwiseConfig | None = None) -> list[dict[str, Any]]:
    """
    Every pass of :func:`manta.align_rigid` with all its matches.

    The arguments are those of ``align_rigid``; its random numbers are seeded, so the passes are the ones it made.
    Skipped or failed passes are left out.

    Returns
    -------
    list of dict, one per bin size
        ``bin_size``, ``tolerance``, ``before`` / ``after`` (source positions), ``source`` / ``target`` (matched
        centroids), ``similarity``, ``accepted`` (bool per match), ``residual`` (distance after the fit of the pass)
        and the cumulative transform ``R``, ``t``, ``s``.
    """
    config = config or PairwiseConfig()
    R, t, s = np.eye(2), np.zeros(2), 1.0
    passes = []
    for bin_size in _rigid._bin_sizes(source, target, config):
        before = _rigid._apply_transform(source, R, t, s)
        a = _rigid._aggregate(before, source_embedding, bin_size, config)
        b = _rigid._aggregate(target, target_embedding, bin_size, config)
        i, j, similarity = _rigid._match_voxels(a["X"], b["X"], config)
        if len(i) < 3:
            continue
        p, q = a["centroid"][i], b["centroid"][j]
        weights = np.minimum(a["counts"][i], b["counts"][j]) if config.weigh_voxel_count else None
        try:
            fit = _rigid._ransac(p, q, bin_size, config, weights)
        except RuntimeError:
            continue
        R, t, s = fit.R @ R, fit.s * (fit.R @ t) + fit.t, fit.s * s
        passes.append(dict(
            bin_size=float(bin_size), tolerance=fit.threshold, before=before, after=_rigid._apply_transform(source, R, t, s),
            source=p, target=q, similarity=similarity, accepted=fit.inliers,
            residual=np.linalg.norm(_rigid._apply_transform(p, fit.R, fit.t, fit.s) - q, axis=1), R=R, t=t, s=s))
    return passes


def density_level(result, model, sections, level: int, theta=None, lattice=None, config: PairwiseConfig | None = None) -> dict[str, Any]:
    """
    Density images compared at one level of the image stage.

    Parameters
    ----------
    result : NonRigidAlignment
    model : DomainModel
    sections : (int, int)
        Index of the source and of the target in ``model``.
    level : int
        Position in ``result.history_image`` (negative values count from the end).
    theta, lattice : optional
        Field at the end of this level, as passed to the ``callback`` of ``align_non_rigid`` (default: final field).

    Returns
    -------
    dict with ``source``, ``target`` (nx, ny, channel), ``weights`` (robust weight per pixel; NaN outside the tissue),
    ``extent``, ``sigma`` and ``n_domains``. Channel 0 is the occupancy.
    """
    config = config or PairwiseConfig()
    entry = [h for h in result.history_image if "tau2" in h][level]
    lattice, theta = lattice or result.lattice, result.theta if theta is None else theta
    source, target, sigma = result.source_coords, result.target_coords, entry["sigma"]
    warped = source + lattice.displacement(source, theta)
    n_domains = entry["K"]
    a, b, channel_weights = _channels(model.posteriors(sections[0], n_domains), model.posteriors(sections[1], n_domains), model.prior(n_domains))
    h = sigma / config.pixels_per_sigma
    mesh = Mesh.covering([warped, target], h, 4 * sigma)
    A = mesh.blur(mesh.splat(warped, a), sigma) / h ** 2 * _occupied_area(source) / len(source)
    B = mesh.blur(mesh.splat(target, b), sigma) / h ** 2 * _occupied_area(target) / len(target)
    weights = np.ones(A.shape[:2])
    if config.image_dof is not None:
        misfit = (channel_weights * (A - B) ** 2).sum(2) / entry["tau2"]
        weights = (config.image_dof + A.shape[2]) / (config.image_dof + misfit)
    weights = np.where(A[..., 0] + B[..., 0] > 0.05, weights, np.nan)
    x0, y0 = mesh.origin - h / 2
    return dict(source=A, target=B, weights=weights, sigma=sigma, n_domains=n_domains,
                extent=(x0, x0 + mesh.shape[0] * h, y0, y0 + mesh.shape[1] * h))


def correspondences(result, model, sections, config: PairwiseConfig | None = None) -> dict[str, np.ndarray]:
    """
    Final responsibilities between target cells and their candidate source cells.

    Returns
    -------
    dict with ``index`` (N_B, k) candidate source cells, ``responsibility`` (N_B, k), ``outlier`` (N_B,), ``entropy``
    (N_B,) and ``mass`` (N_A,), the matched mass of every source cell.
    """
    config = config or PairwiseConfig()
    level = model.levels[min(config.point_domain_level, len(model.levels) - 1)]
    source, target, sigma = result.source_coords, result.target_coords, float(np.sqrt(result.sigma2))
    k = _n_neighbours(len(source), _occupied_area(source, median_spacing(source)), sigma, config)
    stats = _estep_knn(result.transform(), np.ones(len(source)), model.posteriors(sections[0], level),
                       model.posteriors(sections[1], level), model.prior(level), target, sigma, result.w, result.nu,
                       _occupied_area(target, median_spacing(target)), k, return_pairs=True)
    return dict(index=stats["idx"], responsibility=stats["P"], outlier=stats["P0"], entropy=stats["entropy"], mass=stats["n"])
