"""Quantities that the registration computes but does not store, recomputed with the package's own functions."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import PairwiseConfig
from ..core.graph import median_spacing
from ..core.mesh import Mesh
from ..registration import pairwise_rigid as _rigid
from ..registration._common import _channels, _occupied_area, _overlap_mixture
from ..registration._estep import _estep_knn
from ..registration.pairwise_non_rigid import _n_neighbours


__all__ = ["rigid_trace", "density_level", "correspondences"]


def rigid_trace(source_coords, target_coords, source_embedding, target_embedding, config: PairwiseConfig | None = None) -> list[dict[str, Any]]:
    """
    Every pass of :func:`manta.align_rigid` with all its matches.

    The random numbers of ``align_rigid`` are seeded, so the passes are the ones it made with the same arguments. Skipped
    or failed passes are left out, and so is the refinement that follows the passes.

    Parameters
    ----------
    source_coords, target_coords : (n_cells, 2) arrays
        Positions of the cells of both sections.
    source_embedding, target_embedding : (n_cells, n_features) arrays
        Joint embedding of the cells of both sections.
    config : PairwiseConfig, optional
        Configuration of the alignment.

    Returns
    -------
    list of dict, one per bin size
        ``bin_size``; ``tolerance``, the largest residual of an accepted match; ``before`` and ``after``, the source
        positions (n_source, 2); ``source`` and ``target``, the matched centroids (n_matches, 2); ``similarity``,
        ``accepted`` (bool) and ``residual`` (distance after the fit of the pass) of every match; and the transform
        found so far as ``rotation``, ``translation`` and ``scale``.
    """
    config = config or PairwiseConfig()
    rotation, translation, scale = np.eye(2), np.zeros(2), 1.0
    passes = []
    for bin_size in _rigid._bin_sizes(source_coords, target_coords, config):
        before = _rigid._apply_transform(source_coords, rotation, translation, scale)
        source_bins = _rigid._aggregate(before, source_embedding, bin_size, config)
        target_bins = _rigid._aggregate(target_coords, target_embedding, bin_size, config)
        source_index, target_index, similarity = _rigid._match_bins(source_bins["embedding"], target_bins["embedding"], config)
        if len(source_index) < _rigid._min_matches(2, config):
            continue
        matched_source, matched_target = source_bins["centroid"][source_index], target_bins["centroid"][target_index]
        weights = np.minimum(source_bins["counts"][source_index], target_bins["counts"][target_index]) if config.weigh_bin_count else None
        try:
            fit = _rigid._ransac(matched_source, matched_target, bin_size, config, weights)
        except RuntimeError:
            continue
        rotation, translation, scale = fit.rotation @ rotation, fit.scale * (fit.rotation @ translation) + fit.translation, fit.scale * scale
        fitted_source = _rigid._apply_transform(matched_source, fit.rotation, fit.translation, fit.scale)
        passes.append(dict(
            bin_size=float(bin_size), tolerance=fit.threshold, before=before, after=_rigid._apply_transform(source_coords, rotation, translation, scale),
            source=matched_source, target=matched_target, similarity=similarity, accepted=fit.inliers,
            residual=np.linalg.norm(fitted_source - matched_target, axis=1), rotation=rotation, translation=translation, scale=scale))
    return passes


def density_level(result, domain_model, sections, level: int, coefficients=None, lattice=None, config: PairwiseConfig | None = None) -> dict[str, Any]:
    """
    Density images compared at one level of the image stage.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to inspect.
    domain_model : DomainModel
        Domains used by the registration.
    sections : (int, int)
        Index of the source and of the target section in ``domain_model``.
    level : int
        Position among the levels in ``result.image_history`` (negative values count from the end).
    coefficients, lattice : optional
        Field at the end of this level, as passed to the ``callback`` of ``align_non_rigid`` (default: final field).
    config : PairwiseConfig, optional
        Configuration of the registration.

    Returns
    -------
    dict
        ``source`` and ``target``, images of shape (nx, ny, n_channels) whose channel 0 is the occupancy and whose other
        channels are the domains; ``weights`` (nx, ny), the robust weight per pixel (NaN outside the tissue); ``extent``
        (x0, x1, y0, y1); ``sigma``, the blur width; and ``n_domains``.
    """
    config = config or PairwiseConfig()
    entry = [entry for entry in result.image_history if "noise_variance" in entry][level]
    lattice, coefficients = lattice or result.lattice, result.coefficients if coefficients is None else coefficients
    source, target, sigma, n_domains = result.source_coords, result.target_coords, entry["sigma"], entry["n_domains"]
    warped = source + lattice.displacement(source, coefficients)
    source_channels, target_channels, channel_weights = _channels(domain_model.posteriors(sections[0], n_domains), domain_model.posteriors(sections[1], n_domains),
                                                                  domain_model.prior(n_domains))
    pixel_size = sigma / config.pixels_per_sigma
    mesh = Mesh.covering([warped, target], pixel_size, 4 * sigma)
    source_image = mesh.blur(mesh.splat(warped, source_channels), sigma) / pixel_size ** 2 * _occupied_area(source) / len(source)
    target_image = mesh.blur(mesh.splat(target, target_channels), sigma) / pixel_size ** 2 * _occupied_area(target) / len(target)
    weights = np.ones(source_image.shape[:2])
    if config.image_dof is not None:
        misfit = (channel_weights * (source_image - target_image) ** 2).sum(2) / entry["noise_variance"]
        weights = (config.image_dof + source_image.shape[2]) / (config.image_dof + misfit)
    weights = np.where(source_image[..., 0] + target_image[..., 0] > 0.05, weights, np.nan)
    x0, y0 = mesh.origin - pixel_size / 2
    return dict(source=source_image, target=target_image, weights=weights, sigma=sigma, n_domains=n_domains,
                extent=(x0, x0 + mesh.shape[0] * pixel_size, y0, y0 + mesh.shape[1] * pixel_size))


def correspondences(result, domain_model, sections, config: PairwiseConfig | None = None) -> dict[str, np.ndarray]:
    """
    Final responsibilities between target cells and their candidate source cells.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to inspect.
    domain_model : DomainModel
        Domains used by the registration.
    sections : (int, int)
        Index of the source and of the target section in ``domain_model``.
    config : PairwiseConfig, optional
        Configuration of the registration.

    Returns
    -------
    dict
        ``index`` (n_target, n_neighbours), the candidate source cells; ``responsibility`` (n_target, n_neighbours), the
        probability of each candidate; ``outlier`` (n_target,), the probability of having no partner; ``entropy``
        (n_target,); and ``mass`` (n_source,), the matched mass of every source cell.
    """
    config = config or PairwiseConfig()
    level = domain_model.levels[min(config.point_domain_level, len(domain_model.levels) - 1)]
    source, target, sigma = result.source_coords, result.target_coords, float(np.sqrt(result.kernel_variance))
    n_neighbours = _n_neighbours(len(source), _occupied_area(source, median_spacing(source)), sigma, config)
    weights, area = _overlap_mixture(result.source_in_overlap, result.target_in_overlap, _occupied_area(target, median_spacing(target)))
    estep = _estep_knn(result.transform(), weights, domain_model.posteriors(sections[0], level),
                       domain_model.posteriors(sections[1], level), domain_model.prior(level), target, sigma, result.outlier_weight, result.label_noise,
                       area, n_neighbours, return_pairs=True)
    return dict(index=estep["neighbours"], responsibility=estep["responsibilities"], outlier=estep["outlier_probability"], entropy=estep["entropy"],
                mass=estep["matched_mass"])
