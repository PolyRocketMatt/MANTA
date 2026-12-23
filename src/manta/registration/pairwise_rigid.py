"""
Rigid alignment of a source section onto a target section from matched tissue bins.

Both sections are divided into square bins. Bins with similar mean embeddings are matched and a rigid transform is
fitted to the matched bin centroids with RANSAC. This is repeated with smaller bins, each pass starting from the
transform found so far.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tqdm import tqdm

from .result import RigidAlignment
from ..config import PairwiseConfig
from ..utils import check_random_state


def _apply_transform(
    coords: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    scale: float
) -> np.ndarray:
    """Positions scale * rotation @ x + translation of all rows x of ``coords``."""
    points = np.asarray(coords, dtype=float)
    return (scale * (rotation @ points.T)).T + translation


def _bin_sizes(source_coords: np.ndarray, target_coords: np.ndarray, config: PairwiseConfig) -> list[float]:
    """
    Bin sizes of the rigid passes, coarse to fine: ``config.scales``, or 1/4, 1/8 and 1/16 of the tissue extent.

    The extent is the larger bounding-box side of the two sections, each measured on its own because the sections
    can be far apart before the alignment.
    """
    if config.scales is not None:
        return sorted(config.scales, reverse=True)
    extent = max(float(np.ptp(points, axis=0).max()) for points in (source_coords, target_coords))
    return [extent / 4, extent / 8, extent / 16]


def _bin_indices(
    coords: np.ndarray,
    bin_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """Integer bin index of every cell and the lower corner of the bins."""
    origin = coords.min(axis=0)
    bin_index = np.floor((coords - origin) / bin_size).astype(np.int64)
    return bin_index, origin


def _aggregate(
    coords: np.ndarray,
    embedding: np.ndarray,
    bin_size: float,
    config: PairwiseConfig
) -> dict[str, Any]:
    """Mean embedding, centroid and cell count of every bin with at least ``config.min_bin_points`` cells."""
    bin_index, origin = _bin_indices(coords, bin_size)
    keys, inverse, counts = np.unique(bin_index, axis=0, return_inverse=True, return_counts=True)
    n_bins = keys.shape[0]

    embedding_sum = np.zeros((n_bins, embedding.shape[1]))
    coords_sum = np.zeros((n_bins, coords.shape[1]))

    np.add.at(embedding_sum, inverse, embedding)
    np.add.at(coords_sum, inverse, coords)

    embedding_mean = embedding_sum / counts[:, None]
    coords_mean = coords_sum / counts[:, None]

    filled = counts >= config.min_bin_points

    return {
        "keys": keys[filled],
        "embedding": embedding_mean[filled],
        "centroid": coords_mean[filled],
        "counts": counts[filled].astype(float),
        "origin": origin
    }


def _match_bins(
    source_embedding: np.ndarray,
    target_embedding: np.ndarray,
    config: PairwiseConfig
) -> tuple[np.ndarray, ...]:
    """Match every source bin to the most similar target bin: (source index, target index, cosine similarity)."""
    # No bin with enough cells in one of the sections
    if len(source_embedding) == 0 or len(target_embedding) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0)

    # Unit length, so that the product below is the cosine similarity
    source_unit = source_embedding / (np.linalg.norm(source_embedding, axis=1, keepdims=True) + 1e-12)
    target_unit = target_embedding / (np.linalg.norm(target_embedding, axis=1, keepdims=True) + 1e-12)

    similarity = source_unit @ target_unit.T
    best_target = np.argmax(similarity, axis=1)

    if config.mutual_match:
        best_source = np.argmax(similarity, axis=0)
        is_mutual = best_source[best_target] == np.arange(source_unit.shape[0])
        source_index = np.where(is_mutual)[0]
    else:
        source_index = np.arange(source_unit.shape[0])

    target_index = best_target[source_index]
    match_similarity = similarity[source_index, target_index]
    keep = match_similarity >= config.min_similarity

    return source_index[keep], target_index[keep], match_similarity[keep]


def _kabsch_umeyama(
    source: np.ndarray,
    target: np.ndarray,
    config: PairwiseConfig,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted least-squares rotation, translation and scale (1 unless ``config.allow_scaling``) of point pairs."""
    assert source.shape == target.shape

    n_points, n_dims = source.shape

    if weights is None:
        weights = np.ones(n_points)
    else:
        weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()

    source_mean = (weights[:, None] * source).sum(axis=0)
    target_mean = (weights[:, None] * target).sum(axis=0)

    source_centred = source - source_mean
    target_centred = target - target_mean

    cross_covariance = (target_centred * weights[:, None]).T @ source_centred
    left_vectors, singular_values, right_vectors = np.linalg.svd(cross_covariance)

    # Flip the last axis if the best orthogonal matrix would be a reflection
    axis_signs = np.eye(n_dims)
    if np.linalg.det(left_vectors) * np.linalg.det(right_vectors) < 0:
        axis_signs[-1, -1] = -1

    rotation = left_vectors @ axis_signs @ right_vectors

    if config.allow_scaling:
        source_variance = (weights[:, None] * source_centred ** 2).sum()
        scale = (float(np.trace(np.diag(singular_values) @ axis_signs) / source_variance)
                 if source_variance > 0 else 1.0)
    else:
        scale = 1.0

    translation = target_mean - scale * (rotation @ source_mean)
    return rotation, translation, scale


def _min_matches(n_dims: int, config: PairwiseConfig) -> int:
    """Smallest number of matches of a pass that can be fitted: ``n_dims`` + 1, or one RANSAC sample if that is larger."""
    return max(n_dims + 1, config.ransac_min_samples or 0)


@dataclass
class RansacResult:
    """Transform fitted to the inliers of one pass, the inlier mask and the settings of the search."""

    rotation: np.ndarray
    translation: np.ndarray
    scale: float
    inliers: np.ndarray
    n_iters: int
    threshold: float


def _ransac(
    source: np.ndarray,
    target: np.ndarray,
    bin_size: float,
    config: PairwiseConfig,
    weights: np.ndarray | None = None,
) -> RansacResult:
    """
    Rigid transform of matched points that ignores wrong matches.

    The transform is fitted to random minimal samples. The largest set of matches with a residual below
    ``config.ransac_threshold`` bin sizes gives the final, weighted fit.
    """
    assert source.shape == target.shape

    n_matches, n_dims = source.shape
    rng = check_random_state(config.seed)

    min_samples = config.ransac_min_samples
    if config.ransac_min_samples is None:
        min_samples = n_dims + 1
    if n_matches < min_samples:
        raise ValueError(
            f"need >= {min_samples} correspondences, got {n_matches}"
        )

    # Without a configured threshold: a tenth of the median distance of the target points to their mean
    if config.ransac_threshold is None:
        spread = np.linalg.norm(target - target.mean(axis=0), axis=1)
        threshold = 0.1 * float(np.median(spread)) if np.median(spread) > 0 else 1.0
    else:
        threshold = config.ransac_threshold * bin_size

    weights = np.ones(n_matches) if weights is None else np.asarray(weights, dtype=float)
    best_inliers = None
    best_count = -1

    for _ in range(config.ransac_iter):
        sample = rng.choice(n_matches, size=min_samples, replace=False)

        try:
            rotation, translation, scale = _kabsch_umeyama(
                source=source[sample],
                target=target[sample],
                config=config,
                weights=None
            )
        except np.linalg.LinAlgError:
            continue

        predicted = _apply_transform(source, rotation, translation, scale)
        residuals = np.linalg.norm(predicted - target, axis=1)
        inliers = residuals < threshold
        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < min_samples:
        raise RuntimeError(
            f"RANSAC failed to find a consistent inlier set "
            f"(best consensus = {best_count}/{n_matches}, need >= {min_samples})"
        )

    rotation, translation, scale = _kabsch_umeyama(
        source=source[best_inliers],
        target=target[best_inliers],
        config=config,
        weights=weights[best_inliers]
    )

    return RansacResult(
        rotation=rotation,
        translation=translation,
        scale=scale,
        inliers=best_inliers,
        n_iters=config.ransac_iter,
        threshold=threshold
    )


def align_rigid(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_embedding: np.ndarray,
    target_embedding: np.ndarray,
    config: PairwiseConfig | None = None,
    verbose: bool = True
) -> RigidAlignment:
    """
    Align a source section rigidly onto a target section.

    Parameters
    ----------
    source_coords, target_coords : (n_source, 2), (n_target, 2) arrays
        Cell positions in the same units. The sections may be far apart and rotated.
    source_embedding, target_embedding : (n_source, n_features), (n_target, n_features) arrays
        Features of the cells in a space shared by both sections, for example the concatenated components returned
        by :func:`manta.fit_joint_representation`.
    config : PairwiseConfig, optional
        Settings; the rigid alignment uses the fields from ``scales`` to ``weigh_bin_count``, and ``seed``.
    verbose : bool
        Show a progress bar.

    Returns
    -------
    RigidAlignment
        ``source_transformed`` are the aligned source positions. Passes with fewer than three matches, with fewer matches
        than ``config.ransac_min_samples`` or without a consistent set of matches are skipped and reported in ``history``;
        if all are skipped, the transform is the identity.

    Notes
    -----
    For every bin size, from coarse to fine, the cells are averaged in square bins, bins are matched by the cosine
    similarity of their mean embeddings, and the transform is fitted to the centroids of the matches with RANSAC. The
    transforms of the passes are composed.

    Examples
    --------
    >>> rigid = manta.align_rigid(source_coords, target_coords, source_embedding, target_embedding)
    >>> aligned = rigid.transform()
    """
    config = config or PairwiseConfig()
    n_dims = source_coords.shape[1]
    rotation = np.eye(n_dims)
    translation = np.zeros(n_dims)
    scale = 1.0

    history: list[dict[str, Any]] = []
    inlier_matches = None

    for bin_size in tqdm(_bin_sizes(source_coords, target_coords, config), desc="Rigid alignment", disable=not verbose):
        # Apply the transform found so far
        moved_source = _apply_transform(source_coords, rotation, translation, scale)

        # Average the cells of each section in bins
        source_bins = _aggregate(moved_source, source_embedding, bin_size, config)
        target_bins = _aggregate(target_coords, target_embedding, bin_size, config)

        # Match bins with similar embeddings
        source_index, target_index, similarity = _match_bins(source_bins["embedding"], target_bins["embedding"], config)
        n_matches = int(len(source_index))

        if n_matches < _min_matches(n_dims, config):
            history.append(
                {
                    "bin_size": bin_size,
                    "status": "skipped; too few matches",
                    "n_matches": n_matches
                }
            )
            continue

        matched_source = source_bins["centroid"][source_index]
        matched_target = target_bins["centroid"][target_index]
        match_weights = None
        if config.weigh_bin_count:
            match_weights = np.minimum(source_bins["counts"][source_index], target_bins["counts"][target_index])

        try:
            fit = _ransac(
                source=matched_source,
                target=matched_target,
                bin_size=bin_size,
                config=config,
                weights=match_weights
            )
        except RuntimeError as error:
            history.append(
                {
                    "bin_size": bin_size,
                    "status": f"failed: {error}",
                    "n_matches": n_matches
                }
            )
            continue

        # The fit applies to the already moved source: compose it with the transform found so far
        rotation, translation, scale = (
            fit.rotation @ rotation,
            fit.scale * (fit.rotation @ translation) + fit.translation,
            fit.scale * scale
        )

        inlier_matches = (matched_source[fit.inliers], matched_target[fit.inliers])
        history.append(
            {
                "bin_size": bin_size,
                "status": "ok",
                "n_matches": n_matches,
                "n_inliers": int(fit.inliers.sum()),
                "inlier_ratio": float(fit.inliers.mean()),
                "mean_cosine_sim_inliers": float(similarity[fit.inliers].mean())
            }
        )

    return RigidAlignment(
        rotation=rotation,
        translation=translation,
        scale=scale,
        source_coords=source_coords.copy(),
        source_transformed=_apply_transform(source_coords, rotation, translation, scale),
        history=history,
        inlier_matches=inlier_matches
    )
