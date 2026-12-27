"""
Rigid alignment of a source section onto a target section from matched tissue bins.

Both sections are divided into square bins. Bins with similar mean embeddings are matched and a rigid transform is
fitted to the matched bin centroids with RANSAC. This is repeated with smaller bins, each pass starting from the
transform found so far.

The passes can end at a wrong pose. A search over all rotations and shifts (:mod:`._search`) therefore proposes other
poses, and the pose at which the sections agree best is used (:func:`_best_pose`).

The bins also limit the accuracy of the passes. The refinement (:func:`_refine`) therefore compares the local mean
embeddings of both sections directly, only where both have tissue, and adjusts the rotation and the translation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from tqdm import tqdm

from ._checks import _check_pose, _warn
from ._common import _overlap, _thin
from ._search import _PIXELS, _find_poses, _pose_score, _reduce, _same_pose
from .result import RigidAlignment
from ..config import PairwiseConfig
from ..core.graph import median_spacing
from ..core.mesh import Mesh
from ..utils import check_random_state


_SEARCH_CELLS = 20_000  # cells of each section that are used to compare poses
_PASSES_BONUS = 1.2     # another pose replaces that of the passes if its score is higher by more than this factor
_FEWEST_CELLS = 50      # cells of each section in the overlap that the refinement needs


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


def _median_move(points: np.ndarray, first, second) -> float:
    """Median distance between the positions of the points under two (rotation, translation) transforms."""
    return float(np.median(np.linalg.norm(points @ (first[0] - second[0]).T + first[1] - second[1], axis=1)))


def _local_means(coords: np.ndarray, features: np.ndarray, sigma: float) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """
    Gaussian-weighted mean of the features around every pixel, and the pixels that lie in the tissue.

    The mean does not depend on the density of the cells. A pixel lies in the tissue if the blurred density is at
    least half of its median over the cells, which is about the value at a straight border.
    """
    mesh = Mesh.covering([coords], sigma / 2.0, 3.0 * sigma)
    corners = mesh.corners(coords)
    mass = mesh.blur(mesh.splat(coords, np.ones(len(coords)), corners), sigma)
    means = mesh.blur(mesh.splat(coords, features, corners), sigma) / np.maximum(mass, 1e-9 * mass.max())
    in_tissue = mass[..., 0] >= 0.5 * np.median(mesh.sample(mass, coords, corners))
    return mesh, means, in_tissue


def _refine(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_embedding: np.ndarray,
    target_embedding: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    scale: float,
    bin_size: float,
    config: PairwiseConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Refine a rigid transform on the overlap of both sections: (rotation, translation, summary).

    Minimises the squared difference between the local mean embeddings of the source and of the target below it, with
    Gauss-Newton steps in the angle and the translation. Pixels that differ much are downweighted. The blur width
    decreases from ``bin_size`` to four cell spacings. The scale is not changed.

    The means are taken over the cells in the overlap only. Both sections then end at the same borders, and the means
    next to a border average over the same tissue. The overlap follows the transform: it is determined again until the
    transform settles. A blur width that loses half of the overlap is skipped, because a wide blur can push apart
    sections that share only a narrow strip.

    The refined transform is only used if it makes the sections more similar in the overlap, keeps at least half of
    the overlap and moves the overlap by at most ``config.refinement_max_shift`` bins; ``summary`` tells.
    """
    pooled = np.concatenate([source_embedding, target_embedding])
    mean, sd = pooled.mean(0), pooled.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    source_features, target_features = (source_embedding - mean) / sd, (target_embedding - mean) / sd
    scaled_source, target_coords = scale * np.asarray(source_coords, float), np.asarray(target_coords, float)
    spacings = median_spacing(scaled_source), median_spacing(target_coords)
    smallest = 4.0 * max(spacings)
    sigmas = [max(bin_size, smallest)]
    while sigmas[-1] / 2.0 >= smallest:
        sigmas.append(sigmas[-1] / 2.0)
    quarter_turn = np.array([[0.0, -1.0], [1.0, 0.0]])

    def overlap_means(transform, sigma):
        """Pixels and local means of the source, and the local means of the target, over the cells in the overlap."""
        in_source, in_target = _overlap(scaled_source @ transform[0].T + transform[1], target_coords, *spacings)
        if min(in_source.sum(), in_target.sum()) < _FEWEST_CELLS:
            return None
        mesh, means, in_tissue = _local_means(scaled_source[in_source], source_features[in_source], sigma)
        pixels = mesh.origin + mesh.pixel_size * np.argwhere(in_tissue)
        return pixels, means[in_tissue], _local_means(target_coords[in_target], target_features[in_target], sigma), in_source

    def compare(transform, pixels, features, target):
        """Positions of the overlapping pixels on the target and the differences of the means there."""
        mesh, means, in_tissue = target
        moved = pixels @ transform[0].T + transform[1]
        overlap = mesh.sample(in_tissue[..., None].astype(float), moved)[:, 0] > 0.5
        return moved[overlap], mesh.sample(means, moved[overlap]) - features[overlap]

    def settle(transform, sigma):
        """Gauss-Newton steps at one blur width, or None if the overlap is lost. Also returns the number of steps."""
        n_steps, smallest_overlap = 0, None
        for _ in range(5):
            images, overlap_transform = overlap_means(transform, sigma), transform
            if images is None:
                return None, n_steps
            pixels, features, target, in_source = images
            smallest_overlap = smallest_overlap or 0.5 * in_source.sum()
            if in_source.sum() < smallest_overlap:
                return None, n_steps
            gradients = [np.gradient(target[1], target[0].pixel_size, axis=axis) for axis in (0, 1)]
            for _ in range(10):
                moved, difference = compare(transform, pixels, features, target)
                if len(moved) < 0.5 * len(pixels) or len(moved) < 10:
                    return None, n_steps
                squared = (difference ** 2).sum(1)
                weights = 1.0 / (1.0 + squared / max(np.median(squared), 1e-300))
                centre = moved.mean(0)
                radius = np.linalg.norm(moved - centre, axis=1).max()

                # Derivatives of the difference with respect to the translation and the rotation about the centre. The
                # rotation is measured by the arc at ``radius``, so that all three parameters are lengths
                slope = np.stack([target[0].sample(gradient, moved) for gradient in gradients], axis=2)
                turn = (slope * ((moved - centre) @ quarter_turn.T / radius)[:, None, :]).sum(2)
                derivatives = np.concatenate([slope, turn[..., None]], axis=2)
                normal = np.einsum("p,pfa,pfb->ab", weights, derivatives, derivatives)
                step = -np.linalg.lstsq(normal, np.einsum("p,pfa,pf->a", weights, derivatives, difference), rcond=1e-10)[0]

                # No pixel moves by more than one blur width
                length = np.linalg.norm(step[:2]) + abs(step[2])
                step *= min(1.0, sigma / max(length, 1e-300))
                cosine, sine = np.cos(step[2] / radius), np.sin(step[2] / radius)
                turned = np.array([[cosine, -sine], [sine, cosine]])
                transform = turned @ transform[0], turned @ (transform[1] - centre) + centre + step[:2]
                n_steps += 1
                if length < 0.01 * sigma:
                    break
            if _median_move(scaled_source[in_source], overlap_transform, transform) < 0.02 * sigma:
                break
        return transform, n_steps

    start = refined = (rotation, translation)
    summary: dict[str, Any] = dict(status="ok", sigmas=sigmas, n_steps=0)
    for sigma in sigmas:
        settled, n_steps = settle(refined, sigma)
        refined = settled or refined
        summary["n_steps"] += n_steps

    # Compare the start and the refined transform at the smallest blur width
    for name, transform in (("before", start), ("after", refined)):
        images = overlap_means(transform, sigmas[-1])
        summary[f"overlap_{name}"], summary[f"mismatch_{name}"] = 0.0, float("inf")
        if images is not None:
            _, difference = compare(transform, *images[:3])
            summary[f"overlap_{name}"] = float(images[3].mean())
            summary[f"mismatch_{name}"] = float(np.median((difference ** 2).sum(1))) if len(difference) else float("inf")
            summary["shift"] = _median_move(scaled_source[images[3]], start, refined)
    summary.setdefault("shift", 0.0)
    if not summary["mismatch_after"] < summary["mismatch_before"]:
        summary["status"] = "rejected; not more similar"
    elif summary["overlap_after"] < 0.5 * summary["overlap_before"]:
        summary["status"] = "rejected; overlap lost"
    elif summary["shift"] > config.refinement_max_shift * bin_size:
        summary["status"] = "rejected; moved too far"
    return *(refined if summary["status"] == "ok" else start), summary


def _best_pose(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_embedding: np.ndarray,
    target_embedding: np.ndarray,
    start: tuple[np.ndarray, np.ndarray] | None,
    bin_size: float,
    config: PairwiseConfig,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """
    The pose (rotation, translation) at which the sections agree best, and a summary of all poses compared.

    The candidates are ``start``, the pose of the passes, and the best poses of a search over all rotations and shifts.
    Every candidate is refined before the comparison, because the score of an inaccurate pose says little about the
    pose nearby. Candidates that end at the same pose count once. The passes match bins and not images, so their pose is
    independent evidence: it is kept unless the score of another one is higher by ``_PASSES_BONUS``. At most ``_SEARCH_CELLS`` cells per section are used.
    """
    rows = _thin(source_coords, _SEARCH_CELLS, config.seed), _thin(target_coords, _SEARCH_CELLS, config.seed)
    source_coords, source_embedding = source_coords[rows[0]], source_embedding[rows[0]]
    target_coords, target_embedding = target_coords[rows[1]], target_embedding[rows[1]]
    extent = max(float(np.ptp(points, axis=0).max()) for points in (source_coords, target_coords))
    source_features, target_features = _reduce(source_embedding, target_embedding)
    candidates = [] if start is None else [("passes", start)]
    candidates += [("search", pose) for pose in _find_poses(source_coords, target_coords, source_features, target_features,
                                                            extent, config.pose_search_step, config.pose_candidates)]
    unlimited = replace(config, refinement_max_shift=float("inf"))
    images = [_local_means(coords, features, extent / _PIXELS)
              for coords, features in ((source_coords, source_features), (target_coords, target_features))]
    poses: list[dict[str, Any]] = []
    for origin, candidate in candidates:
        pose = _refine(source_coords, target_coords, source_features, target_features, *candidate, 1.0, bin_size, unlimited)[:2]
        if not any(_same_pose(pose, (other["rotation"], other["translation"]), source_coords, extent) for other in poses):
            score, overlap = _pose_score(pose, *images)
            poses.append(dict(origin=origin, rotation=pose[0], translation=pose[1], score=score, overlap=overlap,
                              angle=float(np.degrees(np.arctan2(pose[0][1, 0], pose[0][0, 0])))))
    poses = sorted((pose for pose in poses if np.isfinite(pose["score"])), key=lambda pose: -pose["score"])
    best = max(poses, key=lambda pose: pose["score"] * (_PASSES_BONUS if pose["origin"] == "passes" and pose["score"] > 0 else 1.0),
               default=None)
    if not poses:
        return start, dict(poses=[], margin=float("nan"))
    poses = [best] + [pose for pose in poses if pose is not best]
    margin = 1.0 if len(poses) == 1 else 0.0 if best["score"] <= 0 else 1.0 - max(poses[1]["score"], 0.0) / best["score"]
    return (poses[0]["rotation"], poses[0]["translation"]), dict(poses=poses, margin=float(margin))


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
        Settings; the rigid alignment uses the fields from ``scales`` to ``pose_candidates``, and ``seed``.
    verbose : bool
        Show a progress bar.

    Returns
    -------
    RigidAlignment
        ``source_transformed`` are the aligned source positions. Passes with fewer than three matches, with fewer matches
        than ``config.ransac_min_samples`` or without a consistent set of matches are skipped and reported in ``history``;
        if all are skipped and the search finds no pose either, the transform is the identity.

    Warns
    -----
    AlignmentWarning
        If the sections agree almost equally well at another pose, so that the wrong one may have been chosen. The
        message is also in ``failures``, and all poses are in ``search``.

    Notes
    -----
    For every bin size, from coarse to fine, the cells are averaged in square bins, bins are matched by the cosine
    similarity of their mean embeddings, and the transform is fitted to the centroids of the matches with RANSAC. The
    transforms of the passes are composed.

    The passes can end at a wrong pose, for example if the sections share little tissue. With ``config.pose_search``, the
    sections are also compared at all rotations and shifts on a coarse grid. The best of these poses and the pose of the
    passes are refined, and the one at which the sections agree best is used.

    The bins limit the accuracy of the passes. With ``config.rigid_refinement``, the transform is then adjusted so that
    the local mean embeddings of both sections agree where both have tissue; tissue without a counterpart has no
    influence. ``refinement`` reports the result.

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

    # Compare the pose of the passes with those of a search over all rotations and shifts
    found, search = inlier_matches is not None, None
    if config.pose_search and n_dims == 2 and min(len(source_coords), len(target_coords)) >= _FEWEST_CELLS:
        pose, search = _best_pose(scale * source_coords, target_coords, source_embedding, target_embedding,
                                  (rotation, translation) if found else None,
                                  min(_bin_sizes(source_coords, target_coords, config)), config)
        if pose is not None:
            (rotation, translation), found = pose, True

    # Refine the transform on the overlap; without a pose there is nothing to start from
    refinement = None
    if config.rigid_refinement and n_dims == 2 and found:
        rotation, translation, refinement = _refine(source_coords, target_coords, source_embedding, target_embedding,
                                                    rotation, translation, scale,
                                                    min(_bin_sizes(source_coords, target_coords, config)), config)

    failures = _check_pose(search)
    _warn(failures, advice="Check the overlay; ``search`` of the rigid alignment lists all poses.")
    return RigidAlignment(
        rotation=rotation,
        translation=translation,
        scale=scale,
        source_coords=source_coords.copy(),
        source_transformed=_apply_transform(source_coords, rotation, translation, scale),
        history=history,
        inlier_matches=inlier_matches,
        refinement=refinement,
        search=search,
        failures=failures
    )
