"""
Search for the pose of a source section over all rotations and shifts.

The passes of :func:`manta.align_rigid` follow one starting point. They can end at a wrong pose if the sections share
little tissue or if the tissue looks similar at several poses, as in the ring-shaped olfactory bulb. The search
therefore compares the sections at every rotation and shift on a coarse grid (:func:`_find_poses`). The best distinct
poses are then refined and compared again (:func:`_pose_score`).

D is the mean squared difference of the local mean features in the overlap, D0 the value expected by chance, and f the
overlap relative to the smaller section. log(D0 / D) measures how much better than chance the tissue agrees, and a
power of f rewards poses that explain more tissue. The search scores sqrt(f) * log(D0 / D), with D0 for tissue placed
anywhere on the other section.
"""
from __future__ import annotations

import numpy as np

from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter, maximum_filter


_N_FEATURES = 10            # principal components of the embedding that are compared
_PIXELS = 80                # pixels of the search along the extent
_BLUR = 2.0                 # blur width of the search, in pixels
_SMALLEST_OVERLAP = 0.05    # of the smaller section; poses with less overlap are not considered
_DISTINCT = 0.1             # median distance between two distinct poses, in extents


def _rotation(degrees: float) -> np.ndarray:
    """Matrix of a counterclockwise rotation."""
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def _reduce(source_embedding: np.ndarray, target_embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leading principal components of the standardised embeddings of both sections."""
    pooled = np.concatenate([source_embedding, target_embedding]).astype(float)
    sd = pooled.std(0)
    pooled = (pooled - pooled.mean(0)) / np.where(sd > 0, sd, 1.0)
    _, vectors = np.linalg.eigh(pooled.T @ pooled / len(pooled))
    pooled = pooled @ vectors[:, ::-1][:, :_N_FEATURES]
    return pooled[:len(source_embedding)], pooled[len(source_embedding):]


def _raster(points: np.ndarray, features: np.ndarray, origin: float, pixel_size: float, n_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    """Tissue mask and local mean features (n_features, n_pixels, n_pixels) of a section on a square grid."""
    pixel = np.round((points - origin) / pixel_size).astype(int)
    index = pixel[:, 0] * n_pixels + pixel[:, 1]

    def blurred(weights):
        image = np.bincount(index, weights=weights, minlength=n_pixels ** 2).reshape(n_pixels, n_pixels)
        return gaussian_filter(image, _BLUR, mode="constant")

    mass = blurred(np.ones(len(points)))
    tissue = mass >= 0.5 * np.median(mass[pixel[:, 0], pixel[:, 1]])
    means = np.stack([np.where(tissue, blurred(column) / np.maximum(mass, 1e-9), 0.0) for column in features.T])
    return tissue.astype(float), means


def _chance_difference(source_means: np.ndarray, target_means: np.ndarray) -> float:
    """Expected squared difference of a random pixel of the source and one of the target; rows are pixels."""
    return float((source_means ** 2).sum(1).mean() + (target_means ** 2).sum(1).mean()
                 - 2.0 * source_means.mean(0) @ target_means.mean(0))


def _find_poses(source: np.ndarray, target: np.ndarray, source_features: np.ndarray, target_features: np.ndarray,
                extent: float, step: float, n_poses: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    The best distinct poses (rotation, translation) among all rotations, ``step`` degrees apart, and all shifts.

    The shifts of one rotation are compared at once with the Fourier transform.
    """
    pixel_size = extent / _PIXELS
    source_centre, target_centre = source.mean(0), target.mean(0)
    source, target = source - source_centre, target - target_centre
    half_width = max(np.linalg.norm(source, axis=1).max(), np.abs(target).max()) + pixel_size
    n_pixels = int(np.ceil(2.0 * half_width / pixel_size)) + 1
    size = next_fast_len(2 * n_pixels)                  # no wrap-around

    def transform(image):
        return rfft2(image, (size, size))

    def tissue_means(tissue, means):
        return means[:, tissue > 0].T

    target_tissue, target_means = _raster(target, target_features, -half_width, pixel_size, n_pixels)
    target_transforms = transform(target_tissue), transform((target_means ** 2).sum(0)), transform(target_means)

    found = []
    for angle in np.arange(0.0, 360.0, step):
        rotation = _rotation(angle)
        tissue, means = _raster(source @ rotation.T, source_features, -half_width, pixel_size, n_pixels)
        tissue_transform = np.conj(transform(tissue))
        overlap = irfft2(tissue_transform * target_transforms[0], (size, size))
        difference = irfft2(np.conj(transform((means ** 2).sum(0))) * target_transforms[0]
                            + tissue_transform * target_transforms[1]
                            - 2.0 * (np.conj(transform(means)) * target_transforms[2]).sum(0), (size, size))
        smaller = min(tissue.sum(), target_tissue.sum())
        chance = _chance_difference(tissue_means(tissue, means), tissue_means(target_tissue, target_means))
        enough = overlap > max(_SMALLEST_OVERLAP * smaller, 10.0)
        difference = np.maximum(difference, 1e-6 * chance * smaller) / np.where(enough, overlap, 1.0)
        with np.errstate(divide="ignore"):
            score = np.where(enough, np.sqrt(np.clip(overlap / smaller, 0.0, 1.0)) * np.log(max(chance, 1e-300) / np.maximum(difference, 1e-300)), -np.inf)
        peaks = np.flatnonzero((score == maximum_filter(score, 9, mode="wrap")) & enough)
        for peak in peaks[np.argsort(-score.ravel()[peaks])[:n_poses]]:
            shift = np.array(np.unravel_index(peak, score.shape))
            shift = np.where(shift > size // 2, shift - size, shift) * pixel_size
            found.append((score.ravel()[peak], rotation, shift + target_centre - rotation @ source_centre))

    found.sort(key=lambda pose: -pose[0])
    poses = []
    for _, rotation, translation in found:
        if len(poses) < n_poses and all(not _same_pose((rotation, translation), pose, source + source_centre, extent) for pose in poses):
            poses.append((rotation, translation))
    return poses


def _same_pose(first, second, points: np.ndarray, extent: float) -> bool:
    """Whether two (rotation, translation) poses put the points at about the same positions."""
    moves = points @ (first[0] - second[0]).T + first[1] - second[1]
    return float(np.median(np.linalg.norm(moves, axis=1))) < _DISTINCT * extent


def _pose_score(pose, source_images, target_images) -> tuple[float, float]:
    """
    Score of one refined pose and its overlap, from the local means of both sections (:func:`_local_means`).

    f ** 0.2 * log(D0 / D), where D0 is the difference expected if the tissue were shuffled within the overlap. The pose
    must therefore explain the pattern inside the overlap; two regions that are merely of the same kind score near zero.
    """
    source_mesh, source_means, source_tissue = source_images
    target_mesh, target_means, target_tissue = target_images
    source_pixels = source_means[source_tissue]
    moved = (source_mesh.origin + source_mesh.pixel_size * np.argwhere(source_tissue)) @ pose[0].T + pose[1]
    overlap = target_mesh.sample(target_tissue[..., None].astype(float), moved)[:, 0] > 0.5
    if overlap.sum() < 10:
        return -np.inf, 0.0
    source_pixels, target_pixels = source_pixels[overlap], target_mesh.sample(target_means, moved[overlap])
    fraction = min(float(overlap.sum() / min(len(moved), target_tissue.sum())), 1.0)
    chance = max(_chance_difference(source_pixels, target_pixels), 1e-300)
    difference = ((target_pixels - source_pixels) ** 2).sum(1).mean()
    return float(fraction ** 0.2 * np.log(chance / max(difference, 1e-6 * chance))), fraction
