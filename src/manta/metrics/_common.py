"""Helpers shared by the metrics."""
import numpy as np

from scipy.spatial import cKDTree  # type: ignore[import-not-found]


def _grid_for(*point_sets, step):
    """Lower corner and shape of a grid of pixel size ``step`` that covers all point sets with a margin of 2 pixels."""
    points = np.concatenate(point_sets)
    lower = points.min(0) - 2 * step
    shape = tuple(np.ceil((points.max(0) + 2 * step - lower) / step).astype(int))
    return lower, shape


def _jsd(first, second, axis=-1):
    """Jensen-Shannon divergence (in bits) between two arrays of distributions along ``axis``."""
    mixture = 0.5 * (first + second)

    def divergence_from_mixture(distribution):
        ratio = np.where(distribution > 0, distribution, 1) / np.where(mixture > 0, mixture, 1)
        return np.where(distribution > 0, distribution * np.log2(ratio), 0.0).sum(axis)

    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * divergence_from_mixture(first) + 0.5 * divergence_from_mixture(second)


def _spacing(points):
    """Median distance of a point to its nearest neighbour."""
    distances, _ = cKDTree(points).query(points, 2)
    return float(np.median(distances[:, 1]))
