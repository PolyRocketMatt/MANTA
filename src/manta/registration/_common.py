"""Internal helpers shared by the registration and reconstruction steps."""
import numpy as np

from scipy.spatial import cKDTree

from ..core.graph import median_spacing


def _occupied_area(points: np.ndarray, spacing: float | None = None) -> float:
    """Area covered by cells: total area of the occupied pixels of side 2 * spacing (default: median spacing)."""
    spacing = median_spacing(points) if spacing is None else spacing
    pixel = 2.0 * spacing
    index = np.floor((points - points.min(0)) / pixel).astype(np.int64)
    return float(len(np.unique(index[:, 0] * 1_000_003 + index[:, 1])) * pixel ** 2)


def _thin(points: np.ndarray, n_cells: int, seed: int) -> np.ndarray:
    """Rows of at most ``n_cells`` random cells, in their original order."""
    if len(points) <= n_cells:
        return np.arange(len(points))
    return np.sort(np.random.default_rng(seed).choice(len(points), n_cells, replace=False))


def _overlap(warped_source: np.ndarray, target: np.ndarray, source_spacing: float, target_spacing: float,
             reach: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Source and target cells that lie on tissue of the other section: (n_source,) and (n_target,) boolean arrays.

    A cell lies on tissue if the nearest cell of the other section is within ``reach`` of its cell spacings. At
    uniform density, less than one cell in 10,000 inside the tissue is farther away.
    """
    to_target, _ = cKDTree(target).query(warped_source, distance_upper_bound=reach * target_spacing)
    to_source, _ = cKDTree(warped_source).query(target, distance_upper_bound=reach * source_spacing)
    return np.isfinite(to_target), np.isfinite(to_source)


def _overlap_mixture(source_in_overlap: np.ndarray, target_in_overlap: np.ndarray, target_area: float) -> tuple[np.ndarray, float]:
    """
    Weights of the source cells and area of the outlier component for a mixture that describes the overlap only.

    The E-step gives every source cell the prior weight 1 / n_source and spreads the outliers over the target. If a part
    of the source has no counterpart, this makes the other cells look like outliers. The returned weights turn the
    prior weight into 1 / (number of source cells in the overlap); the returned area is that of the overlap.
    """
    weights = np.full(len(source_in_overlap), len(source_in_overlap) / max(int(source_in_overlap.sum()), 1))
    return weights, target_area * max(float(target_in_overlap.mean()), 1.0 / len(target_in_overlap))


def _smoothness_from_scale(n_control: int, extent: float, scale: float) -> float:
    """
    Smoothness precision alpha that matches the expected deformation amplitude ``scale * extent``.

    Under the smoothness prior the bending energy theta^T L theta of one component has the expectation
    (n_control - 3) / alpha. It is set equal to the bending energy of a field of amplitude ``scale * extent`` and
    wavelength ``extent / 2`` over an extent x extent box.
    """
    amplitude = scale * extent
    wavenumber_power4 = (2 * np.pi / (0.5 * extent)) ** 4
    return (n_control - 3) / (amplitude ** 2 * wavenumber_power4 * extent ** 2 / 2.0)


def _stack_coefficients(coefficients: np.ndarray) -> np.ndarray:
    """Coefficients (n_control, 2) as one vector (2 n_control,), all x-components first."""
    return np.concatenate([coefficients[:, 0], coefficients[:, 1]])


def _unstack_coefficients(stacked: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_stack_coefficients`: (2 n_control,) -> (n_control, 2)."""
    n_control = len(stacked) // 2
    return np.stack([stacked[:n_control], stacked[n_control:]], 1)


def _channels(source_posteriors, target_posteriors, domain_frequencies):
    """Image channels (occupancy + one per domain) of source and target cells, and the channel weights."""
    n_domains = source_posteriors.shape[1]
    if n_domains == 1:
        return np.ones((len(source_posteriors), 1)), np.ones((len(target_posteriors), 1)), np.ones(1)
    channel_weights = np.r_[1.0, 1.0 / (n_domains * np.maximum(domain_frequencies, 1e-6))]
    source_channels = np.c_[np.ones(len(source_posteriors)), source_posteriors]
    target_channels = np.c_[np.ones(len(target_posteriors)), target_posteriors]
    return source_channels, target_channels, channel_weights
