"""Internal helpers shared by the registration and reconstruction steps."""
import numpy as np

from ..core.graph import median_spacing


def _occupied_area(points: np.ndarray, spacing: float | None = None) -> float:
    """Area covered by cells: total area of the occupied pixels of side 2 * spacing (default: median spacing)."""
    spacing = median_spacing(points) if spacing is None else spacing
    pixel = 2.0 * spacing
    index = np.floor((points - points.min(0)) / pixel).astype(np.int64)
    return float(len(np.unique(index[:, 0] * 1_000_003 + index[:, 1])) * pixel ** 2)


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
