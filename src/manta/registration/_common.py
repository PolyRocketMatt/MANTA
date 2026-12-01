"""Internal helpers shared by the registration and reconstruction steps."""
import numpy as np

from ..core.graph import median_spacing


def _occupied_area(points: np.ndarray, spacing: float | None = None) -> float:
    """Area covered by cells: number of occupied pixels of side 2 * spacing."""
    spacing = median_spacing(points) if spacing is None else spacing
    pix = 2.0 * spacing
    ij = np.floor((points - points.min(0)) / pix).astype(np.int64)
    return float(len(np.unique(ij[:, 0] * 1_000_003 + ij[:, 1])) * pix ** 2)


def _alpha_from_scale(P: int, extent: float, scale: float) -> float:
    """Bending precision such that E[theta^T L theta] (= (P - 3) / alpha) equals the bending energy of a field
    of amplitude scale * extent and wavelength extent / 2 over an extent x extent box."""
    A = scale * extent
    k4 = (2 * np.pi / (0.5 * extent)) ** 4
    return (P - 3) / (A ** 2 * k4 * extent ** 2 / 2.0)


def _stack_theta(theta: np.ndarray) -> np.ndarray:
    """(P, 2) -> (2P,) with the x-component first."""
    return np.concatenate([theta[:, 0], theta[:, 1]])


def _unstack_theta(t: np.ndarray) -> np.ndarray:
    P = len(t) // 2
    return np.stack([t[:P], t[P:]], 1)


def _channels(R, S, pi):
    K = R.shape[1]
    if K == 1:
        return np.ones((len(R), 1)), np.ones((len(S), 1)), np.ones(1)
    c = np.r_[1.0, 1.0 / (K * np.maximum(pi, 1e-6))]
    return np.c_[np.ones(len(R)), R], np.c_[np.ones(len(S)), S], c


