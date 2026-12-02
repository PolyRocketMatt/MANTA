import numpy as np

from scipy.spatial import cKDTree # type:ignore[import-not-found]


def _grid_for(*clouds, step):
    P = np.concatenate(clouds)
    lo = P.min(0) - 2 * step
    shape = tuple(np.ceil((P.max(0) + 2 * step - lo) / step).astype(int))
    return lo, shape


def _jsd(P, Q, axis=-1):
    M = 0.5 * (P + Q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda A: np.where(A > 0, A * np.log2(np.where(A > 0, A, 1) / np.where(M > 0, M, 1)), 0.0).sum(axis)
        return 0.5 * kl(P) + 0.5 * kl(Q)


def _nn(points, queries, k=1):
    d, i = cKDTree(points).query(queries, k)
    return d, i


def _spacing(points):
    d, _ = cKDTree(points).query(points, 2)
    return float(np.median(d[:, 1]))