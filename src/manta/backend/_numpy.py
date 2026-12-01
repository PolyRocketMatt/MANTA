"""NumPy/SciPy reference backend (CPU)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from ._base import Backend


class NumpyBackend(Backend):
    """Reference CPU backend built on NumPy and SciPy."""

    name = "numpy"

    def asarray(self, x):
        return x if isinstance(x, np.ndarray) else np.asarray(x)

    def to_numpy(self, x) -> np.ndarray:
        return np.asarray(x)

    def sum(self, x, axis=None, keepdims: bool = False):
        return x.sum() if axis is None else x.sum(axis, keepdims=keepdims)

    def stack(self, arrays, axis: int = 0):
        return np.stack(arrays, axis)

    def spmm(self, A, x):
        return A @ x

    def spmm_T(self, A, x):
        return A.T @ x

    def splat(self, mesh, points, values):
        return mesh.splat(points, values)

    def blur(self, mesh, img, sigma: float):
        return mesh.blur(img, sigma)

    def sample(self, mesh, img, points):
        return mesh.sample(img, points)

    def gradient(self, img, h: float, axis: int):
        return np.gradient(img, h, axis=axis)

    def estep_knn(self, phi, omega, R, S, pi, Y, sigma, w, nu, area, k, return_pairs=False):
        from ..registration._estep import _estep_knn
        return _estep_knn(phi, omega, R, S, pi, Y, sigma, w, nu, area, k, return_pairs=return_pairs)

    def cholesky(self, A):
        return cho_factor(A, lower=True)

    def cho_solve(self, factor, B) -> np.ndarray:
        return cho_solve(factor, B)

    def cho_inverse(self, factor) -> np.ndarray:
        return cho_solve(factor, np.eye(factor[0].shape[0]))

    def eigh(self, A):
        return eigh(A)

    def inv(self, A) -> np.ndarray:
        return np.linalg.inv(A)
