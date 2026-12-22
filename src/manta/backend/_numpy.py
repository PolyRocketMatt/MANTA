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

    def spmm(self, matrix, x):
        return matrix @ x

    def spmm_T(self, matrix, x):
        return matrix.T @ x

    def splat(self, mesh, points, values):
        return mesh.splat(points, values)

    def blur(self, mesh, image, sigma: float):
        return mesh.blur(image, sigma)

    def sample(self, mesh, image, points):
        return mesh.sample(image, points)

    def gradient(self, image, pixel_size: float, axis: int):
        return np.gradient(image, pixel_size, axis=axis)

    def estep_knn(self, warped_source, source_weights, source_posteriors, target_posteriors, domain_frequencies,
                  target_coords, sigma, outlier_weight, label_noise, target_area, n_neighbours, return_pairs=False):
        from ..registration._estep import _estep_knn
        return _estep_knn(warped_source, source_weights, source_posteriors, target_posteriors, domain_frequencies,
                          target_coords, sigma, outlier_weight, label_noise, target_area, n_neighbours,
                          return_pairs=return_pairs)

    def cholesky(self, matrix):
        return cho_factor(matrix, lower=True)

    def cho_solve(self, factor, right_hand_side) -> np.ndarray:
        return cho_solve(factor, right_hand_side)

    def cho_inverse(self, factor) -> np.ndarray:
        return cho_solve(factor, np.eye(factor[0].shape[0]))

    def eigh(self, matrix):
        return eigh(matrix)

    def inv(self, matrix) -> np.ndarray:
        return np.linalg.inv(matrix)
