"""Abstract compute backend.

MANTA separates *what* is computed (the probabilistic model, implemented once in :mod:`manta.registration` and
:mod:`manta.reconstruction`) from *where* the heavy numerical kernels run. A backend implements a small set of
primitives:

* array conversion (:meth:`Backend.asarray`, :meth:`Backend.to_numpy`) and a few reductions,
* particle-mesh kernels of the stage-A image likelihood (:meth:`Backend.splat`, :meth:`Backend.blur`,
  :meth:`Backend.sample`, :meth:`Backend.gradient`) and sparse products with the B-spline design matrix,
* the sparse-candidate E-step of the stage-B point likelihood (:meth:`Backend.estep_knn`),
* dense symmetric positive-definite linear algebra (:meth:`Backend.cholesky`, :meth:`Backend.cho_solve`,
  :meth:`Backend.cho_inverse`, :meth:`Backend.eigh`, :meth:`Backend.inv`).

Everything else (graphs, mixture models, sparse factorisation of the stack) uses NumPy/SciPy/scikit-learn.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Backend(ABC):
    """
    Interface implemented by every compute backend.
    """
    name: str = "abstract"

    @abstractmethod
    def asarray(self, x) -> Any:
        """Convert ``x`` to a backend array (no copy for the NumPy backend)."""

    @abstractmethod
    def to_numpy(self, x) -> np.ndarray:
        """Convert a backend array to a NumPy array."""

    @abstractmethod
    def sum(self, x, axis=None, keepdims: bool = False):
        """Sum over ``axis`` (all axes if ``None``)."""

    @abstractmethod
    def stack(self, arrays, axis: int = 0) -> Any:
        """Stack arrays along a new axis."""

    @abstractmethod
    def spmm(self, A, x):
        """Product ``A @ x`` of a SciPy sparse matrix with a dense backend array."""

    @abstractmethod
    def spmm_T(self, A, x):
        """Product ``A.T @ x`` of a SciPy sparse matrix with a dense backend array."""

    @abstractmethod
    def splat(self, mesh, points, values) -> Any:
        """Bilinear deposit of ``values`` (N, C) at ``points`` onto ``mesh``; returns an image (nx, ny, C)."""

    @abstractmethod
    def blur(self, mesh, img, sigma: float) -> Any:
        """Variance-corrected separable Gaussian blur of an image (nx, ny, C) with physical width ``sigma``."""

    @abstractmethod
    def sample(self, mesh, img, points) -> Any:
        """Bilinear interpolation of ``img`` (nx, ny, C) at ``points``; returns (N, C)."""

    @abstractmethod
    def gradient(self, img, h: float, axis: int) -> Any:
        """Central differences along ``axis`` (one-sided at the borders), as :func:`numpy.gradient`."""

    @abstractmethod
    def estep_knn(self, phi, omega, R, S, pi, Y, sigma, w, nu, area, k, return_pairs=False) -> Any:
        """Sparse-candidate E-step of the point likelihood; returns NumPy sufficient statistics."""

    @abstractmethod
    def cholesky(self, A) -> Any:
        """Cholesky factorisation of a symmetric positive-definite matrix (opaque factor object)."""

    @abstractmethod
    def cho_solve(self, factor, B) -> np.ndarray:
        """Solve ``A X = B`` given the factor of ``A``; returns a NumPy array."""

    @abstractmethod
    def cho_inverse(self, factor) -> np.ndarray:
        """Inverse of ``A`` from its Cholesky factor; returns a NumPy array."""

    @abstractmethod
    def eigh(self, A) -> Any:
        """Eigen-decomposition of a symmetric matrix; returns NumPy ``(w, V)``."""

    @abstractmethod
    def inv(self, A) -> np.ndarray:
        """Inverse of a square matrix; returns a NumPy array."""

    def clear_cache(self) -> None:
        """Release cached device copies of sparse matrices (no-op for the NumPy backend)."""

    def __repr__(self) -> str:
        return f"<{type(self).__name__} '{self.name}'>"
