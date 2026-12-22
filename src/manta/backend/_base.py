"""Abstract compute backend.

MANTA separates *what* is computed (the probabilistic model, implemented once in :mod:`manta.registration` and
:mod:`manta.reconstruction`) from *where* the heavy numerical kernels run. A backend implements a small set of
primitives:

* array conversion (:meth:`Backend.asarray`, :meth:`Backend.to_numpy`) and a few reductions,
* particle-mesh kernels of the image likelihood (:meth:`Backend.splat`, :meth:`Backend.blur`,
  :meth:`Backend.sample`, :meth:`Backend.gradient`) and sparse products with the B-spline design matrix,
* the E-step of the point likelihood (:meth:`Backend.estep_knn`),
* dense symmetric positive-definite linear algebra (:meth:`Backend.cholesky`, :meth:`Backend.cho_solve`,
  :meth:`Backend.cho_inverse`, :meth:`Backend.eigh`, :meth:`Backend.inv`).

Everything else (graphs, mixture models, sparse factorisation of the stack) uses NumPy, SciPy and scikit-learn.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Backend(ABC):
    """
    Interface implemented by every compute backend.

    Attributes
    ----------
    name : str
        Name under which :func:`~manta.backend.get_backend` creates the backend.
    """

    name: str = "abstract"

    @abstractmethod
    def asarray(self, x) -> Any:
        """Convert ``x`` to a backend array (no copy if it already is one)."""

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
    def spmm(self, matrix, x) -> Any:
        """Product ``matrix @ x`` of a SciPy sparse matrix with a dense array."""

    @abstractmethod
    def spmm_T(self, matrix, x) -> Any:
        """Product ``matrix.T @ x`` of a SciPy sparse matrix with a dense array."""

    @abstractmethod
    def splat(self, mesh, points, values) -> Any:
        """Bilinear deposit of ``values`` (n_points, n_channels) at ``points`` onto ``mesh``: (nx, ny, n_channels)."""

    @abstractmethod
    def blur(self, mesh, image, sigma: float) -> Any:
        """Gaussian blur of an image (nx, ny, n_channels) with width ``sigma`` in coordinate units.

        The width is corrected for the smoothing by the bilinear deposit and interpolation.
        """

    @abstractmethod
    def sample(self, mesh, image, points) -> Any:
        """Bilinear interpolation of ``image`` (nx, ny, n_channels) at ``points``: (n_points, n_channels)."""

    @abstractmethod
    def gradient(self, image, pixel_size: float, axis: int) -> Any:
        """Central differences along ``axis`` (one-sided at the borders), as :func:`numpy.gradient`."""

    @abstractmethod
    def estep_knn(self, warped_source, source_weights, source_posteriors, target_posteriors, domain_frequencies,
                  target_coords, sigma, outlier_weight, label_noise, target_area, n_neighbours,
                  return_pairs=False) -> dict[str, Any]:
        """
        E-step of the point likelihood over the nearest warped source cells of every target cell.

        Parameters
        ----------
        warped_source : (n_source, 2) array
            Warped source positions.
        source_weights : (n_source,) array
            Positional confidence of every source cell.
        source_posteriors, target_posteriors : (n_source, n_domains), (n_target, n_domains) arrays
            Soft domain posteriors.
        domain_frequencies : (n_domains,) array
            Pooled domain frequencies.
        target_coords : (n_target, 2) array
            Target positions.
        sigma : float
            Kernel width in coordinate units.
        outlier_weight : float
            Mixture weight of the uniform outlier component.
        label_noise : float
            Probability that a domain label carries no information.
        target_area : float
            Area of the target tissue, the inverse density of the outlier component.
        n_neighbours : int
            Number of candidate source cells per target cell (at most ``n_source`` are used).
        return_pairs : bool
            Also return the candidates and their responsibilities.

        Returns
        -------
        dict
            NumPy arrays and floats:

            * ``matched_mass`` (n_source,): sum of the responsibilities of every source cell,
            * ``matched_sum`` (n_source, 2): responsibility-weighted sum of the target positions,
            * ``matched_square_sum`` (n_source,): responsibility-weighted sum of their squared norms,
            * ``outlier_probability`` (n_target,): posterior probability of the outlier component,
            * ``entropy`` (n_target,): entropy of the responsibilities, outlier component included,
            * ``label_noise_mass``: expected number of matches with an uninformative label,
            * ``log_likelihood``: log-likelihood summed over the target cells,
            * ``gain``: mean over the target cells of the log-likelihood minus that of the outlier component,
            * ``neighbours``, ``responsibilities`` (n_target, n_neighbours): only with ``return_pairs``.
        """

    @abstractmethod
    def cholesky(self, matrix) -> Any:
        """Cholesky factor of a symmetric positive-definite matrix, to be passed to :meth:`cho_solve`."""

    @abstractmethod
    def cho_solve(self, factor, right_hand_side) -> np.ndarray:
        """Solution ``x`` of ``matrix @ x = right_hand_side`` from the Cholesky factor, as a NumPy array."""

    @abstractmethod
    def cho_inverse(self, factor) -> np.ndarray:
        """Inverse of a matrix from its Cholesky factor, as a NumPy array."""

    @abstractmethod
    def eigh(self, matrix) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix, as NumPy arrays."""

    @abstractmethod
    def inv(self, matrix) -> np.ndarray:
        """Inverse of a square matrix, as a NumPy array."""

    def clear_cache(self) -> None:
        """Release cached device copies of sparse matrices (nothing to do for the NumPy backend)."""

    def __repr__(self) -> str:
        return f"<{type(self).__name__} '{self.name}'>"
