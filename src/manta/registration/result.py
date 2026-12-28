"""Containers for the output of pairwise registrations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.bspline import Lattice
from ._common import _stack_coefficients, _unstack_coefficients


@dataclass
class RigidAlignment:
    """
    Result of :func:`manta.align_rigid`: the map x -> scale * rotation @ x + translation.

    Attributes
    ----------
    rotation : (2, 2) array
        Rotation matrix.
    translation : (2,) array
        Translation in coordinate units.
    scale : float
        Isotropic scale factor; 1 unless ``PairwiseConfig.allow_scaling`` is set.
    source_coords : (n_source, 2) array
        Source positions before the alignment.
    source_transformed : (n_source, 2) array
        Source positions after the alignment.
    history : list of dict
        One entry per pass with ``bin_size``, ``status`` and ``n_matches``. Successful passes
        (``status == "ok"``) also have ``n_inliers``, ``inlier_ratio`` and ``mean_cosine_sim_inliers``.
    inlier_matches : tuple of two (n_inliers, 2) arrays, optional
        Matched bin centroids (source, target) accepted by RANSAC in the last successful pass. The source centroids
        are those of the pass, after the transform of the previous passes. ``None`` if no pass succeeded.
    refinement : dict, optional
        Refinement on the overlap after the passes. ``status`` is "ok", or starts with "rejected" if the transform of the
        passes was kept. ``sigmas`` are the blur widths and ``n_steps`` is the number of steps. ``overlap_before`` and
        ``overlap_after`` are the shares of the source cells that lie on target tissue, ``mismatch_before`` and
        ``mismatch_after`` the median squared differences of the local mean embeddings there, and ``shift`` is the
        median distance by which the overlap moved. ``None`` if the refinement was not run.
    search : dict, optional
        Poses compared before the refinement, the chosen one first, in ``poses``: ``origin`` ("passes" or "search"), ``rotation``,
        ``translation``, ``angle`` (degrees), ``score`` (agreement in the overlap; 0 is chance level) and ``overlap``
        (share of the smaller section). ``margin`` is the relative difference between the
        score of the chosen pose and the best other one, negative if the other one is higher. ``None`` if
        the search was not run.
    failures : list of str
        Signs that the pose is wrong; empty if there are none.
    """

    rotation: np.ndarray
    translation: np.ndarray
    scale: float
    source_coords: np.ndarray
    source_transformed: np.ndarray
    history: list[dict[str, Any]]
    inlier_matches: tuple | None
    refinement: dict[str, Any] | None = None
    search: dict[str, Any] | None = None
    failures: list[str] = field(default_factory=list)

    def transform(self, points=None) -> np.ndarray:
        """
        Apply the rigid transform.

        Parameters
        ----------
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.

        Returns
        -------
        (n_points, 2) array
        """
        points = np.asarray(self.source_coords if points is None else points, dtype=float)
        return (self.scale * (self.rotation @ points.T)).T + self.translation


@dataclass
class NonRigidAlignment:
    """
    Result of :func:`manta.align_non_rigid`: a displacement field with its posterior and diagnostics per cell.

    The mode of the field is given by ``coefficients`` on ``lattice``. Its Laplace posterior is represented on
    ``posterior_lattice`` by ``posterior_coefficients`` and ``posterior_covariance``. The matrices and vectors of the
    posterior hold all x-components first, then all y-components. ``n_control`` is the number of control points of
    ``lattice``, ``n_posterior`` that of ``posterior_lattice``. With ``PairwiseConfig(max_posterior_points=0)`` there is
    no posterior: its lattice, vectors and matrices are ``None``, and the numbers that follow from it NaN.

    Attributes
    ----------
    lattice : Lattice
        Lattice of the displacement field.
    coefficients : (n_control, 2) array
        Posterior mode of the control-point displacements, in coordinate units.
    posterior_lattice : Lattice
        Lattice of the posterior, equal to ``lattice`` or coarser.
    posterior_coefficients : (n_posterior, 2) array
        Mode on ``posterior_lattice`` (least-squares projection if it is coarser).
    posterior_covariance : (2 n_posterior, 2 n_posterior) array
        Posterior covariance, the inverse of ``information`` plus the prior precision.
    information : (2 n_posterior, 2 n_posterior) array
        Observed information of the data, divided by ``design_effect`` and without its negative eigenvalues.
    prior_gradient : (2 n_posterior,) array
        Gradient of the negative log prior at the mode: prior precision times the difference between the mode and the
        centre of the prior.
    dof : float
        Number of parameters determined by the data, the trace of ``information @ posterior_covariance``.
    kernel_variance : float
        Variance sigma^2 of the Gaussian kernel of the point likelihood, in squared coordinate units.
    outlier_weight : float
        Mixture weight of the outlier component, for the target cells in the overlap.
    label_noise : float
        Probability that a domain label carries no information.
    smoothness : float
        Precision of the smoothness (bending) prior.
    tear_weights : (n_stencils,) array
        Weight of every bending stencil; 1 = no tear.
    stencil_centres : (n_stencils, 2) array
        Positions of the bending stencils of ``lattice``.
    source_coords, target_coords : (n_source, 2), (n_target, 2) arrays
        Input positions.
    matched_mass : (n_source,) array
        Expected number of target cells generated by each source cell.
    matched_sum : (n_source, 2) array
        Sum of the target positions weighted by their responsibilities for each source cell.
    outlier_probability : (n_target,) array
        Posterior probability that a target cell has no source cell.
    entropy : (n_target,) array
        Entropy of the correspondence of each target cell, in nats.
    support : (n_source,) array
        ``matched_mass`` relative to its mean over the source cells in the overlap.
    source_in_overlap, target_in_overlap : (n_source,), (n_target,) bool arrays
        Cells that lie on tissue of the other section after the registration.
    cell_displacement_sd : (n_source,) array
        Posterior standard deviation of the displacement at the source cells (rms of the two components).
    score : float
        Mean gain in log-likelihood per target cell over the outlier component alone.
    clipped_fraction : float
        Share of the absolute eigenvalue sum of the observed information that was negative and therefore removed.
    design_effect : float
        Factor by which the information was divided to account for spatially correlated residuals.
    point_accepted : bool
        Whether the field of the point stage passed the comparison with that of the image stage in the overlap.
    affine_parameters : (6,) array, optional
        Parameters of the affine stage: the 2 x 2 linear part (row by row) of the displacement as a function of the
        source position relative to the centroid in units of the source extent, then the displacement of the centroid.
        They are relative to the field at the start of the stage. ``None`` without affine stage.
    image_history : list of dict
        One entry per level of the image stage with ``level`` (-2 = rotation search, -1 = affine fit), ``sigma`` and,
        for the fits, ``n_parameters`` (of the fitted map: 6, or two per control point), ``n_domains``,
        ``noise_variance`` and ``n_evaluations``. B-spline levels also have ``pixels_per_noise_sample`` and ``mesh_shape``, the rotation search has ``rotation_scan_angle`` (degrees).
    point_history : list of dict
        One entry per iteration of the point stage with ``iteration``, ``sigma``, ``outlier_weight``, ``label_noise``,
        ``smoothness``, ``max_change``, ``log_likelihood``, ``gain``, ``n_neighbours`` and ``min_jacobian``. If the
        result was compared with the image stage, a last entry has ``mismatch_image_stage`` and
        ``mismatch_point_stage``, the mean squared differences of the domain composition in the overlap, and
        ``accepted``.
    selection : dict, optional
        Filled when the deformation scale was chosen automatically: ``parameter``, ``scores`` (held-out score of every
        candidate), ``chosen`` and ``seconds`` (run time of the comparison).
    checks : dict
        Source before and after the registration. ``shift`` is the length of the mean displacement relative to the
        extent. ``overlap_before`` and ``overlap_after`` are the shares of the source cells on target tissue.
        ``agreement_before`` and ``agreement_after`` compare the domains of these cells and their nearest target cells
        (1: equal, 0: chance level, NaN without domains). ``flexibility`` is the deformation scale that matches the learned
        smoothness, relative to the one that was set; far above 1 if the field was set too stiff (NaN if the smoothness
        was not learned or the point stage was rejected).
    failures : list of str
        Signs in ``checks`` that the registration failed; empty if there are none. In a stack, those of the rigid
        alignment of the pair come first.
    partial_overlap : dict, optional
        Choice of the settings for partial overlaps: whether they were ``used`` and the ``reason``. With the automatic
        choice also the ``overlap`` before the registration (smaller of the shares of both sections) and, if they were
        tested, the agreement of the domains with (``agreement_partial``) and without them (``agreement_whole``).
        ``seconds`` is the run time of the choice. ``None`` with ``PairwiseConfig(partial_overlap="never")``.
    """

    lattice: Lattice
    coefficients: np.ndarray
    posterior_lattice: Lattice
    posterior_coefficients: np.ndarray
    posterior_covariance: np.ndarray
    information: np.ndarray
    prior_gradient: np.ndarray
    dof: float
    kernel_variance: float
    outlier_weight: float
    label_noise: float
    smoothness: float
    tear_weights: np.ndarray
    stencil_centres: np.ndarray

    source_coords: np.ndarray
    target_coords: np.ndarray

    matched_mass: np.ndarray
    matched_sum: np.ndarray
    outlier_probability: np.ndarray
    entropy: np.ndarray
    support: np.ndarray
    source_in_overlap: np.ndarray
    target_in_overlap: np.ndarray
    cell_displacement_sd: np.ndarray
    score: float
    clipped_fraction: float
    design_effect: float = 1.0
    point_accepted: bool = True
    affine_parameters: np.ndarray | None = None

    image_history: list = field(default_factory=list)
    point_history: list = field(default_factory=list)

    selection: dict | None = None
    partial_overlap: dict[str, Any] | None = None
    checks: dict = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def _points_or_source(self, points) -> np.ndarray:
        """``points`` as a float array, or the source cells if ``None``."""
        return self.source_coords if points is None else np.asarray(points, float)

    @property
    def stacked_coefficients(self) -> np.ndarray:
        """``posterior_coefficients`` as one vector (2 n_posterior,), all x-components first."""
        return _stack_coefficients(self.posterior_coefficients)

    def displacement(self, points=None) -> np.ndarray:
        """
        Displacement field at given positions.

        Parameters
        ----------
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.

        Returns
        -------
        (n_points, 2) array
            Displacements in coordinate units.
        """
        return self.lattice.displacement(self._points_or_source(points), self.coefficients)

    def transform(self, points=None) -> np.ndarray:
        """
        Move positions from the source onto the target.

        Parameters
        ----------
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.

        Returns
        -------
        (n_points, 2) array
        """
        points = self._points_or_source(points)
        return points + self.lattice.displacement(points, self.coefficients)

    def displacement_covariance(self, points=None) -> np.ndarray:
        """
        Posterior covariance of the displacement at given positions.

        Parameters
        ----------
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.

        Returns
        -------
        (n_points, 2, 2) array
            Covariance matrices in squared coordinate units.
        """
        points = self._points_or_source(points)
        n_control = self.posterior_lattice.n_control
        columns, values = self.posterior_lattice.basis_entries(points)
        covariance = np.empty((len(points), 2, 2))
        for a in range(2):
            for b in range(2):
                block = self.posterior_covariance[a * n_control:(a + 1) * n_control, b * n_control:(b + 1) * n_control]
                covariance[:, a, b] = np.einsum(
                    "na,nab,nb->n", values, block[columns[:, :, None], columns[:, None, :]], values
                )
        return covariance

    def displacement_sd(self, points=None) -> np.ndarray:
        """
        Posterior standard deviation of the displacement at given positions.

        Parameters
        ----------
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.

        Returns
        -------
        (n_points,) array
            Root mean square of the standard deviations of the two components, in coordinate units.
        """
        covariance = self.displacement_covariance(points)
        return np.sqrt(0.5 * (covariance[:, 0, 0] + covariance[:, 1, 1]))

    def jacobian_det(self, points=None) -> np.ndarray:
        """
        Determinant of the Jacobian of the transform at given positions.

        Parameters
        ----------
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.

        Returns
        -------
        (n_points,) array
            Local change of area: 1 = none, below 1 = compression, 0 or less = fold.
        """
        return self.lattice.jacobian_det(self._points_or_source(points), self.coefficients)

    def tear_map(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Strength of tearing at every bending stencil.

        Returns
        -------
        centres : (n_stencils, 2) array
            Positions of the stencils.
        strength : (n_stencils,) array
            ``1 - tear_weights`` clipped to [0, 1]; zero everywhere unless ``PairwiseConfig.tears`` is set.
        """
        return self.stencil_centres, np.clip(1.0 - self.tear_weights, 0.0, 1.0)

    def samples(self, n_samples: int = 10, points=None, seed: int = 0) -> np.ndarray:
        """
        Draw posterior samples of the warped positions.

        Parameters
        ----------
        n_samples : int
            Number of samples.
        points : (n_points, 2) array, optional
            Positions in the frame of the source; ``None`` takes the source cells.
        seed : int
            Seed of the random numbers.

        Returns
        -------
        (n_samples, n_points, 2) array
        """
        rng = np.random.default_rng(seed)
        points = self._points_or_source(points)
        n_parameters = len(self.posterior_covariance)
        covariance_factor = np.linalg.cholesky(self.posterior_covariance + 1e-10 * np.eye(n_parameters))
        basis = self.posterior_lattice.basis(points)
        mean = self.transform(points)
        return np.stack([mean + basis @ _unstack_coefficients(covariance_factor @ rng.standard_normal(n_parameters))
                         for _ in range(n_samples)])
