"""
Assembly of a stack: turn the posteriors of the pairwise registrations into one correction per section.

Every section k carries an unknown sectioning artefact u_k (a displacement field on the common lattice), and the
anatomy changes along z by M_k. A one-sided registration of section k onto section l observes the difference

    d_kl  ~=  v_l - v_k,          v_k = u_k + M_k,

through the Laplace approximation of its data log-likelihood (information matrix I_e, linear term b_e). Priors:

    u_k   ~ N(0, (beta L2 + beta0 I)^-1)                 independent across sections
    M     : second-order random walk along z per control point, with a learned precision eta_p,
            plus weak spatial smoothness (gamma) and a weak ridge (eps_M)
    tau_e ~ Gamma(nu_p / 2, nu_p / 2)                    robust weight of pair e (clipped to [0.001, 1])

Artefacts are inconsistent between neighbours, whereas anatomy changes smoothly along z; the posterior separates the
two. All conditionals are Gaussian or Gamma. The expectations needed by the updates of the precisions are estimated
from exact posterior samples obtained by perturb-and-MAP.

The unknowns are stacked as [v_1, ..., v_K, u_1, ..., u_K]. Each block holds the x-components of all control points
followed by the y-components (2 * n_control values).

Symbols and names in the code
    u, M                 artefact_fields, anatomy_fields
    beta                 artefact_precision          (bending precision of u)
    beta0                artefact_ridge              (magnitude precision of u)
    eta                  anatomy_precision           (per control point, along z)
    gamma                anatomy_spatial_precision   (bending precision of M)
    eps_M                anatomy_ridge
    tau                  pair_weights
    nu_p                 StackConfig.pair_dof
    I_e, b_e             information, linear_term

Options of StackConfig that are off by default
    auto_scales   artefact scale estimated from the pair fields (method of moments) instead of artefact_scale
    calibrate     posterior samples inflated by the dispersion of the pair misfit
    solver="cg"   Jacobi-preconditioned conjugate gradients instead of a sparse LU (no fill-in, less memory)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from scipy.sparse.linalg import LinearOperator, cg, splu
from tqdm import tqdm

from ..config import StackConfig
from ..core.bspline import Lattice
from ..registration._common import _smoothness_from_scale, _unstack_coefficients


__all__ = ["assemble", "StackResult", "chain_alignment"]


@dataclass
class StackResult:
    """
    Result of :func:`assemble`.

    Attributes
    ----------
    lattice : Lattice
        Lattice of all fields.
    z : (n_sections,) array
        Section positions.
    artefact_fields : (n_sections, n_control, 2) array
        Posterior mean of the artefact of every section.
    anatomy_fields : (n_sections, n_control, 2) array
        Posterior mean of the anatomical displacement of every section.
    artefact_samples : (n_samples, n_sections, n_control, 2) array
        Posterior samples of the artefact fields.
    pair_weights : dict
        ``{(source, target): weight}``, the robust weight of every pair.
    artefact_precision : float
        Bending precision of the artefacts.
    anatomy_precision : (n_control,) array
        Precision of the anatomy along z at every control point.
    history : list of dict
        Precisions and pair weights after every iteration.
    dispersion : float
        Dispersion of the pair misfit by which ``artefact_samples`` were inflated (``StackConfig.calibrate``).
    artefact_scale : float or None
        Artefact scale estimated from the pairs (``StackConfig.auto_scales``), in the units of the coordinates;
        ``StackConfig.artefact_scale`` is a fraction of the extent.
    """

    lattice: Lattice
    z: np.ndarray
    artefact_fields: np.ndarray
    anatomy_fields: np.ndarray
    artefact_samples: np.ndarray
    pair_weights: dict
    artefact_precision: float
    anatomy_precision: np.ndarray
    history: list = field(default_factory=list)
    dispersion: float = 1.0
    artefact_scale: float | None = None

    def correction(self, section: int, points) -> np.ndarray:
        """
        Artefact displacement of a section, which :meth:`aligned` subtracts.

        Parameters
        ----------
        section : int
            Index of the section.
        points : (n_points, 2) array
            Positions in the frame of the section.

        Returns
        -------
        (n_points, 2) array
        """
        return self.lattice.displacement(points, self.artefact_fields[section])

    def aligned(self, section: int, points) -> np.ndarray:
        """
        Aligned 2D positions of points of a section, i.e. without the artefact.

        Parameters
        ----------
        section : int
            Index of the section.
        points : (n_points, 2) array
            Positions in the frame of the section.

        Returns
        -------
        (n_points, 2) array
        """
        points = np.asarray(points, float)
        return points - self.correction(section, points)

    def aligned_sd(self, section: int, points) -> np.ndarray:
        """
        Posterior standard deviation of the aligned positions of a section.

        Parameters
        ----------
        section : int
            Index of the section.
        points : (n_points, 2) array
            Positions in the frame of the section.

        Returns
        -------
        (n_points,) array
            Rms of the two components, in the units of the coordinates.
        """
        basis = self.lattice.basis(points)
        sample_displacements = np.stack([basis @ sample[section] for sample in self.artefact_samples])
        return np.sqrt(sample_displacements.var(0).mean(1))

    def xyz(self, section: int, points) -> np.ndarray:
        """
        Aligned 3D positions of points of a section.

        Parameters
        ----------
        section : int
            Index of the section.
        points : (n_points, 2) array
            Positions in the frame of the section.

        Returns
        -------
        (n_points, 3) array
        """
        aligned = self.aligned(section, points)
        return np.c_[aligned, np.full(len(aligned), self.z[section])]


def _z_stencils(z: np.ndarray):
    """Rows of the second derivative along z for non-uniform spacing, with quadrature weights."""
    n_sections = len(z)
    rows, weights = [], []
    for k in range(n_sections - 2):
        gap_below, gap_above = z[k + 1] - z[k], z[k + 2] - z[k + 1]
        scale = 2.0 / (gap_below + gap_above)
        row = np.zeros(n_sections)
        row[k] = scale / gap_below
        row[k + 1] = -scale * (1 / gap_below + 1 / gap_above)
        row[k + 2] = scale / gap_above
        rows.append(row)
        weights.append(0.5 * (gap_below + gap_above))
    if not rows:
        return np.zeros((0, n_sections)), np.zeros(0)
    return np.asarray(rows), np.asarray(weights)


def _cg_solver(system):
    """Solver function for the SPD stack precision using Jacobi-preconditioned conjugate gradients."""
    diagonal = system.diagonal()
    preconditioner = LinearOperator(system.shape, matvec=lambda vector: vector / diagonal)  # type: ignore
    system = system.tocsr()

    def solve(right_hand_side):
        solution, _ = cg(system, right_hand_side, rtol=1e-10, maxiter=20000, M=preconditioner)
        return solution

    return solve


def _artefact_scale_from_pairs(coords: list, pairs: dict, lattice: Lattice) -> float | None:
    """
    Method-of-moments artefact scale, in the units of the coordinates.

    For consecutive adjacent pairs, the second difference d_{k+1,k+2} - d_{k,k+1} ~= u_{k+2} - 2 u_{k+1} + u_k
    (plus smooth anatomy) has variance 6 sigma_u^2 per component for independent artefacts, so
    sigma_u ~= rms(second difference) / sqrt(6). The median over k is returned (None if fewer than 3 sections).
    """
    estimates = []
    n_sections = len(coords)
    for k in range(n_sections - 2):
        if (k, k + 1) in pairs and (k + 1, k + 2) in pairs:
            basis = lattice.basis(coords[k + 1])
            second_difference = basis @ (pairs[(k + 1, k + 2)].posterior_coefficients - pairs[(k, k + 1)].posterior_coefficients)
            estimates.append(float(np.sqrt((second_difference ** 2).sum(1).mean() / 2.0) / np.sqrt(6.0)))
    return float(np.median(estimates)) if estimates else None


def assemble(
    coords: list[np.ndarray],
    z: np.ndarray,
    pairs: dict,
    config: StackConfig | None = None,
    extent: float | None = None,
    verbose: bool = True,
) -> StackResult:
    """
    Combine pairwise registrations into one artefact correction per section.

    Parameters
    ----------
    coords : list of (n_cells, 2) arrays
        Cell positions of every section, ordered by z and in one rigid frame.
    z : (n_sections,) array
        Section positions.
    pairs : dict
        ``{(source, target): result}`` with source < target, all on the same posterior lattice. The results are
        :class:`~manta.NonRigidAlignment` or :class:`~manta.reconstruction.reconcile.PairConstraint`.
    config : StackConfig, optional
        Configuration of the assembly.
    extent : float, optional
        Tissue extent that scales the priors (default: extent of all sections).
    verbose : bool
        Show a progress bar.

    Returns
    -------
    StackResult
    """
    config = config or StackConfig()
    rng = np.random.default_rng(config.seed)
    z = np.asarray(z, float)
    n_sections = len(z)

    # Common lattice and sizes
    lattice = next(iter(pairs.values())).posterior_lattice
    n_control = lattice.n_control
    n_params = 2 * n_control                       # x- and y-components of one field
    n_total = n_sections * n_params                # all v (or all u) fields
    if extent is None:
        all_points = np.concatenate(coords, 0)
        extent = float((all_points.max(0) - all_points.min(0)).max())

    # Spatial bending operators (per component and for both components)
    bending_stencils, _ = lattice.bending_stencils()
    bending_stencils = bending_stencils.tocsr()
    bending_precision = (bending_stencils.T @ bending_stencils).tocsr()
    bending_precision_xy = sp.block_diag([bending_precision, bending_precision]).tocsr()
    bending_stencils_xy = sp.block_diag([bending_stencils, bending_stencils]).tocsr()

    # Artefact scale: configured, or estimated from the pair fields (auto_scales)
    artefact_scale = config.artefact_scale
    estimated_scale = None
    if config.auto_scales:
        estimated_scale = _artefact_scale_from_pairs(coords, pairs, lattice)
        if estimated_scale is not None:
            artefact_scale = estimated_scale / extent

    # Artefact prior: bending precision beta and ridge beta0
    artefact_precision_init = _smoothness_from_scale(n_control, extent, artefact_scale)
    artefact_precision = artefact_precision_init
    ridge_scale = artefact_scale if config.ridge_scale is None or config.auto_scales else config.ridge_scale
    artefact_ridge_init = 1.0 / (ridge_scale * extent) ** 2
    artefact_ridge = artefact_ridge_init

    # Anatomy prior: second-order random walk along z (eta per control point), spatial smoothness and a ridge
    z_stencils, z_weights = _z_stencils(z)
    z_span = max(z.max() - z.min(), 1e-9)
    z_wavelength = z_span / 2.0
    anatomy_amplitude = config.anatomy_scale * extent
    anatomy_precision_init = max(n_sections - 2, 1) / (
        anatomy_amplitude ** 2 * (2 * np.pi / z_wavelength) ** 4 * z_span / 2.0
    )
    anatomy_precision = np.full(n_control, anatomy_precision_init)
    anatomy_spatial_precision = config.anatomy_spatial * artefact_precision_init
    anatomy_ridge = 1.0 / extent ** 2

    # Robust pair weights
    pair_weights = {pair: 1.0 for pair in pairs}

    # Square-root factors of the pair information matrices (I_e = F F^T), used to draw perturbations
    information_factors = {}
    for pair, result in pairs.items():
        eigenvalues, eigenvectors = np.linalg.eigh(result.information)
        information_factors[pair] = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))

    # Sparsified pair information matrices (entries below information_tolerance * max|diag| dropped)
    sparse_information = {}
    for pair, result in pairs.items():
        threshold = config.information_tolerance * np.abs(np.diag(result.information)).max()
        sparse_information[pair] = sp.coo_matrix(np.where(np.abs(result.information) > threshold, result.information, 0.0))

    history = []

    def build_system():
        """Posterior precision and right-hand side of the stacked unknowns [v; u]."""

        # Data term: every pair constrains v_target - v_source
        rows, columns, values = [], [], []
        right_hand_side = np.zeros(2 * n_total)
        for (source, target), result in pairs.items():
            information = sparse_information[(source, target)]
            linear_term = result.information @ result.stacked_coefficients + result.prior_gradient
            for row_section, row_sign in ((source, -1.0), (target, 1.0)):
                right_hand_side[row_section * n_params:(row_section + 1) * n_params] += (
                    pair_weights[(source, target)] * row_sign * linear_term)
                for column_section, column_sign in ((source, -1.0), (target, 1.0)):
                    rows.append(information.row + row_section * n_params)
                    columns.append(information.col + column_section * n_params)
                    values.append(pair_weights[(source, target)] * row_sign * column_sign * information.data)
        data_precision = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(n_total, n_total)
        )

        # Prior precision of the anatomy M = v - u and of the artefacts u
        anatomy_precision_xy = sp.diags(np.r_[anatomy_precision, anatomy_precision])
        anatomy_prior = (
            sp.kron(sp.csr_matrix(z_stencils.T @ np.diag(z_weights) @ z_stencils), anatomy_precision_xy)
            + sp.kron(sp.eye(n_sections), anatomy_spatial_precision * bending_precision_xy)
            + anatomy_ridge * sp.eye(n_total)
        ).tocsr()
        artefact_prior = (
            sp.kron(sp.eye(n_sections), artefact_precision * bending_precision_xy)
            + artefact_ridge * sp.eye(n_total)
        ).tocsr()

        # Joint precision in the variables (v, u), with M = v - u
        system = sp.bmat(
            [[data_precision + anatomy_prior, -anatomy_prior], [-anatomy_prior, artefact_prior + anatomy_prior]]
        ).tocsc()
        return system, right_hand_side

    def sample_perturbation():
        """Random right-hand side whose solution is an exact posterior sample (perturb-and-MAP)."""
        perturbation = np.zeros(2 * n_total)

        # Data term
        for (source, target), factor in information_factors.items():
            noise = np.sqrt(pair_weights[(source, target)]) * (factor @ rng.standard_normal(factor.shape[1]))
            perturbation[target * n_params:(target + 1) * n_params] += noise
            perturbation[source * n_params:(source + 1) * n_params] -= noise

        # Prior on u
        artefact_noise = np.concatenate(
            [np.sqrt(artefact_precision) * (bending_stencils_xy.T @ rng.standard_normal(bending_stencils_xy.shape[0]))  # type: ignore
             for _ in range(n_sections)]
        )
        artefact_noise += np.sqrt(artefact_ridge) * rng.standard_normal(n_total)

        # Prior on M = v - u
        z_factor = sp.kron(
            sp.csr_matrix(np.diag(np.sqrt(z_weights)) @ z_stencils),
            sp.diags(np.sqrt(np.r_[anatomy_precision, anatomy_precision])),
        )
        anatomy_noise = (z_factor.T @ rng.standard_normal(z_factor.shape[0])  # type: ignore
                         if z_factor.shape[0] else np.zeros(n_total))  # type: ignore
        anatomy_noise = anatomy_noise + np.concatenate(
            [np.sqrt(anatomy_spatial_precision)
             * (bending_stencils_xy.T @ rng.standard_normal(bending_stencils_xy.shape[0]))  # type: ignore
             for _ in range(n_sections)]
        )
        anatomy_noise = anatomy_noise + np.sqrt(anatomy_ridge) * rng.standard_normal(n_total)

        perturbation[:n_total] += anatomy_noise
        perturbation[n_total:] += artefact_noise - anatomy_noise
        return perturbation

    for iteration in tqdm(range(config.n_iter), desc="Stacking", disable=not verbose):
        # Posterior mean and samples
        system, right_hand_side = build_system()
        if config.solver == "cg":
            solve = _cg_solver(system)
        else:
            solve = splu(system).solve
        mean = solve(right_hand_side)
        samples = np.stack([solve(right_hand_side + sample_perturbation()) for _ in range(config.n_samples)])
        total_samples = samples[:, :n_total].reshape(-1, n_sections, n_params)       # v
        artefact_samples = samples[:, n_total:].reshape(-1, n_sections, n_params)    # u
        anatomy_samples = total_samples - artefact_samples                           # M

        # Hyper-parameters (Gamma posterior means from the sampled expectations)
        if config.learn_precisions:
            expected_artefact_energy = np.mean(
                [sum(float(sample[k] @ (bending_precision_xy @ sample[k])) for k in range(n_sections))
                 for sample in artefact_samples]
            )
            artefact_precision = (1.0 + n_sections * (n_params - 6) / 2.0) / (
                1.0 / artefact_precision_init + 0.5 * expected_artefact_energy
            )
            if config.learn_ridge:
                expected_artefact_norm = np.mean([float((sample ** 2).sum()) for sample in artefact_samples])
                artefact_ridge = (1.0 + n_sections * n_params / 2.0) / (
                    1.0 / artefact_ridge_init + 0.5 * expected_artefact_norm
                )
            if len(z_weights):
                second_differences = np.einsum("rk,skn->srn", z_stencils, anatomy_samples)   # (n_samples, n_stencils, n_params)
                expected_anatomy_energy = (z_weights[None, :, None] * second_differences ** 2).sum(1).mean(0)
                expected_anatomy_energy = expected_anatomy_energy[:n_control] + expected_anatomy_energy[n_control:]
                anatomy_precision = (1.0 + (n_sections - 2)) / (
                    1.0 / anatomy_precision_init + 0.5 * expected_anatomy_energy
                )

        # Robust pair weights from the expected misfit of every pair
        if config.robust:
            for (source, target), result in pairs.items():
                pair_mode = result.stacked_coefficients
                misfits = []
                for sample in total_samples:
                    delta = sample[target] - sample[source] - pair_mode
                    misfits.append(float(delta @ (result.information @ delta) - 2 * delta @ result.prior_gradient))
                expected_misfit = max(np.mean(misfits), 0.0)
                pair_weights[(source, target)] = float(
                    np.clip((config.pair_dof + result.dof) / (config.pair_dof + expected_misfit), 1e-3, 1.0)
                )

        history.append(
            dict(iteration=iteration, artefact_precision=float(artefact_precision), artefact_ridge=float(artefact_ridge),
                 anatomy_precision_mean=float(np.mean(anatomy_precision)),
                 pair_weight_min=float(min(pair_weights.values())),
                 pair_weight_mean=float(np.mean(list(pair_weights.values()))))
        )

    # Posterior means of u and M per section
    artefact_mean = mean[n_total:].reshape(n_sections, n_params)  # type: ignore
    total_mean = mean[:n_total].reshape(n_sections, n_params)  # type: ignore

    # Calibration: inflate the sample spread by the median pair-misfit dispersion (never deflate)
    dispersion = 1.0
    if config.calibrate:
        ratios = []
        for (source, target), result in pairs.items():
            misfits = []
            for sample in total_samples:  # type: ignore
                delta = sample[target] - sample[source] - result.stacked_coefficients
                misfits.append(float(delta @ (result.information @ delta) - 2 * delta @ result.prior_gradient))
            ratios.append(max(np.mean(misfits), 0.0) / max(result.dof, 1e-9))
        dispersion = float(max(1.0, np.median(ratios)))
        artefact_samples = artefact_mean[None] + np.sqrt(dispersion) * (artefact_samples - artefact_mean[None])  # type: ignore

    return StackResult(
        lattice=lattice,
        z=z,
        artefact_fields=np.stack([_unstack_coefficients(section) for section in artefact_mean]),
        anatomy_fields=np.stack([_unstack_coefficients(section) for section in total_mean - artefact_mean]),
        artefact_samples=np.stack([[_unstack_coefficients(section) for section in sample] for sample in artefact_samples]),  # type: ignore
        pair_weights=pair_weights,
        artefact_precision=float(artefact_precision),
        anatomy_precision=anatomy_precision,
        history=history,
        dispersion=dispersion,
        artefact_scale=estimated_scale,
    )


def chain_alignment(pairs: dict, n_sections: int, anchor: int | None = None) -> np.ndarray:
    """
    Baseline: add up the fields of adjacent pairs towards an anchor section.

    Parameters
    ----------
    pairs : dict
        ``{(source, target): result}`` with source < target, containing all adjacent pairs.
    n_sections : int
        Number of sections.
    anchor : int, optional
        Index of the section that stays in place (default: the middle one).

    Returns
    -------
    (n_sections, n_control, 2) array
        Coefficients of the correction of every section, to be subtracted from its coordinates. The fields are added
        without composing them, which is accurate for small displacements.
    """
    anchor = n_sections // 2 if anchor is None else anchor
    n_control = next(iter(pairs.values())).posterior_lattice.n_control
    corrections = np.zeros((n_sections, n_control, 2))
    for k in range(anchor + 1, n_sections):
        corrections[k] = corrections[k - 1] + pairs[(k - 1, k)].posterior_coefficients
    for k in range(anchor - 1, -1, -1):
        corrections[k] = corrections[k + 1] - pairs[(k, k + 1)].posterior_coefficients
    return corrections
