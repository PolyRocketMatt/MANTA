"""
Turn pairwise posteriors into a 3D reconstruction.

Every section k carries an unknown sectioning artefact u_k (a displacement field on the common lattice) and the
anatomy changes along z by M_k. A one-sided pairwise registration k -> l observes the difference

    d_kl  ~=  v_l - v_k,          v_k = u_k + M_k,

through the Laplace approximation of its data log-likelihood (information matrix I_e, linear term b_e). Priors:

    u_k   ~ N(0, (beta L2 + beta0 I)^-1)                 independent across sections ("white" in z)
    M     : second-order random walk along z per control point, precision eta_p (learned, ARD),
            plus weak spatial smoothness (gamma) and a weak ridge (eps_M)
    tau_e ~ Gamma(nu_p / 2, nu_p / 2)                     robust weight of pair e (clipped to <= 1)

Artefacts are inconsistent between neighbours, anatomy changes smoothly with z; the posterior separates the two
(a Wiener filter along z). All conditionals are Gaussian or Gamma; expectations needed by the hyper-parameter
updates are estimated with exact posterior samples obtained by perturb-and-MAP.

The unknowns are stacked as [v_1, ..., v_K, u_1, ..., u_K], each block holding the x-components of all control
points followed by the y-components (2P values).

Notation in the code
    beta                 artefact_precision          (bending precision of u)
    beta0                artefact_ridge              (magnitude precision of u)
    eta                  anatomy_precision           (per control point, along z)
    gamma                anatomy_spatial_precision   (bending precision of M)
    eps_M                anatomy_ridge
    tau                  pair_weights

Optional refinements (StackConfig toggles, all off by default)
    auto_scales   artefact scale estimated from the pair fields (method of moments) instead of artefact_scale
    calibrate     posterior samples inflated by the dispersion of the pair misfit (quasi-likelihood)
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
from ..registration._common import _alpha_from_scale, _unstack_theta


__all__ = ["assemble", "StackResult", "chain_alignment"]


@dataclass
class StackResult:
    """
    Result of :func:`assemble`.

    Holds the per-section artefact fields ``u`` (posterior mean), the anatomical fields ``M``, posterior samples
    ``u_samples``, robust pair weights ``tau`` and the learned precisions. Use :meth:`aligned`, :meth:`aligned_sd`
    and :meth:`xyz` to obtain corrected coordinates.
    """

    lattice: Lattice
    z: np.ndarray
    u: np.ndarray                    # (K, P, 2) posterior mean artefact fields
    M: np.ndarray                    # (K, P, 2) posterior mean anatomical fields
    u_samples: np.ndarray            # (S, K, P, 2) posterior samples of the artefact fields
    tau: dict                        # {(k, l): robust weight of the pair}
    beta: float                      # artefact bending precision
    eta: np.ndarray                  # (P,) anatomy precision along z per control point
    history: list = field(default_factory=list)
    dispersion: float = 1.0          # pair-misfit dispersion applied to u_samples (StackConfig.calibrate)
    artefact_scale_um: float | None = None   # data-driven artefact scale (StackConfig.auto_scales)

    def correction(self, k: int, points) -> np.ndarray:
        """Artefact displacement of section k at ``points``."""
        return self.lattice.displacement(points, self.u[k])

    def aligned(self, k: int, points) -> np.ndarray:
        """Aligned (artefact-free) 2D positions of the cells of section k."""
        points = np.asarray(points, float)
        return points - self.correction(k, points)

    def aligned_sd(self, k: int, points) -> np.ndarray:
        """Posterior sd (rms of the two components) of the aligned positions."""
        basis = self.lattice.basis(points)
        sample_displacements = np.stack([basis @ sample[k] for sample in self.u_samples])
        return np.sqrt(sample_displacements.var(0).mean(1))

    def xyz(self, k: int, points) -> np.ndarray:
        """Aligned 3D positions (x, y, z) of the cells of section k."""
        aligned = self.aligned(k, points)
        return np.c_[aligned, np.full(len(aligned), self.z[k])]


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


def coarsen_pairs(pairs: dict, max_points: int = 400) -> dict:
    """
    Express pair constraints on a coarser lattice (exact restriction; no re-registration needed).

    The stack precision grows with (number of sections) x (2 P) and its sparse factorisation super-linearly, so
    large stacks are assembled much faster on a coarser posterior lattice. Every lattice obtained by refinement
    contains its coarser parent exactly: a coarse field c is the fine field R c (R = knot insertion). Restricting
    the Gaussian pair constraint to that subspace gives, exactly,

        I_c = R^T I R,    b_c = R^T (I theta + g),

    with the mode theta_c (least-squares projection of theta) and g_c = b_c - I_c theta_c. The lattice is
    coarsened until it has at most ``max_points`` control points (or cannot be coarsened further).

    Parameters
    ----------
    pairs : dict {(k, l): PairResult or PairConstraint}
        All on the same posterior lattice (as required by :func:`assemble`).
    max_points : int
        Largest number of control points of the coarse lattice.

    Returns
    -------
    dict {(k, l): PairConstraint}
    """
    from .reconcile import PairConstraint

    fine = next(iter(pairs.values())).post_lattice
    refinement = sp.identity(fine.P, format="csr")
    coarse = fine
    while coarse.P > max_points and coarse.shape[0] % 2 == 1 and coarse.shape[1] % 2 == 1 and min(coarse.shape) > 7:
        parent = Lattice(coarse.origin.copy(), 2.0 * coarse.h, ((coarse.shape[0] + 1) // 2, (coarse.shape[1] + 1) // 2))
        refinement = refinement @ _refinement_matrix(parent)
        coarse = parent
    if coarse is fine:
        return pairs

    restriction = sp.block_diag([refinement, refinement]).tocsr()          # stacked (x, y) ordering
    gram = (refinement.T @ refinement).toarray()    # type: ignore
    coarsened = {}
    for pair, result in pairs.items():
        info, theta = np.asarray(result.info), result.theta_stacked
        info_coarse = np.asarray(restriction.T @ (restriction.T @ info).T)
        info_coarse = 0.5 * (info_coarse + info_coarse.T)
        linear = restriction.T @ (info @ theta + result.prior_grad)
        theta_coarse = np.concatenate([np.linalg.solve(gram, refinement.T @ component)
                                       for component in (theta[:fine.P], theta[fine.P:])])
        coarsened[pair] = PairConstraint(
            post_lattice=coarse, post_theta=_unstack_theta(theta_coarse), info=info_coarse,
            prior_grad=linear - info_coarse @ theta_coarse, dof=float(min(result.dof, 2 * coarse.P)),
            mode=getattr(result, "mode", "coarsened"),
            inverse_consistency_um=getattr(result, "inverse_consistency_um", float("nan")),
        )
    return coarsened


def _refinement_matrix(lattice: Lattice) -> sp.csr_matrix:
    """(P_fine, P) matrix of the exact knot insertion lattice -> lattice.refined()."""
    columns = []
    for start in range(0, lattice.P, 2):
        theta = np.zeros((lattice.P, 2))
        theta[start, 0] = 1.0
        if start + 1 < lattice.P:
            theta[start + 1, 1] = 1.0
        _, fine_theta = lattice.refine_theta(theta)
        columns.append(fine_theta[:, 0])
        if start + 1 < lattice.P:
            columns.append(fine_theta[:, 1])
    return sp.csr_matrix(np.stack(columns, 1))


def _cg_solver(system):
    """Solver function for the SPD stack precision using Jacobi-preconditioned conjugate gradients."""
    diagonal = system.diagonal()
    preconditioner = LinearOperator(system.shape, matvec=lambda x: x / diagonal) # type: ignore
    system = system.tocsr()

    def solve(rhs):
        try:
            solution, _ = cg(system, rhs, rtol=1e-10, maxiter=20000, M=preconditioner)
        except TypeError: # scipy < 1.12
            solution, _ = cg(system, rhs, tol=1e-10, maxiter=20000, M=preconditioner) # type: ignore
        return solution

    return solve


def _artefact_scale_from_pairs(slices_coords: list, pairs: dict, lattice: Lattice) -> float | None:
    """
    Method-of-moments artefact scale (um).

    For consecutive adjacent pairs, the second difference d_{k+1,k+2} - d_{k,k+1} ~= a_{k+2} - 2 a_{k+1} + a_k
    (plus smooth anatomy) has variance 6 sigma_a^2 per component for independent artefacts, so
    sigma_a ~= rms(second difference) / sqrt(6). The median over k is returned (None if fewer than 3 sections).
    """
    estimates = []
    n_sections = len(slices_coords)
    for k in range(n_sections - 2):
        if (k, k + 1) in pairs and (k + 1, k + 2) in pairs:
            basis = lattice.basis(slices_coords[k + 1])
            second_difference = basis @ (pairs[(k + 1, k + 2)].post_theta - pairs[(k, k + 1)].post_theta)
            estimates.append(float(np.sqrt((second_difference ** 2).sum(1).mean() / 2.0) / np.sqrt(6.0)))
    return float(np.median(estimates)) if estimates else None


def assemble_simple(
    slices_coords: list[np.ndarray],
    z: np.ndarray,
    pairs: dict,
    config: StackConfig | None = None,
    extent: float | None = None,
    verbose: bool = False
) -> StackResult:
    raise NotImplementedError("simple assembly is not yet supported")


def assemble(
    slices_coords: list[np.ndarray],
    z: np.ndarray,
    pairs: dict,
    config: StackConfig | None = None,
    extent: float | None = None,
    verbose: bool = False,
) -> StackResult:
    """
    Combine one-sided pairwise registrations into per-section artefact corrections.

    Parameters
    ----------
    slices_coords : list of (N_k, 2) arrays (rigid frame).
    z : (K,) section positions.
    pairs : dict {(k, l): NonRigidAlignment} with k < l, all on the same final lattice.
    config : :class:`StackConfig` (defaults if None).
    extent : tissue extent used to scale the priors (default: extent of all sections).
    verbose : print the hyper-parameters after every iteration.

    Returns
    -------
    StackResult
    """
    cfg = config or StackConfig()
    rng = np.random.default_rng(cfg.seed)
    z = np.asarray(z, float)
    n_sections = len(z)

    # Common lattice and sizes
    lattice = next(iter(pairs.values())).post_lattice
    n_control = lattice.P
    n_params = 2 * n_control                       # x- and y-components of one field
    n_total = n_sections * n_params                # all v (or all u) fields
    if extent is None:
        all_points = np.concatenate(slices_coords, 0)
        extent = float((all_points.max(0) - all_points.min(0)).max())

    # Spatial bending operators (per component and for both components)
    bending_stencils, _ = lattice.bending_stencils()
    bending_stencils = bending_stencils.tocsr()
    bending_precision = (bending_stencils.T @ bending_stencils).tocsr()
    bending_precision_xy = sp.block_diag([bending_precision, bending_precision]).tocsr()
    bending_stencils_xy = sp.block_diag([bending_stencils, bending_stencils]).tocsr()

    # Artefact scale: configured, or estimated from the pair fields (auto_scales)
    artefact_scale = cfg.artefact_scale
    artefact_scale_um = None
    if cfg.auto_scales:
        artefact_scale_um = _artefact_scale_from_pairs(slices_coords, pairs, lattice)
        if artefact_scale_um is not None:
            artefact_scale = artefact_scale_um / extent

    # Artefact prior: bending precision beta and ridge beta0
    artefact_precision_init = _alpha_from_scale(n_control, extent, artefact_scale)
    artefact_precision = artefact_precision_init
    ridge_scale = artefact_scale if cfg.ridge_scale is None or cfg.auto_scales else cfg.ridge_scale
    artefact_ridge_init = 1.0 / (ridge_scale * extent) ** 2
    artefact_ridge = artefact_ridge_init

    # Anatomy prior: second-order random walk along z (eta per control point), spatial smoothness and a ridge
    z_stencils, z_weights = _z_stencils(z)
    z_span = max(z.max() - z.min(), 1e-9)
    z_wavelength = z_span / 2.0
    anatomy_amplitude = cfg.anatomy_scale * extent
    anatomy_precision_init = max(n_sections - 2, 1) / (
        anatomy_amplitude ** 2 * (2 * np.pi / z_wavelength) ** 4 * z_span / 2.0
    )
    anatomy_precision = np.full(n_control, anatomy_precision_init)
    anatomy_spatial_precision = cfg.anatomy_spatial * artefact_precision_init
    anatomy_ridge = 1.0 / extent ** 2

    # Robust pair weights
    pair_weights = {pair: 1.0 for pair in pairs}

    # Square-root factors of the pair information matrices (I_e = F F^T), used to draw perturbations
    info_factors = {}
    for pair, result in pairs.items():
        eigenvalues, eigenvectors = np.linalg.eigh(result.info)
        info_factors[pair] = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))

    # Sparsified pair information matrices (entries below info_tol * max|diag| dropped)
    sparse_info = {}
    for pair, result in pairs.items():
        threshold = cfg.info_tol * np.abs(np.diag(result.info)).max()
        sparse_info[pair] = sp.coo_matrix(np.where(np.abs(result.info) > threshold, result.info, 0.0))

    history = []

    def build_system():
        """Posterior precision and right-hand side of the stacked unknowns [v; u]."""

        # Data term: every pair constrains v_l - v_k
        rows, cols, vals = [], [], []
        rhs = np.zeros(2 * n_total)
        for (k, l), result in pairs.items():
            info = sparse_info[(k, l)]
            linear_term = result.info @ result.theta_stacked + result.prior_grad
            for section_p, sign_p in ((k, -1.0), (l, 1.0)):
                rhs[section_p * n_params:(section_p + 1) * n_params] += pair_weights[(k, l)] * sign_p * linear_term
                for section_q, sign_q in ((k, -1.0), (l, 1.0)):
                    rows.append(info.row + section_p * n_params)
                    cols.append(info.col + section_q * n_params)
                    vals.append(pair_weights[(k, l)] * sign_p * sign_q * info.data)
        data_precision = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_total, n_total)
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
        return system, rhs

    def sample_perturbation():
        """Random right-hand side whose solution is an exact posterior sample (perturb-and-MAP)."""
        perturbation = np.zeros(2 * n_total)

        # Data term
        for (k, l), factor in info_factors.items():
            noise = np.sqrt(pair_weights[(k, l)]) * (factor @ rng.standard_normal(factor.shape[1]))
            perturbation[l * n_params:(l + 1) * n_params] += noise
            perturbation[k * n_params:(k + 1) * n_params] -= noise

        # Prior on u
        artefact_noise = np.concatenate(
            [np.sqrt(artefact_precision) * (bending_stencils_xy.T @ rng.standard_normal(bending_stencils_xy.shape[0])) # type: ignore
             for _ in range(n_sections)]
        )
        artefact_noise += np.sqrt(artefact_ridge) * rng.standard_normal(n_total)

        # Prior on M = v - u
        z_factor = sp.kron(
            sp.csr_matrix(np.diag(np.sqrt(z_weights)) @ z_stencils),
            sp.diags(np.sqrt(np.r_[anatomy_precision, anatomy_precision])),
        )
        anatomy_noise = (z_factor.T @ rng.standard_normal(z_factor.shape[0]) # type: ignore
                         if z_factor.shape[0] else np.zeros(n_total))        # type: ignore
        anatomy_noise = anatomy_noise + np.concatenate(
            [np.sqrt(anatomy_spatial_precision)
             * (bending_stencils_xy.T @ rng.standard_normal(bending_stencils_xy.shape[0]))  # type: ignore
             for _ in range(n_sections)]
        )
        anatomy_noise = anatomy_noise + np.sqrt(anatomy_ridge) * rng.standard_normal(n_total)

        perturbation[:n_total] += anatomy_noise
        perturbation[n_total:] += artefact_noise - anatomy_noise
        return perturbation

    for iteration in tqdm(range(cfg.n_iter), desc="Stacking", disable=not verbose):
        # Posterior mean and samples
        system, rhs = build_system()
        if cfg.solver == "cg":
            solve = _cg_solver(system)
        else:
            solve = splu(system).solve
        mean = solve(rhs)
        samples = np.stack([solve(rhs + sample_perturbation()) for _ in range(cfg.n_samples)])
        total_samples = samples[:, :n_total].reshape(-1, n_sections, n_params)       # v
        artefact_samples = samples[:, n_total:].reshape(-1, n_sections, n_params)    # u
        anatomy_samples = total_samples - artefact_samples                           # M

        # Hyper-parameters (Gamma posterior means from the sampled expectations)
        if cfg.learn:
            expected_artefact_energy = np.mean(
                [sum(float(sample[k] @ (bending_precision_xy @ sample[k])) for k in range(n_sections))
                 for sample in artefact_samples]
            )
            artefact_precision = (1.0 + n_sections * (n_params - 6) / 2.0) / (
                1.0 / artefact_precision_init + 0.5 * expected_artefact_energy
            )
            if cfg.learn_ridge:
                expected_artefact_norm = np.mean([float((sample ** 2).sum()) for sample in artefact_samples])
                artefact_ridge = (1.0 + n_sections * n_params / 2.0) / (
                    1.0 / artefact_ridge_init + 0.5 * expected_artefact_norm
                )
            if len(z_weights):
                second_differences = np.einsum("rk,skn->srn", z_stencils, anatomy_samples)   # (S, R, n)
                expected_anatomy_energy = (z_weights[None, :, None] * second_differences ** 2).sum(1).mean(0)
                expected_anatomy_energy = expected_anatomy_energy[:n_control] + expected_anatomy_energy[n_control:]
                anatomy_precision = (1.0 + (n_sections - 2)) / (
                    1.0 / anatomy_precision_init + 0.5 * expected_anatomy_energy
                )

        # Robust pair weights from the expected misfit of every pair
        if cfg.robust:
            for (k, l), result in pairs.items():
                pair_mode = result.theta_stacked
                misfits = []
                for s in range(len(total_samples)):
                    delta = total_samples[s, l] - total_samples[s, k] - pair_mode
                    misfits.append(float(delta @ (result.info @ delta) - 2 * delta @ result.prior_grad))
                expected_misfit = max(np.mean(misfits), 0.0)
                pair_weights[(k, l)] = float(
                    np.clip((cfg.pair_dof + result.dof) / (cfg.pair_dof + expected_misfit), 1e-3, 1.0)
                )

        history.append(
            dict(iter=iteration, beta=float(artefact_precision), beta0=float(artefact_ridge),
                 eta_mean=float(np.mean(anatomy_precision)), tau_min=float(min(pair_weights.values())),
                 tau_mean=float(np.mean(list(pair_weights.values()))))
        )

    # Posterior means of u and M per section
    artefact_mean = mean[n_total:].reshape(n_sections, n_params) # type: ignore
    total_mean = mean[:n_total].reshape(n_sections, n_params) # type: ignore

    # Calibration: inflate the sample spread by the median pair-misfit dispersion (never deflate)
    dispersion = 1.0
    if cfg.calibrate:
        ratios = []
        for (k, l), result in pairs.items():
            misfits = []
            for s in range(len(total_samples)): # type: ignore
                delta = total_samples[s, l] - total_samples[s, k] - result.theta_stacked # type: ignore
                misfits.append(float(delta @ (result.info @ delta) - 2 * delta @ result.prior_grad))
            ratios.append(max(np.mean(misfits), 0.0) / max(result.dof, 1e-9))
        dispersion = float(max(1.0, np.median(ratios)))
        artefact_samples = artefact_mean[None] + np.sqrt(dispersion) * (artefact_samples - artefact_mean[None]) # type: ignore

    return StackResult(
        lattice=lattice,
        z=z,
        u=np.stack([_unstack_theta(x) for x in artefact_mean]),
        M=np.stack([_unstack_theta(x) for x in total_mean - artefact_mean]),
        u_samples=np.stack([[_unstack_theta(x) for x in sample] for sample in artefact_samples]), # type: ignore
        tau=pair_weights,
        beta=float(artefact_precision),
        eta=anatomy_precision,
        history=history,
        dispersion=dispersion,
        artefact_scale_um=artefact_scale_um,
    )


def chain_alignment(pairs: dict, K: int, anchor: int | None = None) -> np.ndarray:
    """
    Baseline: compose adjacent pair fields towards an anchor section (linearised).

    Returns (K, P, 2) corrections c_k such that aligned = x - B(x) c_k.
    """
    anchor = K // 2 if anchor is None else anchor
    n_control = next(iter(pairs.values())).post_lattice.P
    corrections = np.zeros((K, n_control, 2))
    for k in range(anchor + 1, K):
        corrections[k] = corrections[k - 1] + pairs[(k - 1, k)].post_theta
    for k in range(anchor - 1, -1, -1):
        corrections[k] = corrections[k + 1] - pairs[(k, k + 1)].post_theta
    return corrections