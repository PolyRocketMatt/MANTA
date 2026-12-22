"""
Pairwise probabilistic registration of a source section onto a target section.

One displacement field (cubic B-spline FFD with a GMRF prior) generates the target from the source. It is fitted
with an annealed robust image likelihood on blurred multi-channel domain densities (stage A, preceded by a global
affine fit) and refined by a point likelihood with latent correspondences and outliers (stage B, variational EM,
accepted only if it passes a cross-scale check). The posterior is the Laplace approximation with the observed
information (Louis' identity), deflated by the spatial design effect of the residuals.

Notation (as in the method description)
    theta (P, 2)   displacements of the P control points          phi = x + B theta   warped source positions
    sigma          kernel width of the point likelihood            w                   outlier weight
    nu             domain label noise                              alpha               smoothness (bending) precision
    lam            per-stencil tear weights                        alpha0              ridge precision
"""
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from tqdm import tqdm

from ..backend import get_backend, Backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ._common import _alpha_from_scale, _occupied_area, _stack_theta, _channels
from ._estep import _estep_knn
from ._image import _auto_schedule, _image_stage, _rotation_search
from ._posterior import _design_effect, _observed_information
from .result import NonRigidAlignment


def _bending_matrices(lattice: Lattice):
    """Bending stencils D, their centres and the bending precision D^T D of a lattice."""
    stencils, centres = lattice.bending_stencils()
    return stencils, centres, (stencils.T @ stencils).tocsr()


def _n_neighbours(n_source: int, source_area: float, sigma: float, cfg: PairwiseConfig) -> int:
    """Number of candidate source cells per target cell: the expected count within 3 sigma, plus a margin."""
    return int(np.clip(np.ceil(n_source / source_area * np.pi * (3 * sigma) ** 2) + 4, cfg.k_min, cfg.k_max))


def align_non_rigid(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    R: np.ndarray | None = None,
    S: np.ndarray | None = None,
    pi: np.ndarray | None = None,
    memberships: np.ndarray | None =None,
    config: PairwiseConfig | None = None,
    lattice: Lattice | None = None,
    extent: float | None = None,
    spacing: float | None = None,
    transform=None,
    callback=None,
    backend: Backend | None = None,
    verbose: bool = True
) -> NonRigidAlignment:
    """
    Register source cells onto target cells (both after rigid alignment, same physical units).

    Parameters
    ----------
    source_coords, target_coords : (N_A, 2), (N_B, 2) cell positions.
    R, S        : (N_A, K), (N_B, K) soft domain posteriors of a shared domain model (optional).
    pi          : (K,) pooled domain frequencies.
    memberships : list of (K, K_l) merge matrices of the domain hierarchy, coarse to fine.
    config      : :class:`PairwiseConfig` (defaults if None).
    lattice     : initial (coarsest) lattice; pass the same lattice to all pairs of a stack.
    extent      : tissue extent used to scale the priors and the schedule (default: extent of the two slices).
    spacing     : cell spacing used by the schedule (default: median nearest-neighbour distance of the source);
                  pass a common value for all pairs of a stack so that all pairs use the same lattices.
    transform   : (A, t), optional transform from rigid alignment.
    callback    : optional f(stage, step, lattice, theta) called after every update (diagnostics).
    backend     : None, "numpy", "torch" or a :class:`manta.backend.Backend` (default: the global backend).

    Returns
    -------
    NonRigidAlignment
        ``transform()`` gives the aligned source positions; ``source_coords`` / ``target_coords`` are the inputs.
    """
    if config is not None and config.auto_deformation_scale:
        return _select_deformation_scale(source_coords, target_coords, R, S, pi, memberships, config,
                                         lattice=lattice, extent=extent, spacing=spacing, transform=transform,
                                         callback=callback, backend=backend, verbose=verbose)

    bk = get_backend(backend)
    cfg = config or PairwiseConfig()
    use_residual_prior = cfg.rotation_search if cfg.prior_on_residual is None else cfg.prior_on_residual

    # Inputs: coordinates, domain posteriors and the domain hierarchy
    source = np.asarray(source_coords, float)
    target = np.asarray(target_coords, float)
    n_source, n_target = len(source), len(target)
    source_posteriors, target_posteriors, domain_frequencies = R, S, pi
    if source_posteriors is None or not cfg.use_domains:
        source_posteriors, target_posteriors = np.ones((n_source, 1)), np.ones((n_target, 1))
        domain_frequencies, memberships = np.ones(1), None
    domain_frequencies = np.asarray(domain_frequencies, float)
    hierarchy = memberships if memberships is not None else [np.eye(source_posteriors.shape[1])]

    # Frame: extent, cell spacing, occupied areas, initial lattice and ridge precision
    all_points = np.concatenate([source, target], 0)
    lower, upper = all_points.min(0), all_points.max(0)
    extent = float(extent) if extent is not None else float((upper - lower).max())
    spacing = float(spacing) if spacing is not None else median_spacing(source)
    source_area = _occupied_area(source, median_spacing(source))
    target_area = _occupied_area(target, median_spacing(target))
    if lattice is None:
        lattice = Lattice.from_bounds(lower - 0.05 * extent, upper + 0.05 * extent, cfg.lattice_start * extent)
    lattice_history = [lattice]
    ridge = 1.0 / (cfg.magnitude_scale * extent) ** 2
    theta = np.zeros((lattice.P, 2))
    theta_reference = None  # global rotation / affine map on which the priors are centred
    if transform is not None:
        A, t = transform
        theta = lattice.nodes @ (np.asarray(A, float) - np.eye(2)).T + np.asarray(t, float)
        theta_reference = theta.copy()

    image_history = []
    affine_params = None

    def refine_to(level):
        nonlocal lattice, theta, theta_reference
        while len(lattice_history) - 1 < level:
            if lattice is None:
                raise ValueError("lattice can not be None")
            if theta_reference is not None:
                theta_reference = lattice.refine_theta(theta_reference)[1]
            lattice, theta = lattice.refine_theta(theta)
            lattice_history.append(lattice)

    # Annealing schedule: blur widths, lattice refinements and domain levels per stage-A level
    if cfg.schedule == "auto":
        sigmas, refinements, domain_levels = _auto_schedule(cfg, extent, spacing, lattice, len(hierarchy))
    else:
        sigmas = [max(fraction * extent, cfg.image_min_sigma * spacing) for fraction in cfg.image_sigmas]
        refinements, domain_levels = list(cfg.image_refinements), list(cfg.image_domain_levels)

    # Stage A: image likelihood (affine at the coarsest level, then B-spline), annealed over the blur widths
    image_energy = None
    for level, sigma in tqdm(enumerate(sigmas), total=len(sigmas), desc="Computing image likelihood", disable=not verbose):
        refine_to(refinements[level])
        merge = hierarchy[min(domain_levels[level], len(hierarchy) - 1)]
        source_channels, target_channels, channel_weights = _channels(
            source_posteriors @ merge, target_posteriors @ merge, domain_frequencies @ merge  # type: ignore
        )
        n_domain_channels = source_channels.shape[1] - (source_channels.shape[1] > 1)
        _, _, bending_precision = _bending_matrices(lattice)
        smoothness = _alpha_from_scale(lattice.P, extent, cfg.deformation_scale)
        prior_precision = (smoothness * bending_precision + ridge * sp.eye(lattice.P)).tocsr()

        # Optional exhaustive rotation search for large residual rotations (if not found by rigid)
        if level == 0 and cfg.rotation_search:
            theta, angle, _ = _rotation_search(source, target, source_channels, target_channels, channel_weights,
                                               sigma, lattice, theta, source_area, target_area, cfg, backend=bk)
            image_history.append(dict(level=-2, sigma=sigma, rotation_scan_angle=angle))
            if callback is not None:
                callback("rotation", 0, lattice, theta)

        if level == 0 and cfg.affine_stage:
            prior_center = theta.copy() if use_residual_prior else theta_reference
            theta, info = _image_stage(
                source, target, source_channels, target_channels, channel_weights, sigma, lattice, theta,
                prior_precision, prior_center, source_area, target_area, cfg, affine=True, overlap_mask=cfg.overlap_mask,
                backend=bk,
            )
            if use_residual_prior:
                theta_reference = theta.copy()

            affine_params = info["affine"]
            image_history.append(
                dict(level=-1, sigma=sigma, P=6, K=n_domain_channels, tau2=info["tau2"],
                     nfev=sum(entry["nfev"] for entry in info["history"]))  # type: ignore
            )
            if callback is not None:
                callback("affine", 0, lattice, theta)
            if cfg.affine_replaces_first_level and len(sigmas) > 1:
                continue

        theta, info = _image_stage(
            source, target, source_channels, target_channels, channel_weights, sigma, lattice, theta,
            prior_precision, theta_reference, source_area, target_area, cfg, overlap_mask=cfg.overlap_mask, backend=bk,
        )
        image_energy = info["energy"]
        image_history.append(
            dict(level=level, sigma=sigma, P=lattice.P, K=n_domain_channels, tau2=info["tau2"],
                 kappa=info["kappa"], mesh_shape=info["mesh_shape"],
                 nfev=sum(entry["nfev"] for entry in info["history"]))  # type: ignore
        )
        if callback is not None:
            callback("image", level, lattice, theta)

    # Stage B setup: final lattice, domain level, bending stencils and initial hyper-parameters
    refine_to(refinements[-1] + cfg.point_refinements)
    theta_stage_a, lattice_stage_a = theta.copy(), lattice
    merge = hierarchy[min(cfg.point_domain_level, len(hierarchy) - 1)]
    source_post_level = source_posteriors @ merge   # type: ignore
    target_post_level = target_posteriors @ merge   # type: ignore
    frequencies_level = domain_frequencies @ merge  # type: ignore
    stencils, stencil_centres, _ = _bending_matrices(lattice)
    tear_weights = np.ones(stencils.shape[0])  # type: ignore
    basis = lattice.basis(source)
    n_control = lattice.P
    smoothness_init = _alpha_from_scale(n_control, extent, cfg.deformation_scale)
    smoothness = smoothness_init
    smoothness_rate = cfg.alpha_prior_shape / smoothness_init          # Gamma prior rate of the smoothness
    noise_var = (cfg.point_sigma_start * spacing) ** 2
    noise_var_floor = (cfg.point_sigma_min * spacing) ** 2
    outlier_weight, label_noise = cfg.w_init, cfg.nu_init
    positional_var = np.zeros(n_source)                                # posterior variance of every warped cell
    point_history = []
    has_domains = source_post_level.shape[1] > 1
    n_iterations = cfg.point_max_iter if cfg.point_mode != "never" else 0

    # Stage B: point likelihood with latent correspondences (variational EM)
    for iteration in tqdm(range(n_iterations), desc="Optimising point likelihood", disable= not verbose):
        # E-step: responsibilities over the k nearest warped source cells and the outlier component
        sigma = np.sqrt(noise_var)
        warped_source = source + basis @ theta
        source_weights = np.exp(-positional_var / noise_var)
        n_neighbours = _n_neighbours(n_source, source_area, sigma, cfg)
        stats = bk.estep_knn(warped_source, source_weights, source_post_level, target_post_level, frequencies_level,
                             target, sigma, outlier_weight, label_noise, target_area, n_neighbours)
        matched_mass, matched_sum, matched_square_sum = stats["n"], stats["m"], stats["q"]
        total_matched = max(float(matched_mass.sum()), 1e-9)

        # M-step for theta: Gaussian linear system, with a fold guard that stiffens the prior if needed
        weighted_bending = (stencils.T @ sp.diags(tear_weights) @ stencils).tocsr()
        data_precision = (basis.T @ sp.diags(matched_mass) @ basis) / noise_var
        data_rhs = basis.T @ (matched_sum - matched_mass[:, None] * source) / noise_var
        if theta_reference is not None:
            data_rhs = data_rhs + smoothness * (weighted_bending @ theta_reference) + ridge * theta_reference
        for _ in range(8):
            system = (smoothness * weighted_bending + data_precision).toarray() + ridge * np.eye(n_control)
            factor = bk.cholesky(system)
            theta_new = bk.cho_solve(factor, data_rhs)
            jacobian_det = lattice.jacobian_det(source, theta_new)
            if jacobian_det.min() >= cfg.fold_threshold:
                break
            smoothness *= 2.0
        theta_cov = bk.cho_inverse(factor) # type: ignore
        positional_var = lattice.pointwise_variance(source, theta_cov)
        max_change = float(np.abs(basis @ (theta_new - theta)).max()) # type: ignore
        theta = theta_new # type: ignore
        warped_source = source + basis @ theta

        # M-step for the noise variance, outlier weight and label noise
        squared_error = float(
            (matched_square_sum - 2 * (warped_source * matched_sum).sum(1)
             + matched_mass * (warped_source ** 2).sum(1)).sum()
            + 2 * (matched_mass * positional_var).sum()
        )
        noise_var = max(squared_error / (2 * total_matched), noise_var_floor)
        prior_a, prior_b = cfg.w_prior
        if has_domains:
            outlier_weight = float(np.clip((stats["P0"].sum() + prior_a - 1) / (n_target + prior_a + prior_b - 2), 1e-3, 0.5))
        else:
            outlier_weight = cfg.w_init
        
        if cfg.learn_nu and has_domains:
            label_noise = float(np.clip(stats["nu_mass"] / total_matched, 0.02, 0.98))

        # Smoothness (Gamma posterior mean) and tear weights from the expected bending energy per stencil
        stencil_energy = (
            ((stencils @ theta) ** 2).sum(1)
            + 2 * np.asarray(stencils.multiply(stencils @ theta_cov).sum(1)).ravel()
        )
        if cfg.learn_alpha:
            smoothness = (cfg.alpha_prior_shape + n_control - 3) / (
                smoothness_rate + 0.5 * float((tear_weights * stencil_energy).sum())
            )
        if cfg.tears:
            tear_weights = (cfg.tears_dof + 2.0) / (cfg.tears_dof + smoothness * stencil_energy)

        point_history.append(
            dict(iter=iteration, sigma=float(np.sqrt(noise_var)), w=outlier_weight, nu=label_noise,
                 alpha=float(smoothness), change=max_change, loglik=stats["loglik"], gain=stats["gain"],
                 k=n_neighbours, min_detJ=float(jacobian_det.min())) # type: ignore
        )

        if callback is not None:
            callback("point", iteration, lattice, theta)
        if iteration >= 2 and max_change < cfg.point_tol * spacing:
            break

    # Cross-scale check: stage B must not degrade the finest image fit
    accepted = True
    if n_iterations > 0 and cfg.point_mode == "auto" and image_energy is not None:
        energy_stage_a = image_energy(source + lattice_stage_a.displacement(source, theta_stage_a))  # type: ignore
        energy_stage_b = image_energy(source + basis @ theta)  # type: ignore
        accepted = energy_stage_b <= (1.0 + cfg.point_gate_tol) * energy_stage_a
        if not accepted:
            theta = theta_stage_a
            lattice = lattice_stage_a
            basis = lattice.basis(source)
            if verbose:
                print(f"stage B rejected: image energy {energy_stage_b:.1f} > {energy_stage_a:.1f}")
        point_history.append(dict(gate_eA=float(energy_stage_a), gate_eB=float(energy_stage_b),
                                  accepted=bool(accepted)))

    # Laplace posterior: final responsibilities and the field on a lattice capped at max_posterior_points
    sigma = np.sqrt(noise_var)
    warped_source = source + basis @ theta
    n_neighbours = _n_neighbours(n_source, source_area, sigma, cfg)
    stats = bk.estep_knn(warped_source, np.ones(n_source), source_post_level, target_post_level, frequencies_level,
                         target, sigma, outlier_weight, label_noise, target_area, n_neighbours, return_pairs=True)
    capped = [lat for lat in lattice_history if lat.P <= cfg.max_posterior_points]
    posterior_lattice = capped[-1] if capped else lattice_history[0]
    if posterior_lattice is lattice:
        posterior_theta = theta.copy()
    else:
        posterior_basis = posterior_lattice.basis(source)
        gram = (posterior_basis.T @ posterior_basis).toarray() + 1e-8 * np.eye(posterior_lattice.P)
        posterior_theta = np.linalg.solve(gram, posterior_basis.T @ (basis @ theta))
    n_posterior_control = posterior_lattice.P

    # Observed information, deflated by the design effect and projected onto the PSD cone
    information = _observed_information(source, target, warped_source, posterior_lattice, stats["idx"], stats["P"], sigma)
    design_effect = (_design_effect(source, warped_source, stats["n"], stats["m"], posterior_lattice.h)
                     if cfg.deflate_information else 1.0)
    information = information / design_effect
    eigenvalues, eigenvectors = bk.eigh(information)
    clipped_fraction = float(-eigenvalues[eigenvalues < 0].sum() / max(np.abs(eigenvalues).sum(), 1e-300))
    information_psd = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T

    # Prior precision on the posterior lattice and the posterior covariance
    posterior_stencils, _, _ = _bending_matrices(posterior_lattice)
    posterior_tear_weights = (tear_weights if posterior_lattice is lattice
                              else np.ones(posterior_stencils.shape[0]))  # type: ignore
    component_precision = (
        smoothness * (posterior_stencils.T @ sp.diags(posterior_tear_weights) @ posterior_stencils).toarray()
        + ridge * np.eye(n_posterior_control)
    )
    zeros = np.zeros((n_posterior_control, n_posterior_control))
    prior_precision_full = np.block([[component_precision, zeros], [zeros, component_precision]])
    posterior_cov = bk.inv(information_psd + prior_precision_full)
    posterior_cov = 0.5 * (posterior_cov + posterior_cov.T)
    theta_hat = _stack_theta(posterior_theta)
    if theta_reference is not None:
        if posterior_lattice is lattice:
            reference_posterior = theta_reference
        else:
            posterior_basis = posterior_lattice.basis(source)
            gram = (posterior_basis.T @ posterior_basis).toarray() + 1e-8 * np.eye(posterior_lattice.P)
            reference_posterior = np.linalg.solve(gram, posterior_basis.T @ (lattice.basis(source) @ theta_reference))
        theta_hat_offset = theta_hat - _stack_theta(reference_posterior)
    else:
        theta_hat_offset = theta_hat

    total_matched = stats["n"].sum()

    result = NonRigidAlignment(
        lattice=lattice,
        theta=theta,
        post_lattice=posterior_lattice,
        post_theta=posterior_theta,
        Sigma=posterior_cov,
        info=information_psd,
        prior_grad=prior_precision_full @ theta_hat_offset,
        dof=float(np.trace(information_psd @ posterior_cov)),
        sigma2=float(noise_var),
        w=outlier_weight,
        nu=label_noise,
        alpha=float(smoothness),
        lam=tear_weights,
        stencil_centres=stencil_centres,

        source_coords=source,
        target_coords=target,
        
        n=stats["n"],
        m=stats["m"],
        outlier_prob=stats["P0"],
        entropy=stats["entropy"],
        support=stats["n"] / max(total_matched / n_source, 1e-12),
        disp_sd=np.zeros(n_source),
        score=stats["gain"],
        clipped_information=clipped_fraction,
        deff=design_effect,
        point_accepted=bool(accepted),
        affine=affine_params,  # type: ignore

        history_image=image_history,
        history_point=point_history,
    )
    
    result.disp_sd = result.displacement_sd(source)
    bk.clear_cache()
    return result


def _select_deformation_scale(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    R: np.ndarray | None = None,
    S: np.ndarray | None = None,
    pi: np.ndarray | None = None,
    memberships: np.ndarray | None =None,
    config: PairwiseConfig | None = None,
    lattice: Lattice | None = None,
    extent: float | None = None,
    spacing: float | None = None,
    transform=None,
    callback=None,
    backend: Backend | None = None,
    verbose: bool = True,
) -> NonRigidAlignment:
    """
    Choose ``deformation_scale`` among ``config.auto_deformation_scale`` by the held-out point log-likelihood.

    A random set of spatial blocks of the target (``auto_holdout`` of them, side ``auto_holdout_block`` x extent; or
    random cells when ``auto_holdout_block`` is None) is held out, every candidate is fitted on the rest and scored
    by the mean log-likelihood gain of the held-out cells; the best candidate is refitted on all cells.
    """
    if config is None:
        raise ValueError("config can not be None")

    target = np.asarray(target_coords, float)
    rng = np.random.default_rng(config.auto_seed)

    # Held-out target cells (spatial blocks avoid rewarding over-flexible fields)
    held_out = np.zeros(len(target), bool)
    if config.auto_holdout_block:
        block = config.auto_holdout_block * float((target.max(0) - target.min(0)).max())
        cells = np.floor((target - target.min(0)) / block).astype(int)
        keys = cells[:, 0] * 100003 + cells[:, 1]
        unique_keys = np.unique(keys)
        chosen = rng.choice(unique_keys, max(1, int(round(config.auto_holdout * len(unique_keys)))), replace=False)
        held_out = np.isin(keys, chosen)
    else:
        held_out[rng.choice(len(target), max(1, int(config.auto_holdout * len(target))), replace=False)] = True

    # Score every candidate on the held-out cells
    has_domains = R is not None and config.use_domains
    hierarchy = memberships if memberships is not None else ([np.eye(R.shape[1])] if has_domains else None) # type: ignore
    scores = {}
    for candidate in tqdm(config.auto_deformation_scale, desc="Selecting the deformation scale", disable=not verbose): # type: ignore
        cfg = replace(config, deformation_scale=float(candidate), auto_deformation_scale=None)
        result = align_non_rigid(source_coords, target[~held_out], R, S[~held_out] if has_domains else None, pi, # type: ignore
                               memberships, cfg, lattice=lattice, extent=extent, spacing=spacing,
                               transform=transform, backend=backend, verbose=False)
        if has_domains:
            merge = hierarchy[min(cfg.point_domain_level, len(hierarchy) - 1)]  # type: ignore
            source_level, target_level, frequencies = R @ merge, S[held_out] @ merge, np.asarray(pi) @ merge # type: ignore
        else:
            source_level = np.ones((len(result.source_coords), 1))
            target_level, frequencies = np.ones((int(held_out.sum()), 1)), np.ones(1)
        stats = _estep_knn(result.transform(), np.ones(len(result.source_coords)), source_level, target_level,
                           frequencies, target[held_out], float(np.sqrt(result.sigma2)), result.w, result.nu,
                           _occupied_area(target[~held_out]), 16)
        scores[float(candidate)] = float(stats["gain"])

    # Refit with the best candidate on all cells
    best = max(scores, key=scores.get) # type: ignore
    cfg = replace(config, deformation_scale=best, auto_deformation_scale=None)
    result = align_non_rigid(source_coords, target_coords, R, S, pi, memberships, cfg, lattice=lattice, extent=extent,
                             spacing=spacing, transform=transform, callback=callback, backend=backend, verbose=verbose)
    result.selection = dict(parameter="deformation_scale", scores=scores, chosen=best)
    return result