"""
Non-rigid probabilistic registration of a source section onto a target section.

One displacement field (cubic B-spline lattice with a smoothness prior) generates the target from the source. It is
fitted in two stages. The image stage maximises an annealed, robust image likelihood of blurred multi-channel domain
densities, after a global affine fit. The point stage refines the field with a point likelihood with latent
correspondences and outliers (variational EM); its result is kept only if it does not degrade the image fit. The
posterior is the Laplace approximation with the observed information (Louis' identity), divided by the spatial design
effect of the residuals.

Symbols of the method and their names in the code
    theta    coefficients     (n_control, 2) displacements of the control points
    phi      warped_source    x + B theta, warped source positions (B = ``basis``, x = source positions)
    sigma^2  kernel_variance  variance of the Gaussian kernel of the point likelihood
    w        outlier_weight   weight of the outlier component
    nu       label_noise      probability that a domain label carries no information
    alpha    smoothness       precision of the smoothness (bending) prior
    lambda   tear_weights     weight of every bending stencil
    alpha_0  ridge            precision of the ridge prior
"""
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from tqdm import tqdm

from ..backend import get_backend, Backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ._common import _smoothness_from_scale, _occupied_area, _stack_coefficients, _channels
from ._estep import _estep_knn
from ._image import _auto_schedule, _image_stage, _rotation_search
from ._posterior import _design_effect, _observed_information
from .result import NonRigidAlignment


def _bending_matrices(lattice: Lattice):
    """Bending stencils D, their centres and the bending precision D^T D of a lattice."""
    stencils, centres = lattice.bending_stencils()
    return stencils, centres, (stencils.T @ stencils).tocsr()


def _n_neighbours(n_source: int, source_area: float, sigma: float, config: PairwiseConfig) -> int:
    """Number of candidate source cells per target cell: the expected count within 3 sigma, plus a margin."""
    return int(np.clip(np.ceil(n_source / source_area * np.pi * (3 * sigma) ** 2) + 4, config.min_neighbours,
                       config.max_neighbours))


def align_non_rigid(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_posteriors: np.ndarray | None = None,
    target_posteriors: np.ndarray | None = None,
    domain_frequencies: np.ndarray | None = None,
    memberships: list[np.ndarray] | None = None,
    config: PairwiseConfig | None = None,
    lattice: Lattice | None = None,
    extent: float | None = None,
    spacing: float | None = None,
    transform=None,
    callback=None,
    backend: str | Backend | None = None,
    verbose: bool = True
) -> NonRigidAlignment:
    """
    Register a source section onto a target section with a smooth displacement field.

    Parameters
    ----------
    source_coords, target_coords : (n_source, 2), (n_target, 2) arrays
        Cell positions in the same units, usually after :func:`manta.align_rigid`.
    source_posteriors, target_posteriors : (n_source, n_domains), (n_target, n_domains) arrays, optional
        Soft domain posteriors of a :class:`manta.DomainModel` shared by both sections. Without them only the
        positions of the cells are matched.
    domain_frequencies : (n_domains,) array, optional
        Pooled domain frequencies; required together with the posteriors.
    memberships : list of (n_domains, n_level_domains) arrays, optional
        Matrices that merge the domains into those of every level of the hierarchy, coarse to fine. ``None`` uses the
        domains as they are.
    config : PairwiseConfig, optional
        Settings of the registration.
    lattice : Lattice, optional
        Initial (coarsest) lattice; ``None`` covers the two sections. Pass the same lattice for all pairs of a stack.
    extent : float, optional
        Tissue extent that scales the priors and the schedule, in coordinate units; ``None`` takes the larger side of
        the common bounding box.
    spacing : float, optional
        Cell spacing used by the schedule, in coordinate units; ``None`` takes the median nearest-neighbour distance
        of the source. Pass the same value for all pairs of a stack, so that they use the same lattices.
    transform : tuple of a (2, 2) and a (2,) array, optional
        Linear part and translation of a map x -> linear @ x + translation at which the fit starts and on which the
        priors are centred.
    callback : callable, optional
        Function ``callback(stage, step, lattice, coefficients)`` called after every update. ``stage`` is
        ``"rotation"``, ``"affine"``, ``"image"`` or ``"point"``; ``step`` is the level or iteration.
    backend : str or Backend, optional
        Compute backend (see :func:`manta.get_backend`); ``None`` takes the global default.
    verbose : bool
        Show progress bars and report when the point stage is rejected.

    Returns
    -------
    NonRigidAlignment
        ``transform()`` gives the aligned source positions.

    Notes
    -----
    If ``config.auto_deformation_scale`` lists candidates, the registration is run once for each of them without a
    part of the target cells. The candidate with the highest likelihood of the held-out cells is then used for the
    registration of all cells, and the comparison is stored in ``selection``.

    Examples
    --------
    >>> result = manta.align_non_rigid(rigid.source_transformed, target_coords)
    >>> aligned = result.transform()
    """
    if config is not None and config.auto_deformation_scale:
        return _select_deformation_scale(source_coords, target_coords, source_posteriors, target_posteriors,
                                         domain_frequencies, memberships, config, lattice=lattice, extent=extent,
                                         spacing=spacing, transform=transform, callback=callback, backend=backend,
                                         verbose=verbose)

    backend = get_backend(backend)
    config = config or PairwiseConfig()
    use_residual_prior = config.rotation_search if config.prior_on_residual is None else config.prior_on_residual

    # Inputs: coordinates, domain posteriors and the domain hierarchy
    source = np.asarray(source_coords, float)
    target = np.asarray(target_coords, float)
    n_source, n_target = len(source), len(target)
    if source_posteriors is None or not config.use_domains:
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
        lattice = Lattice.from_bounds(lower - 0.05 * extent, upper + 0.05 * extent, config.lattice_start * extent)
    lattice_history = [lattice]
    ridge = 1.0 / (config.magnitude_scale * extent) ** 2
    coefficients = np.zeros((lattice.n_control, 2))
    reference_coefficients = None  # global rotation / affine map on which the priors are centred
    if transform is not None:
        linear, translation = transform
        coefficients = lattice.nodes @ (np.asarray(linear, float) - np.eye(2)).T + np.asarray(translation, float)
        reference_coefficients = coefficients.copy()

    image_history = []
    affine_parameters = None

    def refine_to(level):
        """Halve the lattice spacing until ``level`` refinements of the initial lattice are reached."""
        nonlocal lattice, coefficients, reference_coefficients
        while len(lattice_history) - 1 < level:
            if reference_coefficients is not None:
                reference_coefficients = lattice.refine_coefficients(reference_coefficients)[1]
            lattice, coefficients = lattice.refine_coefficients(coefficients)
            lattice_history.append(lattice)

    # Annealing schedule: blur widths, lattice refinements and domain levels per level of the image stage
    if config.schedule == "auto":
        sigmas, refinements, domain_levels = _auto_schedule(config, extent, spacing, lattice, len(hierarchy))
    else:
        sigmas = [max(fraction * extent, config.image_min_sigma * spacing) for fraction in config.image_sigmas]
        refinements, domain_levels = list(config.image_refinements), list(config.image_domain_levels)

    # Image stage (affine at the coarsest level, then B-spline), annealed over the blur widths
    image_energy = None
    for level, sigma in tqdm(enumerate(sigmas), total=len(sigmas), desc="Computing image likelihood",
                             disable=not verbose):
        refine_to(refinements[level])
        merge = hierarchy[min(domain_levels[level], len(hierarchy) - 1)]
        source_channels, target_channels, channel_weights = _channels(
            source_posteriors @ merge, target_posteriors @ merge, domain_frequencies @ merge
        )
        n_domain_channels = source_channels.shape[1] - (source_channels.shape[1] > 1)
        _, _, bending_precision = _bending_matrices(lattice)
        smoothness = _smoothness_from_scale(lattice.n_control, extent, config.deformation_scale)
        prior_precision = (smoothness * bending_precision + ridge * sp.eye(lattice.n_control)).tocsr()

        # Optional exhaustive rotation search for large residual rotations (not found by the rigid alignment)
        if level == 0 and config.rotation_search:
            coefficients, angle, _ = _rotation_search(
                source, target, source_channels, target_channels, channel_weights, sigma, lattice, coefficients,
                source_area, target_area, config, backend=backend,
            )
            image_history.append(dict(level=-2, sigma=sigma, rotation_scan_angle=angle))
            if callback is not None:
                callback("rotation", 0, lattice, coefficients)

        if level == 0 and config.affine_stage:
            prior_centre = coefficients.copy() if use_residual_prior else reference_coefficients
            coefficients, info = _image_stage(
                source, target, source_channels, target_channels, channel_weights, sigma, lattice, coefficients,
                prior_precision, prior_centre, source_area, target_area, config, affine=True,
                overlap_mask=config.overlap_mask, backend=backend,
            )
            if use_residual_prior:
                reference_coefficients = coefficients.copy()

            affine_parameters = info["affine_parameters"]
            image_history.append(
                dict(level=-1, sigma=sigma, n_parameters=6, n_domains=n_domain_channels,
                     noise_variance=info["noise_variance"],
                     n_evaluations=sum(entry["n_evaluations"] for entry in info["history"]))
            )
            if callback is not None:
                callback("affine", 0, lattice, coefficients)
            if config.affine_replaces_first_level and len(sigmas) > 1:
                continue

        coefficients, info = _image_stage(
            source, target, source_channels, target_channels, channel_weights, sigma, lattice, coefficients,
            prior_precision, reference_coefficients, source_area, target_area, config,
            overlap_mask=config.overlap_mask, backend=backend,
        )
        image_energy = info["energy"]
        image_history.append(
            dict(level=level, sigma=sigma, n_parameters=2 * lattice.n_control, n_domains=n_domain_channels,
                 noise_variance=info["noise_variance"], pixels_per_noise_sample=info["pixels_per_noise_sample"],
                 mesh_shape=info["mesh_shape"],
                 n_evaluations=sum(entry["n_evaluations"] for entry in info["history"]))
        )
        if callback is not None:
            callback("image", level, lattice, coefficients)

    # Point stage, setup: final lattice, domain level, bending stencils and initial hyper-parameters
    refine_to(refinements[-1] + config.point_refinements)
    image_stage_coefficients, image_stage_lattice = coefficients.copy(), lattice
    merge = hierarchy[min(config.point_domain_level, len(hierarchy) - 1)]
    source_level_posteriors = source_posteriors @ merge
    target_level_posteriors = target_posteriors @ merge
    level_frequencies = domain_frequencies @ merge
    stencils, stencil_centres, _ = _bending_matrices(lattice)
    tear_weights = np.ones(stencils.shape[0])
    basis = lattice.basis(source)
    n_control = lattice.n_control
    initial_smoothness = _smoothness_from_scale(n_control, extent, config.deformation_scale)
    smoothness = initial_smoothness
    smoothness_rate = config.smoothness_prior_shape / initial_smoothness      # rate of the Gamma prior
    kernel_variance = (config.point_sigma_start * spacing) ** 2
    kernel_variance_floor = (config.point_sigma_min * spacing) ** 2
    outlier_weight, label_noise = config.outlier_weight_init, config.label_noise_init
    positional_variance = np.zeros(n_source)            # posterior variance of every warped cell
    point_history = []
    has_domains = source_level_posteriors.shape[1] > 1
    n_iterations = config.point_max_iter if config.point_mode != "never" else 0

    # Point stage: likelihood with latent correspondences (variational EM)
    for iteration in tqdm(range(n_iterations), desc="Optimising point likelihood", disable=not verbose):
        # E-step: responsibilities over the nearest warped source cells and the outlier component
        sigma = np.sqrt(kernel_variance)
        warped_source = source + basis @ coefficients
        source_weights = np.exp(-positional_variance / kernel_variance)
        n_neighbours = _n_neighbours(n_source, source_area, sigma, config)
        statistics = backend.estep_knn(warped_source, source_weights, source_level_posteriors, target_level_posteriors,
                                       level_frequencies, target, sigma, outlier_weight, label_noise, target_area,
                                       n_neighbours)
        matched_mass, matched_sum = statistics["matched_mass"], statistics["matched_sum"]
        matched_square_sum = statistics["matched_square_sum"]
        total_matched = max(float(matched_mass.sum()), 1e-9)

        # M-step for the coefficients: Gaussian linear system, with a fold guard that stiffens the prior if needed
        weighted_bending = (stencils.T @ sp.diags(tear_weights) @ stencils).tocsr()
        data_precision = (basis.T @ sp.diags(matched_mass) @ basis) / kernel_variance
        right_hand_side = basis.T @ (matched_sum - matched_mass[:, None] * source) / kernel_variance
        if reference_coefficients is not None:
            right_hand_side = (right_hand_side + smoothness * (weighted_bending @ reference_coefficients)
                               + ridge * reference_coefficients)
        for _ in range(8):
            system = (smoothness * weighted_bending + data_precision).toarray() + ridge * np.eye(n_control)
            factor = backend.cholesky(system)
            new_coefficients = backend.cho_solve(factor, right_hand_side)
            jacobian_det = lattice.jacobian_det(source, new_coefficients)
            if jacobian_det.min() >= config.fold_threshold:
                break
            smoothness *= 2.0
        coefficient_covariance = backend.cho_inverse(factor)
        positional_variance = lattice.pointwise_variance(source, coefficient_covariance)
        max_change = float(np.abs(basis @ (new_coefficients - coefficients)).max())
        coefficients = new_coefficients
        warped_source = source + basis @ coefficients

        # M-step for the kernel variance, outlier weight and label noise
        squared_error = float(
            (matched_square_sum - 2 * (warped_source * matched_sum).sum(1)
             + matched_mass * (warped_source ** 2).sum(1)).sum()
            + 2 * (matched_mass * positional_variance).sum()
        )
        kernel_variance = max(squared_error / (2 * total_matched), kernel_variance_floor)
        prior_a, prior_b = config.outlier_weight_prior
        if has_domains:
            n_outliers = statistics["outlier_probability"].sum()
            outlier_weight = float(np.clip((n_outliers + prior_a - 1) / (n_target + prior_a + prior_b - 2), 1e-3, 0.5))
        else:
            outlier_weight = config.outlier_weight_init

        if config.learn_label_noise and has_domains:
            label_noise = float(np.clip(statistics["label_noise_mass"] / total_matched, 0.02, 0.98))

        # Smoothness (Gamma posterior mean) and tear weights from the expected bending energy per stencil
        stencil_energy = (
            ((stencils @ coefficients) ** 2).sum(1)
            + 2 * np.asarray(stencils.multiply(stencils @ coefficient_covariance).sum(1)).ravel()
        )
        if config.learn_smoothness:
            smoothness = (config.smoothness_prior_shape + n_control - 3) / (
                smoothness_rate + 0.5 * float((tear_weights * stencil_energy).sum())
            )
        if config.tears:
            tear_weights = (config.tears_dof + 2.0) / (config.tears_dof + smoothness * stencil_energy)

        point_history.append(
            dict(iteration=iteration, sigma=float(np.sqrt(kernel_variance)), outlier_weight=outlier_weight,
                 label_noise=label_noise, smoothness=float(smoothness), max_change=max_change,
                 log_likelihood=statistics["log_likelihood"], gain=statistics["gain"], n_neighbours=n_neighbours,
                 min_jacobian=float(jacobian_det.min()))
        )

        if callback is not None:
            callback("point", iteration, lattice, coefficients)
        if iteration >= 2 and max_change < config.point_tolerance * spacing:
            break

    # The point stage must not degrade the finest image fit
    accepted = True
    if n_iterations > 0 and config.point_mode == "auto" and image_energy is not None:
        energy_image_stage = image_energy(source + image_stage_lattice.displacement(source, image_stage_coefficients))
        energy_point_stage = image_energy(source + basis @ coefficients)
        accepted = energy_point_stage <= (1.0 + config.point_gate_tolerance) * energy_image_stage
        if not accepted:
            coefficients = image_stage_coefficients
            lattice = image_stage_lattice
            basis = lattice.basis(source)
            if verbose:
                print(f"point stage rejected: image energy {energy_point_stage:.1f} > {energy_image_stage:.1f}")
        point_history.append(dict(energy_image_stage=float(energy_image_stage),
                                  energy_point_stage=float(energy_point_stage), accepted=bool(accepted)))

    # Laplace posterior: final responsibilities and the field on a lattice of at most max_posterior_points
    sigma = np.sqrt(kernel_variance)
    warped_source = source + basis @ coefficients
    n_neighbours = _n_neighbours(n_source, source_area, sigma, config)
    statistics = backend.estep_knn(warped_source, np.ones(n_source), source_level_posteriors, target_level_posteriors,
                                   level_frequencies, target, sigma, outlier_weight, label_noise, target_area,
                                   n_neighbours, return_pairs=True)
    small_lattices = [candidate for candidate in lattice_history if candidate.n_control <= config.max_posterior_points]
    posterior_lattice = small_lattices[-1] if small_lattices else lattice_history[0]
    if posterior_lattice is lattice:
        posterior_coefficients = coefficients.copy()
    else:
        posterior_basis = posterior_lattice.basis(source)
        gram = (posterior_basis.T @ posterior_basis).toarray() + 1e-8 * np.eye(posterior_lattice.n_control)
        posterior_coefficients = np.linalg.solve(gram, posterior_basis.T @ (basis @ coefficients))
    n_posterior = posterior_lattice.n_control

    # Observed information, deflated by the design effect and projected onto the PSD cone
    information = _observed_information(source, target, warped_source, posterior_lattice, statistics["neighbours"],
                                        statistics["responsibilities"], sigma)
    design_effect = (_design_effect(source, warped_source, statistics["matched_mass"], statistics["matched_sum"],
                                    posterior_lattice.spacing)
                     if config.deflate_information else 1.0)
    information = information / design_effect
    eigenvalues, eigenvectors = backend.eigh(information)
    clipped_fraction = float(-eigenvalues[eigenvalues < 0].sum() / max(np.abs(eigenvalues).sum(), 1e-300))
    information_psd = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T

    # Prior precision on the posterior lattice and the posterior covariance
    posterior_stencils, _, _ = _bending_matrices(posterior_lattice)
    posterior_tear_weights = (tear_weights if posterior_lattice is lattice
                              else np.ones(posterior_stencils.shape[0]))
    component_precision = (
        smoothness * (posterior_stencils.T @ sp.diags(posterior_tear_weights) @ posterior_stencils).toarray()
        + ridge * np.eye(n_posterior)
    )
    zeros = np.zeros((n_posterior, n_posterior))
    joint_prior_precision = np.block([[component_precision, zeros], [zeros, component_precision]])
    posterior_covariance = backend.inv(information_psd + joint_prior_precision)
    posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
    stacked_mode = _stack_coefficients(posterior_coefficients)
    if reference_coefficients is not None:
        if posterior_lattice is lattice:
            posterior_reference = reference_coefficients
        else:
            posterior_basis = posterior_lattice.basis(source)
            gram = (posterior_basis.T @ posterior_basis).toarray() + 1e-8 * np.eye(posterior_lattice.n_control)
            posterior_reference = np.linalg.solve(
                gram, posterior_basis.T @ (lattice.basis(source) @ reference_coefficients)
            )
        mode_offset = stacked_mode - _stack_coefficients(posterior_reference)
    else:
        mode_offset = stacked_mode

    total_matched = statistics["matched_mass"].sum()
    result = NonRigidAlignment(
        lattice=lattice,
        coefficients=coefficients,
        posterior_lattice=posterior_lattice,
        posterior_coefficients=posterior_coefficients,
        posterior_covariance=posterior_covariance,
        information=information_psd,
        prior_gradient=joint_prior_precision @ mode_offset,
        dof=float(np.trace(information_psd @ posterior_covariance)),
        kernel_variance=float(kernel_variance),
        outlier_weight=outlier_weight,
        label_noise=label_noise,
        smoothness=float(smoothness),
        tear_weights=tear_weights,
        stencil_centres=stencil_centres,

        source_coords=source,
        target_coords=target,

        matched_mass=statistics["matched_mass"],
        matched_sum=statistics["matched_sum"],
        outlier_probability=statistics["outlier_probability"],
        entropy=statistics["entropy"],
        support=statistics["matched_mass"] / max(total_matched / n_source, 1e-12),
        cell_displacement_sd=np.zeros(n_source),        # set below from the posterior
        score=statistics["gain"],
        clipped_fraction=clipped_fraction,
        design_effect=design_effect,
        point_accepted=bool(accepted),
        affine_parameters=affine_parameters,

        image_history=image_history,
        point_history=point_history,
    )

    result.cell_displacement_sd = result.displacement_sd(source)
    backend.clear_cache()
    return result


def _select_deformation_scale(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_posteriors: np.ndarray | None,
    target_posteriors: np.ndarray | None,
    domain_frequencies: np.ndarray | None,
    memberships: list[np.ndarray] | None,
    config: PairwiseConfig,
    lattice: Lattice | None,
    extent: float | None,
    spacing: float | None,
    transform,
    callback,
    backend: str | Backend | None,
    verbose: bool,
) -> NonRigidAlignment:
    """
    Register with the candidate of ``config.auto_deformation_scale`` that has the highest held-out log-likelihood.

    A random set of spatial blocks of the target (``auto_holdout`` of them, side ``auto_holdout_block`` x extent; or
    random cells when ``auto_holdout_block`` is None) is held out, every candidate is fitted on the rest and scored
    by the mean log-likelihood gain of the held-out cells; the best candidate is refitted on all cells.
    """
    target = np.asarray(target_coords, float)
    rng = np.random.default_rng(config.auto_seed)

    # Held-out target cells (spatial blocks avoid rewarding over-flexible fields)
    held_out = np.zeros(len(target), bool)
    if config.auto_holdout_block:
        block_size = config.auto_holdout_block * float((target.max(0) - target.min(0)).max())
        block_position = np.floor((target - target.min(0)) / block_size).astype(int)
        block_index = block_position[:, 0] * 100003 + block_position[:, 1]
        occupied_blocks = np.unique(block_index)
        n_held_out = max(1, int(round(config.auto_holdout * len(occupied_blocks))))
        held_out_blocks = rng.choice(occupied_blocks, n_held_out, replace=False)
        held_out = np.isin(block_index, held_out_blocks)
    else:
        held_out[rng.choice(len(target), max(1, int(config.auto_holdout * len(target))), replace=False)] = True

    # Score every candidate on the held-out cells
    has_domains = source_posteriors is not None and config.use_domains
    hierarchy = memberships
    if hierarchy is None and has_domains:
        hierarchy = [np.eye(source_posteriors.shape[1])]
    scores = {}
    for scale in tqdm(config.auto_deformation_scale, desc="Selecting the deformation scale", disable=not verbose):
        candidate_config = replace(config, deformation_scale=float(scale), auto_deformation_scale=None)
        result = align_non_rigid(source_coords, target[~held_out], source_posteriors,
                                 target_posteriors[~held_out] if has_domains else None, domain_frequencies,
                                 memberships, candidate_config, lattice=lattice, extent=extent, spacing=spacing,
                                 transform=transform, backend=backend, verbose=False)
        if has_domains:
            merge = hierarchy[min(config.point_domain_level, len(hierarchy) - 1)]
            source_level_posteriors = source_posteriors @ merge
            target_level_posteriors = target_posteriors[held_out] @ merge
            level_frequencies = np.asarray(domain_frequencies) @ merge
        else:
            source_level_posteriors = np.ones((len(result.source_coords), 1))
            target_level_posteriors, level_frequencies = np.ones((int(held_out.sum()), 1)), np.ones(1)
        statistics = _estep_knn(result.transform(), np.ones(len(result.source_coords)), source_level_posteriors,
                                target_level_posteriors, level_frequencies, target[held_out],
                                float(np.sqrt(result.kernel_variance)), result.outlier_weight, result.label_noise,
                                _occupied_area(target[~held_out]), 16)
        scores[float(scale)] = float(statistics["gain"])

    # Refit with the best candidate on all cells
    best_scale = max(scores, key=scores.get)
    best_config = replace(config, deformation_scale=best_scale, auto_deformation_scale=None)
    result = align_non_rigid(source_coords, target_coords, source_posteriors, target_posteriors, domain_frequencies,
                             memberships, best_config, lattice=lattice, extent=extent, spacing=spacing,
                             transform=transform, callback=callback, backend=backend, verbose=verbose)
    result.selection = dict(parameter="deformation_scale", scores=scores, chosen=best_scale)
    return result
