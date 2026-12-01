"""
Stage A of the pairwise registration: robust image likelihood on blurred multi-channel domain densities.

The objective and its exact adjoint gradient are expressed with the primitives of :mod:`manta.backend`, so the
same code runs on NumPy (reference) or PyTorch (CPU/GPU). L-BFGS iterations are driven by SciPy.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.optimize import minimize

from ..backend import get_backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.mesh import Mesh


def _to_theta(
    params: np.ndarray,
    theta_start: np.ndarray,
    normalised_nodes: np.ndarray | None,
    n_control: int,
    affine: bool = False,
) -> np.ndarray:
    """Map optimiser parameters to control-point displacements (P, 2).

    In affine mode the 6 parameters are a linear map (4, applied to the normalised node positions) and a
    translation (2), added to ``theta_start``; otherwise the parameters are the flattened displacements.
    """
    if affine:
        return theta_start + normalised_nodes @ params[:4].reshape(2, 2).T + params[4:6]
    return params.reshape(n_control, 2)


def _to_grad(
    gradient_theta: np.ndarray,
    normalised_nodes: np.ndarray | None,
    affine: bool = False,
) -> np.ndarray:
    """Chain rule from the gradient with respect to theta (P, 2) to the gradient of the optimiser parameters."""
    if affine:
        return np.r_[(gradient_theta.T @ normalised_nodes).ravel(), gradient_theta.sum(0)]
    return gradient_theta.ravel()


def _image_stage(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_channels: np.ndarray,
    target_channels: np.ndarray,
    channel_weights: np.ndarray,
    sigma: float,
    lattice: Lattice,
    theta: np.ndarray,
    prior_precision: sp.csr_matrix,
    source_area: float,
    target_area: float,
    cfg: PairwiseConfig,
    affine: bool = False,
    backend=None,
):
    """
    Minimise the image-likelihood negative log posterior at one kernel width.

    Parameters
    ----------
    source_coords, target_coords : (N_A, 2), (N_B, 2) arrays
        Source and target cell positions.
    source_channels, target_channels : (N_A, C), (N_B, C) arrays
        Channel weights of every cell (column 0 = occupancy, then soft domains).
    channel_weights : (C,) array
        Weights of the channels in the likelihood.
    sigma : float
        Blur width of the density images.
    lattice, theta : Lattice, (P, 2) array
        Current field.
    prior_precision : sparse (P, P)
        Prior precision of one displacement component.
    source_area, target_area : float
        Occupied tissue areas (used to normalise the density images).
    affine : bool
        Restrict the update to a global affine map (the B-spline reproduces affine maps exactly).
    backend : backend specification (see :func:`manta.backend.get_backend`).

    Returns
    -------
    theta : (P, 2) array
    info : dict with ``tau2``, ``kappa``, ``mesh_shape``, ``history``, ``weights`` and ``energy(phi)``, a closure
        evaluating the data term (robust weights and tau^2 frozen) at arbitrary warped source positions.
    """
    bk = get_backend(backend)
    n_source, n_target = len(source_coords), len(target_coords)

    # Mesh, design matrix and the (fixed) target density image
    pixel_size = sigma / cfg.pixels_per_sigma
    basis = lattice.basis(source_coords)
    mesh = Mesh.covering([source_coords + basis @ theta, target_coords], pixel_size, 4 * sigma)
    channel_weights_b = bk.asarray(channel_weights)
    source_channels_b = bk.asarray(source_channels)
    source_coords_b = bk.asarray(source_coords)
    target_image = bk.blur(mesh, bk.splat(mesh, target_coords, target_channels), sigma) / pixel_size ** 2 * (
        target_area / n_target
    )
    pixels_per_noise_sample = 4 * np.pi * (sigma / pixel_size) ** 2   # pixels per independent noise realisation

    # Parameterisation: full B-spline field, or a global affine map on top of the current field
    n_control = lattice.P
    theta_start = theta.copy()
    normalised_nodes = None
    if affine:
        nodes = lattice.nodes
        centre = source_coords.mean(0)
        extent = float((source_coords.max(0) - source_coords.min(0)).max())
        normalised_nodes = (nodes - centre) / extent
        params_start = np.zeros(6)
    else:
        params_start = theta.ravel()

    def source_image(warped_source):
        return bk.blur(mesh, bk.splat(mesh, warped_source, source_channels_b), sigma) / pixel_size ** 2 * (
            source_area / n_source
        )

    # Initial residual level, occupied pixels and robust pixel weights (Student-t scale mixture)
    current_image = source_image(source_coords_b + bk.spmm(basis, bk.asarray(theta)))
    occupied = (current_image[..., 0] + target_image[..., 0]) > 0.05
    n_occupied_values = max(int(bk.sum(occupied)) * target_image.shape[2], 1)  # type: ignore
    pixel_weights = bk.asarray(np.ones(tuple(target_image.shape[:2]) + (1,)))
    noise_var = max(
        float(bk.sum((channel_weights_b * (current_image - target_image) ** 2)[occupied]) / n_occupied_values), 1e-12
    )

    # Outer loop: L-BFGS for the field, then update of the noise variance and the robust weights
    history = []
    params = params_start
    for outer in range(cfg.image_outer):
        data_weight = 1.0 / (noise_var * pixels_per_noise_sample)

        def objective_and_gradient(p):
            theta_p = _to_theta(p, theta_start, normalised_nodes, n_control, affine)
            warped_source = source_coords_b + bk.spmm(basis, bk.asarray(theta_p))

            # Data term
            residual = source_image(warped_source) - target_image
            data_energy = 0.5 * float(bk.sum(pixel_weights * channel_weights_b * residual ** 2))  # type: ignore

            # Adjoint gradient: blur the weighted residual, sample its spatial gradient at the warped cells
            blurred_residual = bk.blur(mesh, pixel_weights * residual * channel_weights_b, sigma)
            gradient_x = bk.sample(mesh, bk.gradient(blurred_residual, pixel_size, 0), warped_source)
            gradient_y = bk.sample(mesh, bk.gradient(blurred_residual, pixel_size, 1), warped_source)
            gradient_warped = bk.stack(
                [bk.sum(gradient_x * source_channels_b, 1), bk.sum(gradient_y * source_channels_b, 1)], 1
            ) * (source_area / n_source) / pixel_size ** 2

            # Prior term and total
            prior_term = prior_precision @ theta_p
            objective = data_weight * data_energy + 0.5 * float((theta_p * prior_term).sum())
            gradient = _to_grad(
                data_weight * bk.to_numpy(bk.spmm_T(basis, gradient_warped)) + prior_term, normalised_nodes, affine
            )
            return objective, gradient

        result = minimize(
            objective_and_gradient, params, jac=True, method="L-BFGS-B", options=dict(maxiter=cfg.image_max_iter)
        )
        params = result.x

        current_image = source_image(
            source_coords_b + bk.spmm(basis, bk.asarray(_to_theta(params, theta_start, normalised_nodes, n_control, affine)))
        )
        squared_residual = bk.sum(channel_weights_b * (current_image - target_image) ** 2, 2, keepdims=True)
        noise_var = max(
            float(
                bk.sum((pixel_weights * channel_weights_b * (current_image - target_image) ** 2)[occupied])
                / n_occupied_values
            ),
            1e-12,
        )
        if cfg.image_dof is not None:
            n_channels = target_image.shape[2]
            pixel_weights = (cfg.image_dof + n_channels) / (cfg.image_dof + squared_residual / noise_var)  # type: ignore

        history.append(
            dict(outer=outer, tau2=noise_var, nfev=int(result.nfev), objective=float(result.fun),
                 min_weight=float(pixel_weights.min()))
        )

    # Data term with frozen robust weights and noise variance (used by the cross-scale check)
    final_weights, final_noise_var = pixel_weights, noise_var

    def energy(warped_source):
        residual = source_image(bk.asarray(warped_source)) - target_image
        return 0.5 * float(bk.sum(final_weights * channel_weights_b * residual ** 2)) / (  # type: ignore
            final_noise_var * pixels_per_noise_sample
        )

    info = dict(
        tau2=noise_var,
        kappa=pixels_per_noise_sample,
        mesh_shape=mesh.shape,
        history=history,
        weights=bk.to_numpy(pixel_weights)[..., 0],
        energy=energy,
    )
    if affine:
        info["affine"] = params.copy()
    return _to_theta(params, theta_start, normalised_nodes, n_control, affine), info


def _auto_schedule(
    cfg: PairwiseConfig,
    extent: float,
    spacing: float,
    lattice0: Lattice,
    n_domain_levels: int,
):
    """
    Annealing schedule of stage A.

    Blur widths halve from ``image_sigma_start * extent`` down to ``image_sigma_floor`` cell spacings; the lattice is
    refined until its spacing is about ``lattice_per_sigma * sigma`` (but never beyond ``max_control_points``);
    domain levels go from the coarsest to the finest hierarchy level.

    Returns
    -------
    sigmas : list of blur widths
    refinements : list of lattice refinement levels (non-decreasing)
    domain_levels : list of domain hierarchy levels
    """
    # Blur widths
    sigma_floor = cfg.image_sigma_floor * spacing
    sigmas = [cfg.image_sigma_start * extent]
    while sigmas[-1] / 2.0 >= sigma_floor:
        sigmas.append(sigmas[-1] / 2.0)
    if sigmas[-1] / sigma_floor > 1.3 and len(sigmas) == 1:
        sigmas.append(sigma_floor)

    # Largest refinement level that respects the control-point budget
    lattice_shapes = [lattice0.shape]
    for _ in range(8):
        n = lattice_shapes[-1]
        lattice_shapes.append((2 * n[0] - 1, 2 * n[1] - 1))
    max_refinement = max(
        r for r, shape in enumerate(lattice_shapes) if shape[0] * shape[1] <= cfg.max_control_points or r == 0
    )

    # Refinement level per blur width (never coarsening)
    refinements, previous = [], 0
    for sigma in sigmas:
        level = int(np.clip(np.round(np.log2(lattice0.h / (cfg.lattice_per_sigma * sigma))), 0, max_refinement))
        previous = max(previous, level)
        refinements.append(previous)

    # Domain hierarchy level per blur width
    n_levels = len(sigmas)
    top_level = int(min(cfg.image_max_domain_level, n_domain_levels - 1))
    domain_levels = [int(round(level * top_level / max(n_levels - 1, 1))) for level in range(n_levels)]
    return sigmas, refinements, domain_levels