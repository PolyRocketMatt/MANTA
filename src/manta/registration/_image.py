"""
Stage A of the pairwise registration: robust image likelihood on blurred multi-channel domain densities.

The objective and its exact adjoint gradient are expressed with the primitives of :mod:`manta.backend`, so the
same code runs on NumPy (reference) or PyTorch (CPU/GPU). L-BFGS iterations are driven by SciPy.

Performance
    Every objective evaluation splats the warped source cells onto a mesh, blurs the image, blurs the weighted
    residual and samples its spatial gradient at the warped cells. With the NumPy backend these kernels run through
    :class:`_MeshKernels`, which computes the bilinear corner weights once per evaluation (shared by the splat and
    the gradient sample), splats all channels with one ``bincount`` per corner, samples both gradient components in
    one gather and blurs all channels in one separable filter call. The arithmetic is unchanged, so results are
    bit-for-bit identical to the generic path.

    Optional approximate speed-ups (``PairwiseConfig`` fields; off when absent or None):
    image_ftol, image_gtol  L-BFGS stopping tolerances (SciPy defaults otherwise): fewer evaluations per level
    image_aggregate         merge source cells that fall into the same bin of ``image_aggregate`` x pixel size into
                            one weighted particle: fewer particles at coarse blur widths
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.linalg import cho_factor, solve_triangular
from scipy.ndimage import binary_dilation, gaussian_filter1d
from scipy.optimize import minimize

from ..backend import get_backend, Backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.mesh import Mesh


def _aggregate_cells(coords: np.ndarray, channels: np.ndarray, bin_size: float):
    """Merge cells that share a square bin into one particle at their centroid carrying their summed channels."""
    bins = np.floor((coords - coords.min(0)) / bin_size).astype(np.int64)
    keys = bins[:, 0] * (int(bins[:, 1].max()) + 1) + bins[:, 1]
    _, group, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_groups = len(counts)
    centroids = np.stack([np.bincount(group, coords[:, d], n_groups) for d in range(2)], 1) / counts[:, None]
    summed = np.stack([np.bincount(group, channels[:, c], n_groups) for c in range(channels.shape[1])], 1)
    return centroids, summed


def _affine_jacobian(normalised_nodes: np.ndarray) -> np.ndarray:
    """(2P, 6) Jacobian of the flattened field (x / y interleaved) with respect to the 6 affine parameters."""
    n_control = len(normalised_nodes)
    jacobian = np.zeros((2 * n_control, 6))
    jacobian[0::2, 0], jacobian[0::2, 1], jacobian[0::2, 4] = normalised_nodes[:, 0], normalised_nodes[:, 1], 1.0
    jacobian[1::2, 2], jacobian[1::2, 3], jacobian[1::2, 5] = normalised_nodes[:, 0], normalised_nodes[:, 1], 1.0
    return jacobian


def _gauss_newton_matrix(
    mesh: Mesh,
    lattice: Lattice,
    source_image: np.ndarray,
    pullback: np.ndarray,
    pixel_weights: np.ndarray,
    channel_weights: np.ndarray,
    sigma: float,
    stride: int | None = None,
) -> np.ndarray:
    """
    Gauss-Newton approximation of the Hessian of the image data term (without the data weight), (2P, 2P).

    A smooth displacement increment u moves the blurred source density I like a conserved mass,
    dI_c = -div(I_c u) = -(grad I_c . u + I_c div u), so the Jacobian column of the coefficient (j, a) is
    -(d_a I_c beta_j + I_c d_a beta_j). The basis functions live in source coordinates and are evaluated at the
    pull-back X(p) of every pixel; their spatial derivatives use the chain rule through dX/dp. Summing the channels
    first leaves four pixel-diagonal weights, so the cost does not grow with the number of channels. Pixels are
    sub-sampled with ``stride`` (default: about one sample per blur width), which is ample for the smooth integrands.

    Rows / columns are ordered like the flattened (P, 2) field (x / y interleaved).
    """
    stride = stride or max(1, int(round(sigma / mesh.h)))
    image = source_image[::stride, ::stride]
    weights = (pixel_weights[::stride, ::stride] * channel_weights) * stride ** 2
    gradient = [np.gradient(source_image, mesh.h, axis=a)[::stride, ::stride] for a in (0, 1)]
    occupied = image[..., 0] > 1e-3 * max(float(image[..., 0].max()), 1e-300)
    weights, image = weights[occupied], image[occupied]
    gradient = [g[occupied] for g in gradient]

    # Channel-summed pixel weights
    d_gg = [[(weights * gradient[a] * gradient[b]).sum(1) for b in (0, 1)] for a in (0, 1)]
    d_gi = [(weights * gradient[a] * image).sum(1) for a in (0, 1)]
    d_ii = (weights * image * image).sum(1)

    # Basis at the pull-back of every pixel and its derivatives with respect to the pixel position
    pull = pullback[::stride, ::stride][occupied]
    pull_jacobian = [[np.gradient(pullback[..., e], mesh.h, axis=a)[::stride, ::stride][occupied] for a in (0, 1)]
                     for e in (0, 1)]                                    # pull_jacobian[e][a] = dX_e / dp_a
    basis = lattice.basis(pull)
    basis_derivative = [lattice.basis(pull, derivative=e) for e in (0, 1)]
    basis_pixel = [sp.diags(pull_jacobian[0][a]) @ basis_derivative[0]
                   + sp.diags(pull_jacobian[1][a]) @ basis_derivative[1] for a in (0, 1)]

    blocks = [[None, None], [None, None]]
    for a in (0, 1):
        for b in (a, 1):
            block = (basis.T @ sp.diags(d_gg[a][b]) @ basis
                     + basis.T @ sp.diags(d_gi[a]) @ basis_pixel[b]
                     + basis_pixel[a].T @ sp.diags(d_gi[b]) @ basis
                     + basis_pixel[a].T @ sp.diags(d_ii) @ basis_pixel[b])
            blocks[a][b] = block
    blocks[1][0] = blocks[0][1].T # type: ignore
    n_control = lattice.P
    hessian = np.empty((2 * n_control, 2 * n_control))
    for a in (0, 1):
        for b in (0, 1):
            hessian[a::2, b::2] = blocks[a][b].toarray() # type: ignore
    return 0.5 * (hessian + hessian.T)


class _Whitening:
    """
    Change of variables p = p0 + L^-T phi with L L^T = A (A symmetric positive definite).

    Optimising over phi with L-BFGS is optimising over p with the preconditioner A. When A approximates the
    Hessian, the objective is close to isotropic in phi, and 0.5 |grad_phi|^2 predicts the remaining decrease.
    """

    def __init__(self, matrix: np.ndarray, start: np.ndarray):
        matrix = 0.5 * (matrix + matrix.T)
        jitter = 1e-10 * max(float(np.abs(np.diag(matrix)).max()), 1e-300)
        for _ in range(8):
            try:
                self.factor = cho_factor(matrix + jitter * np.eye(len(matrix)), lower=True)[0]
                break
            except np.linalg.LinAlgError:
                jitter *= 100.0
        self.start = np.asarray(start, float).copy()

    def to_params(self, phi: np.ndarray) -> np.ndarray:
        return self.start + solve_triangular(self.factor, phi, lower=True, trans="T") # type: ignore

    def to_phi_gradient(self, gradient: np.ndarray) -> np.ndarray:
        return solve_triangular(self.factor, gradient, lower=True)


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
    prior_center: np.ndarray | None,
    source_area: float,
    target_area: float,
    cfg: PairwiseConfig,
    affine: bool = False,
    overlap_mask: bool = False,
    backend: Backend | None = None,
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
    prior_center : (P, 2) array, optional
        Centre of the prior (default 0): the prior penalises theta - prior_center
    source_area, target_area : float
        Occupied tissue areas (used to normalise the density images).
    affine : bool
        Restrict the update to a global affine map (the B-spline reproduces affine maps exactly).
    overlap_mask : bool
        Restrict the likelihood to pixels imaged in both sections (dilated by ``cfg.overlap_dilation`` blur widths).
    backend : backend specification (see :func:`manta.backend.get_backend`).

    Returns
    -------
    theta : (P, 2) array
    info : dict with ``tau2``, ``kappa``, ``mesh_shape``, ``history``, ``weights`` and ``energy(phi)``, a closure
        evaluating the data term (robust weights and tau^2 frozen) at arbitrary warped source positions.
    """
    bk = get_backend(backend)
    use_kernels = getattr(bk, "name", "") == "numpy"
    n_source, n_target = len(source_coords), len(target_coords)

    # Mesh covering the current warped source and the target
    pixel_size = sigma / cfg.pixels_per_sigma
    mesh = Mesh.covering([source_coords + lattice.basis(source_coords) @ theta, target_coords], 
                         pixel_size, 4 * sigma)

    # Particles: the source cells, or (optionally) cells merged per bin with summed channels
    particle_coords, particle_channels = source_coords, np.asarray(source_channels, float)
    aggregate = getattr(cfg, "image_aggregate", None)
    if aggregate:
        particle_coords, particle_channels = _aggregate_cells(source_coords, particle_channels, aggregate * pixel_size)
    basis = lattice.basis(particle_coords)
    channel_weights_b = bk.asarray(channel_weights)
    particle_channels_b = bk.asarray(particle_channels)
    particle_coords_b = bk.asarray(particle_coords)

    # Target density image (fixed)
    if use_kernels:
        target_image = mesh.blur(mesh.splat(target_coords, target_channels), sigma) / pixel_size ** 2 * (target_area / n_target)
    else:
        target_image = bk.blur(mesh, bk.splat(mesh, target_coords, target_channels), sigma) / pixel_size ** 2 * (target_area / n_target)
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

    def warp(theta_p):
        return particle_coords_b + bk.spmm(basis, bk.asarray(theta_p))

    def density_image(warped, channels, channels_b, corners=None):
        if use_kernels and corners is not None:
            return mesh.blur(mesh.splat(warped, channels, corners=corners), sigma) / pixel_size ** 2 * (source_area / n_source)
        return bk.blur(mesh, bk.splat(mesh, warped, channels_b), sigma) / pixel_size ** 2 * (source_area / n_source)

    # Initial residual level, occupied pixels and robust pixel weights (Student-t scale mixture)
    current_image = density_image(warp(theta), particle_channels, particle_channels_b)
    occupied = (current_image[..., 0] + target_image[..., 0]) > 0.05
    n_occupied_values = max(int(bk.sum(occupied)) * target_image.shape[2], 1)  # type: ignore
    pixel_weights = bk.asarray(np.ones(tuple(target_image.shape[:2]) + (1,)))
    overlap = None
    if overlap_mask:
        both = (bk.to_numpy(current_image[..., 0]) > 0.05) & (bk.to_numpy(target_image[..., 0]) > 0.05)
        both = binary_dilation(both, iterations=max(1, int(round(cfg.overlap_dilation * sigma / pixel_size))))
        overlap = bk.asarray(both[..., None].astype(float))
        pixel_weights = pixel_weights * overlap
    noise_var = max(float(bk.sum((channel_weights_b * (current_image - target_image) ** 2)[occupied]) / n_occupied_values), 1e-12)

    # L-BFGS options: optional stopping tolerances, SciPy defaults otherwise
    options = dict(maxiter=cfg.image_max_iter)
    for field_name, option in (("image_ftol", "ftol"), ("image_gtol", "gtol")):
        value = getattr(cfg, field_name, None)
        if value is not None:
            options[option] = value

    # Outer loop: L-BFGS for the field, then update of the noise variance and the robust weights
    history = []
    params = params_start
    n_channels = particle_channels.shape[1]
    whitening = None
    for outer in range(cfg.image_outer):
        data_weight = 1.0 / (noise_var * pixels_per_noise_sample)

        def objective_and_gradient(p):
            theta_p = _to_theta(p, theta_start, normalised_nodes, n_control, affine)
            warped = warp(theta_p)
            corners = mesh.corners(warped) if use_kernels else None  # type: ignore

            # Data term
            residual = density_image(warped, particle_channels, particle_channels_b, corners) - target_image
            data_energy = 0.5 * float(bk.sum(pixel_weights * channel_weights_b * residual ** 2))  # type: ignore

            # Adjoint gradient: blur the weighted residual, sample its spatial gradient at the warped particles
            if use_kernels:
                blurred_residual = mesh.blur(pixel_weights * residual * channel_weights_b, sigma) 
                gradient_images = np.concatenate(
                    [np.gradient(blurred_residual, pixel_size, axis=0),
                     np.gradient(blurred_residual, pixel_size, axis=1)],
                    axis=2,
                )
                sampled = mesh.sample(gradient_images, warped, corners)
                gradient_warped = np.stack(
                    [(sampled[:, :n_channels] * particle_channels).sum(1),
                     (sampled[:, n_channels:] * particle_channels).sum(1)],
                    1,
                ) * (source_area / n_source) / pixel_size ** 2
            else:
                blurred_residual = bk.blur(mesh, pixel_weights * residual * channel_weights_b, sigma)
                gradient_x = bk.sample(mesh, bk.gradient(blurred_residual, pixel_size, 0), warped)
                gradient_y = bk.sample(mesh, bk.gradient(blurred_residual, pixel_size, 1), warped)
                gradient_warped = bk.stack(
                    [bk.sum(gradient_x * particle_channels_b, 1), bk.sum(gradient_y * particle_channels_b, 1)], 1
                ) * (source_area / n_source) / pixel_size ** 2

            # Prior term and total
            prior_offset = theta_p if prior_center is None else theta_p - prior_center
            prior_term = prior_precision @ prior_offset
            objective = data_weight * data_energy + 0.5 * float((theta_p * prior_term).sum())
            gradient = _to_grad(
                data_weight * bk.to_numpy(bk.spmm_T(basis, gradient_warped)) + prior_term, normalised_nodes, affine
            )
            return objective, gradient

        if cfg.image_precondition:
            reuse = cfg.image_precondition == "level" and outer > 0
            params, result, whitening = _preconditioned_minimize(
                objective_and_gradient, params, mesh, lattice, warp, density_image, particle_coords,
                particle_channels, particle_channels_b, theta_start, normalised_nodes, n_control, affine,
                bk.to_numpy(pixel_weights), np.asarray(channel_weights, float), data_weight, prior_precision, sigma,
                cfg, options, bk, whitening if reuse else None,
            )
        else:
            result = minimize(objective_and_gradient, params, jac=True, method="L-BFGS-B", options=options)
            params = result.x

        # Noise variance and robust pixel weights at the new field
        theta_new = _to_theta(params, theta_start, normalised_nodes, n_control, affine)
        current_image = density_image(warp(theta_new), particle_channels, particle_channels_b)
        squared_residual = bk.sum(channel_weights_b * (current_image - target_image) ** 2, 2, keepdims=True)
        noise_var = max(
            float(
                bk.sum((pixel_weights * channel_weights_b * (current_image - target_image) ** 2)[occupied])
                / n_occupied_values
            ),
            1e-12,
        )
        if cfg.image_dof is not None:
            n_image_channels = target_image.shape[2]
            pixel_weights = (cfg.image_dof + n_image_channels) / (
                cfg.image_dof + squared_residual / noise_var    # type: ignore
            )
            if overlap is not None:
                pixel_weights = pixel_weights * overlap

        history.append(
            dict(outer=outer, tau2=noise_var, nfev=int(result.nfev), objective=float(result.fun),
                 min_weight=float(pixel_weights.min()))
        )

    # Data term with frozen robust weights and noise variance, evaluated on the individual source cells
    final_weights, final_noise_var = pixel_weights, noise_var
    source_channels_np = np.asarray(source_channels, float)
    source_channels_b = bk.asarray(source_channels_np)

    def energy(warped_source):
        warped = bk.asarray(warped_source) if not use_kernels else np.asarray(warped_source, float)
        residual = density_image(warped, source_channels_np, source_channels_b) - target_image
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


# TODO - I DO NOT UNDERSTAND THE NEXT TWO FUNCTIONS
def _preconditioned_minimize(
    objective_and_gradient, 
    params, 
    mesh, 
    lattice, 
    warp, 
    density_image,
    particle_coords,
    particle_channels, 
    particle_channels_b, 
    theta_start, 
    normalised_nodes, 
    n_control, 
    affine,
    pixel_weights, 
    channel_weights, 
    data_weight, 
    prior_precision, 
    sigma, 
    cfg, 
    options, 
    bk,
    whitening=None
):
    """
    L-BFGS in whitened coordinates (toggle ``image_precondition``).

    The preconditioner is the Gauss-Newton matrix of the data term at the current field plus the prior precision;
    with ``image_newton_tol`` the iterations stop once 0.5 |grad_phi|^2, the predicted remaining decrease of the
    negative log posterior (nats), falls below the tolerance. With ``image_precondition="level"`` the factor of the
    first alternation is re-used by the later ones. Returns (params, SciPy result, whitening).
    """
    if whitening is not None:
        # Re-use the factor of the previous alternation (toggle image_precondition="level"), moved to the new start
        whitening.start = np.asarray(params, float).copy()
        return _run_whitened(objective_and_gradient, whitening, params, cfg, options)

    # Current density image and pull-back (source position) of every pixel
    theta_now = _to_theta(params, theta_start, normalised_nodes, n_control, affine)
    warped = bk.to_numpy(warp(theta_now))
    source_image = bk.to_numpy(density_image(warp(theta_now), particle_channels, particle_channels_b))
    occupancy = particle_channels[:, :1]
    moments = mesh.blur(mesh.splat(warped, np.c_[occupancy, occupancy * particle_coords]), sigma)
    pullback = moments[..., 1:] / np.maximum(moments[..., :1], 1e-300)

    # Preconditioner in the optimiser parameters
    matrix = data_weight * _gauss_newton_matrix(mesh, lattice, source_image, pullback, pixel_weights,
                                                channel_weights, sigma, getattr(cfg, "image_hessian_stride", None))
    matrix = matrix + sp.kron(prior_precision, sp.eye(2)).toarray()
    if affine:
        jacobian = _affine_jacobian(normalised_nodes)
        matrix = jacobian.T @ matrix @ jacobian
    whitening = _Whitening(matrix, params)
    return _run_whitened(objective_and_gradient, whitening, params, cfg, options)


def _run_whitened(objective_and_gradient, whitening, params, cfg, options):
    """L-BFGS over the whitened variables; returns (params, SciPy result, whitening)."""
    # Whitened objective and the optional stopping rule on the predicted decrease
    newton_tol = getattr(cfg, "image_newton_tol", None)
    last = {}

    def whitened(phi):
        value, gradient = objective_and_gradient(whitening.to_params(phi))
        gradient_phi = whitening.to_phi_gradient(gradient)
        last["phi"], last["gradient"] = phi.copy(), gradient_phi
        return value, gradient_phi

    def stop_when_converged(intermediate_result):
        if newton_tol is None or "phi" not in last or not np.array_equal(intermediate_result.x, last["phi"]):
            return
        if 0.5 * float(last["gradient"] @ last["gradient"]) < newton_tol:
            raise StopIteration

    result = minimize(whitened, np.zeros(len(params)), jac=True, method="L-BFGS-B", options=options,
                      callback=stop_when_converged)
    return whitening.to_params(result.x), result, whitening


def _rotation_search(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_channels: np.ndarray,
    target_channels: np.ndarray,
    channel_weights: np.ndarray,
    sigma: float,
    lattice: Lattice,
    theta: np.ndarray,
    source_area: float,
    target_area: float,
    cfg: PairwiseConfig,
    backend=None,
):
    """
    Exhaustive search over global rotations of the source about its centroid.

    The image data term (unit robust weights) is evaluated on a grid of angles (``cfg.rotation_range``,
    ``cfg.rotation_step``, degrees); the field of the best angle (an exact rotation, reproduced by the cubic
    B-spline) initialises the affine stage. Returns (theta, best angle in degrees, energies).
    """
    bk = get_backend(backend)
    n_source, n_target = len(source_coords), len(target_coords)
    pixel_size = sigma / cfg.pixels_per_sigma
    basis = lattice.basis(source_coords)
    all_points = np.r_[source_coords, target_coords]
    extent = float((all_points.max(0) - all_points.min(0)).max())
    mesh = Mesh.covering([source_coords, target_coords], pixel_size, 4 * sigma + 0.3 * extent)
    channel_weights_b, source_channels_b = bk.asarray(channel_weights), bk.asarray(source_channels)
    target_image = bk.blur(mesh, bk.splat(mesh, target_coords, target_channels), sigma) / pixel_size ** 2 * (
        target_area / n_target
    )
    centre = source_coords.mean(0)
    nodes = lattice.nodes

    def rotated(angle_degrees):
        t = np.deg2rad(angle_degrees)
        rotation = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return theta + (nodes - centre) @ rotation.T + centre - nodes

    angles = np.arange(-cfg.rotation_range, cfg.rotation_range + 1e-9, cfg.rotation_step)
    energies = []
    for angle in angles:
        warped = bk.asarray(source_coords) + bk.spmm(basis, bk.asarray(rotated(angle)))
        image = bk.blur(mesh, bk.splat(mesh, warped, source_channels_b), sigma) / pixel_size ** 2 * (
            source_area / n_source
        )
        energies.append(float(bk.sum(channel_weights_b * (image - target_image) ** 2))) # type: ignore
    best = float(angles[int(np.argmin(energies))])
    return rotated(best), best, np.asarray(energies)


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