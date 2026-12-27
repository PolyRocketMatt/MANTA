"""
Image stage of the pairwise registration: robust likelihood of blurred multi-channel domain densities.

The objective and its exact adjoint gradient are expressed with the primitives of :mod:`manta.backend`, so the
same code runs on NumPy (reference) or PyTorch (CPU/GPU). L-BFGS iterations are driven by SciPy.

Every evaluation of the objective deposits the warped source cells on a mesh, blurs the image, blurs the weighted
residual and samples its spatial gradient at the warped cells. With the NumPy backend these kernels are called on
:class:`~manta.core.mesh.Mesh` directly: the bilinear corner weights are computed once per evaluation (shared by the
deposit and the gradient sample) and both gradient components are sampled in one gather.

In shapes: ``n_control`` = control points, ``n_channels`` = image channels (occupancy, then one per domain).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.linalg import cho_factor, solve_triangular
from scipy.ndimage import binary_dilation
from scipy.optimize import minimize

from ..backend import get_backend, Backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.mesh import Mesh


_TISSUE = 0.05      # smallest blurred density of a pixel with tissue, relative to the mean density of the section


def _affine_jacobian(normalised_nodes: np.ndarray) -> np.ndarray:
    """Jacobian (2 n_control, 6) of the flattened field (x and y interleaved) with respect to the affine parameters."""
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
) -> np.ndarray:
    """
    Gauss-Newton approximation of the Hessian of the image data term (without the data weight).

    A smooth displacement increment u moves the blurred source density I_c of channel c like a conserved mass,
    dI_c = -div(I_c u) = -(grad I_c . u + I_c div u), so the Jacobian column of component a of control point j is
    -(d_a I_c beta_j + I_c d_a beta_j), with the B-spline beta_j. The basis functions live in source coordinates and
    are evaluated at the pull-back X(p) (``pullback``) of every pixel p; their spatial derivatives use the chain rule
    through dX/dp. Summing over the channels first leaves four weights per pixel, so the cost does not grow with the
    number of channels. Pixels are sub-sampled to about one sample per blur width, which is enough for these smooth
    integrands.

    Returns a (2 n_control, 2 n_control) array, ordered like the flattened (n_control, 2) field (x and y interleaved).
    """
    stride = max(1, int(round(sigma / mesh.pixel_size)))
    image = source_image[::stride, ::stride]
    weights = (pixel_weights[::stride, ::stride] * channel_weights) * stride ** 2
    gradient = [np.gradient(source_image, mesh.pixel_size, axis=a)[::stride, ::stride] for a in (0, 1)]
    occupied = image[..., 0] > 1e-3 * max(float(image[..., 0].max()), 1e-300)
    weights, image = weights[occupied], image[occupied]
    gradient = [component[occupied] for component in gradient]

    # Channel-summed products of the image gradient and the image, per pixel
    gradient_gradient = [[(weights * gradient[a] * gradient[b]).sum(1) for b in (0, 1)] for a in (0, 1)]
    gradient_image = [(weights * gradient[a] * image).sum(1) for a in (0, 1)]
    image_image = (weights * image * image).sum(1)

    # Basis at the pull-back of every pixel and its derivatives with respect to the pixel position
    source_positions = pullback[::stride, ::stride][occupied]
    # pullback_jacobian[e][a] = dX_e / dp_a
    pullback_jacobian = [
        [np.gradient(pullback[..., e], mesh.pixel_size, axis=a)[::stride, ::stride][occupied] for a in (0, 1)]
        for e in (0, 1)
    ]
    basis = lattice.basis(source_positions)
    basis_derivative = [lattice.basis(source_positions, derivative=e) for e in (0, 1)]
    basis_pixel_derivative = [
        sp.diags(pullback_jacobian[0][a]) @ basis_derivative[0]
        + sp.diags(pullback_jacobian[1][a]) @ basis_derivative[1]
        for a in (0, 1)
    ]

    blocks = [[None, None], [None, None]]
    for a in (0, 1):
        for b in (a, 1):
            block = (basis.T @ sp.diags(gradient_gradient[a][b]) @ basis
                     + basis.T @ sp.diags(gradient_image[a]) @ basis_pixel_derivative[b]
                     + basis_pixel_derivative[a].T @ sp.diags(gradient_image[b]) @ basis
                     + basis_pixel_derivative[a].T @ sp.diags(image_image) @ basis_pixel_derivative[b])
            blocks[a][b] = block
    blocks[1][0] = blocks[0][1].T
    n_control = lattice.n_control
    hessian = np.empty((2 * n_control, 2 * n_control))
    for a in (0, 1):
        for b in (0, 1):
            hessian[a::2, b::2] = blocks[a][b].toarray()
    return 0.5 * (hessian + hessian.T)


class _Whitening:
    """
    Change of variables p = p_0 + L^-T w with L L^T = A (A symmetric positive definite).

    Here p are the optimiser parameters, p_0 is ``start`` and w are the whitened variables. Optimising over w with
    L-BFGS is optimising over p with the preconditioner A. When A approximates the Hessian, the objective is close to
    isotropic in w.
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

    def to_parameters(self, whitened: np.ndarray) -> np.ndarray:
        """Optimiser parameters p of whitened variables w."""
        return self.start + solve_triangular(self.factor, whitened, lower=True, trans="T")

    def to_whitened_gradient(self, gradient: np.ndarray) -> np.ndarray:
        """Gradient with respect to w from the gradient with respect to p (chain rule)."""
        return solve_triangular(self.factor, gradient, lower=True)


def _to_coefficients(
    parameters: np.ndarray,
    start_coefficients: np.ndarray,
    normalised_nodes: np.ndarray | None,
    n_control: int,
    affine: bool = False,
) -> np.ndarray:
    """Map optimiser parameters to control-point displacements (n_control, 2).

    In affine mode the 6 parameters are a linear map (4, applied to the normalised node positions) and a
    translation (2), added to ``start_coefficients``; otherwise the parameters are the flattened displacements.
    """
    if affine:
        return start_coefficients + normalised_nodes @ parameters[:4].reshape(2, 2).T + parameters[4:6]
    return parameters.reshape(n_control, 2)


def _to_parameter_gradient(
    coefficient_gradient: np.ndarray,
    normalised_nodes: np.ndarray | None,
    affine: bool = False,
) -> np.ndarray:
    """Chain rule from the gradient of the coefficients (n_control, 2) to the gradient of the optimiser parameters."""
    if affine:
        return np.r_[(coefficient_gradient.T @ normalised_nodes).ravel(), coefficient_gradient.sum(0)]
    return coefficient_gradient.ravel()


def _image_stage(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_channels: np.ndarray,
    target_channels: np.ndarray,
    channel_weights: np.ndarray,
    sigma: float,
    lattice: Lattice,
    coefficients: np.ndarray,
    prior_precision: sp.csr_matrix,
    prior_centre: np.ndarray | None,
    source_area: float,
    target_area: float,
    config: PairwiseConfig,
    affine: bool = False,
    overlap_mask: bool = False,
    backend: Backend | None = None,
):
    """
    Minimise the negative log posterior of the image likelihood at one blur width.

    Parameters
    ----------
    source_coords, target_coords : (n_source, 2), (n_target, 2) arrays
        Source and target cell positions.
    source_channels, target_channels : (n_source, n_channels), (n_target, n_channels) arrays
        Channel values of every cell (column 0 = occupancy, then soft domains).
    channel_weights : (n_channels,) array
        Weights of the channels in the likelihood.
    sigma : float
        Blur width of the density images.
    lattice, coefficients : Lattice, (n_control, 2) array
        Current field.
    prior_precision : sparse (n_control, n_control) matrix
        Prior precision of one displacement component.
    prior_centre : (n_control, 2) array, optional
        Centre of the prior, which penalises ``coefficients - prior_centre``; ``None`` is zero.
    source_area, target_area : float
        Occupied tissue areas (used to normalise the density images).
    affine : bool
        Restrict the update to a global affine map (the B-spline reproduces affine maps exactly).
    overlap_mask : bool
        Restrict the likelihood to pixels imaged in both sections, dilated by ``config.overlap_dilation`` blur widths.
    backend : str or Backend, optional
        Compute backend (see :func:`manta.backend.get_backend`).

    Returns
    -------
    coefficients : (n_control, 2) array
    info : dict
        ``noise_variance``, ``pixels_per_noise_sample``, ``mesh_shape``, ``history`` (one entry per alternation),
        ``weights`` (robust weight of every pixel), ``affine_parameters`` (only with ``affine``) and
        ``composition_mismatch(warped_source, reference)``, a function that compares the domain composition of the
        source at arbitrary warped positions with the target, where the warped source ``reference`` overlaps the target.
    """
    backend = get_backend(backend)
    use_mesh_kernels = getattr(backend, "name", "") == "numpy"
    n_source, n_target = len(source_coords), len(target_coords)

    # Mesh covering the current warped source and the target
    pixel_size = sigma / config.pixels_per_sigma
    mesh = Mesh.covering([source_coords + lattice.basis(source_coords) @ coefficients, target_coords],
                         pixel_size, 4 * sigma)

    # Source cells and channel weights, also as arrays of the backend (device_*)
    source_channels = np.asarray(source_channels, float)
    basis = lattice.basis(source_coords)
    device_channel_weights = backend.asarray(channel_weights)
    device_source_channels = backend.asarray(source_channels)
    device_source_coords = backend.asarray(source_coords)

    # Target density image (fixed)
    if use_mesh_kernels:
        target_image = mesh.blur(mesh.splat(target_coords, target_channels), sigma)
    else:
        target_image = backend.blur(mesh, backend.splat(mesh, target_coords, target_channels), sigma)
    target_image = target_image / pixel_size ** 2 * (target_area / n_target)
    pixels_per_noise_sample = 4 * np.pi * (sigma / pixel_size) ** 2   # pixels per independent noise realisation

    # Parameterisation: full B-spline field, or a global affine map on top of the current field
    n_control = lattice.n_control
    start_coefficients = coefficients.copy()
    normalised_nodes = None
    if affine:
        nodes = lattice.nodes
        centre = source_coords.mean(0)
        extent = float((source_coords.max(0) - source_coords.min(0)).max())
        normalised_nodes = (nodes - centre) / extent
        start_parameters = np.zeros(6)
    else:
        start_parameters = coefficients.ravel()

    def warp(trial_coefficients):
        """Source positions moved by a field, as an array of the backend."""
        return device_source_coords + backend.spmm(basis, backend.asarray(trial_coefficients))

    def density_image(warped, corners=None):
        """Blurred density (nx, ny, n_channels) of the source cells at warped positions."""
        if use_mesh_kernels and corners is not None:
            image = mesh.blur(mesh.splat(warped, source_channels, corners=corners), sigma)
        else:
            image = backend.blur(mesh, backend.splat(mesh, warped, device_source_channels), sigma)
        return image / pixel_size ** 2 * (source_area / n_source)

    # Initial residual level, occupied pixels and robust pixel weights (Student-t scale mixture)
    current_image = density_image(warp(coefficients))
    occupied = (current_image[..., 0] + target_image[..., 0]) > _TISSUE
    pixel_weights = backend.asarray(np.ones(tuple(target_image.shape[:2]) + (1,)))
    overlap = None
    if overlap_mask:
        both = (backend.to_numpy(current_image[..., 0]) > _TISSUE) & (backend.to_numpy(target_image[..., 0]) > _TISSUE)
        both = binary_dilation(both, iterations=max(1, int(round(config.overlap_dilation * sigma / pixel_size))))
        overlap = backend.asarray(both[..., None].astype(float))
        pixel_weights = pixel_weights * overlap
        occupied = occupied & (overlap[..., 0] > 0)             # the noise is that of the pixels in the likelihood
    n_occupied_values = max(int(backend.sum(occupied)) * target_image.shape[2], 1)
    squared_difference = device_channel_weights * (current_image - target_image) ** 2
    noise_variance = max(float(backend.sum(squared_difference[occupied]) / n_occupied_values), 1e-12)

    options = dict(maxiter=config.image_max_iter)

    # Outer loop: L-BFGS for the field, then update of the noise variance and the robust weights
    history = []
    parameters = start_parameters
    n_channels = source_channels.shape[1]
    whitening = None
    for outer in range(config.image_outer):
        data_weight = 1.0 / (noise_variance * pixels_per_noise_sample)

        def objective_and_gradient(trial_parameters):
            trial_coefficients = _to_coefficients(trial_parameters, start_coefficients, normalised_nodes, n_control,
                                                  affine)
            warped = warp(trial_coefficients)
            corners = mesh.corners(warped) if use_mesh_kernels else None

            # Data term
            residual = density_image(warped, corners) - target_image
            data_energy = 0.5 * float(backend.sum(pixel_weights * device_channel_weights * residual ** 2))

            # Adjoint gradient: blur the weighted residual, sample its spatial gradient at the warped cells
            if use_mesh_kernels:
                blurred_residual = mesh.blur(pixel_weights * residual * device_channel_weights, sigma)
                gradient_images = np.concatenate(
                    [np.gradient(blurred_residual, pixel_size, axis=0),
                     np.gradient(blurred_residual, pixel_size, axis=1)],
                    axis=2,
                )
                sampled = mesh.sample(gradient_images, warped, corners)
                gradient_warped = np.stack(
                    [(sampled[:, :n_channels] * source_channels).sum(1),
                     (sampled[:, n_channels:] * source_channels).sum(1)],
                    1,
                ) * (source_area / n_source) / pixel_size ** 2
            else:
                blurred_residual = backend.blur(mesh, pixel_weights * residual * device_channel_weights, sigma)
                gradient_x = backend.sample(mesh, backend.gradient(blurred_residual, pixel_size, 0), warped)
                gradient_y = backend.sample(mesh, backend.gradient(blurred_residual, pixel_size, 1), warped)
                gradient_warped = backend.stack(
                    [backend.sum(gradient_x * device_source_channels, 1),
                     backend.sum(gradient_y * device_source_channels, 1)],
                    1,
                ) * (source_area / n_source) / pixel_size ** 2

            # Prior term and total
            prior_offset = trial_coefficients if prior_centre is None else trial_coefficients - prior_centre
            prior_term = prior_precision @ prior_offset
            objective = data_weight * data_energy + 0.5 * float((prior_offset * prior_term).sum())
            coefficient_gradient = data_weight * backend.to_numpy(backend.spmm_T(basis, gradient_warped)) + prior_term
            gradient = _to_parameter_gradient(coefficient_gradient, normalised_nodes, affine)
            return objective, gradient

        if config.image_precondition:
            reuse = config.image_precondition == "level" and outer > 0
            parameters, result, whitening = _preconditioned_minimize(
                objective_and_gradient, parameters, mesh, lattice, warp, density_image, source_coords,
                source_channels, start_coefficients, normalised_nodes, n_control, affine,
                backend.to_numpy(pixel_weights), np.asarray(channel_weights, float), data_weight, prior_precision,
                sigma, options, backend, whitening if reuse else None,
            )
        else:
            result = minimize(objective_and_gradient, parameters, jac=True, method="L-BFGS-B", options=options)
            parameters = result.x

        # Noise variance and robust pixel weights at the new field
        new_coefficients = _to_coefficients(parameters, start_coefficients, normalised_nodes, n_control, affine)
        current_image = density_image(warp(new_coefficients))
        squared_residual = backend.sum(device_channel_weights * (current_image - target_image) ** 2, 2, keepdims=True)
        noise_variance = max(
            float(
                backend.sum((pixel_weights * device_channel_weights * (current_image - target_image) ** 2)[occupied])
                / n_occupied_values
            ),
            1e-12,
        )
        if config.image_dof is not None:
            n_image_channels = target_image.shape[2]
            pixel_weights = (config.image_dof + n_image_channels) / (
                config.image_dof + squared_residual / noise_variance
            )
            if overlap is not None:
                pixel_weights = pixel_weights * overlap

        history.append(
            dict(outer=outer, noise_variance=noise_variance, n_evaluations=int(result.nfev),
                 objective=float(result.fun), min_weight=float(pixel_weights.min()))
        )

    def composition_mismatch(warped_source, reference):
        """
        Mean squared difference of the domain composition over the pixels where ``reference`` overlaps the target.

        The composition is the share of every domain among the cells around a pixel. It does not depend on the cell
        density, and pixels of the overlap that lose their tissue count as completely different. Without domains the
        densities are compared.
        """
        as_array = (lambda points: np.asarray(points, float)) if use_mesh_kernels else backend.asarray
        overlap_pixels = (density_image(as_array(reference))[..., 0] > 0.5) & (target_image[..., 0] > 0.5)
        moved, fixed, weights = density_image(as_array(warped_source))[overlap_pixels], target_image[overlap_pixels], device_channel_weights
        if n_channels > 1:
            moved, fixed = (values[:, 1:] / values[:, :1].clip(0.5) for values in (moved, fixed))
            weights = weights[1:]
        return float(backend.sum(weights * (moved - fixed) ** 2)) / max(len(moved), 1)

    info = dict(
        noise_variance=noise_variance,
        pixels_per_noise_sample=pixels_per_noise_sample,
        mesh_shape=mesh.shape,
        history=history,
        weights=backend.to_numpy(pixel_weights)[..., 0],
        composition_mismatch=composition_mismatch,
    )
    if affine:
        info["affine_parameters"] = parameters.copy()
    return _to_coefficients(parameters, start_coefficients, normalised_nodes, n_control, affine), info


def _preconditioned_minimize(
    objective_and_gradient,
    parameters,
    mesh,
    lattice,
    warp,
    density_image,
    source_coords,
    source_channels,
    start_coefficients,
    normalised_nodes,
    n_control,
    affine,
    pixel_weights,
    channel_weights,
    data_weight,
    prior_precision,
    sigma,
    options,
    backend,
    whitening=None
):
    """
    Minimise the image objective with L-BFGS preconditioned by an approximate Hessian (``image_precondition``).

    1. Approximate the Hessian at ``parameters`` by A = ``data_weight`` x (Gauss-Newton matrix of the data term) +
       prior precision. In affine mode A is projected onto the 6 affine parameters, J^T A J.
    2. Factorise A = L L^T and minimise over whitened variables w, parameters = start + L^-T w (:class:`_Whitening`).
       The Hessian with respect to w is L^-1 (Hessian) L^-T, close to the identity, so L-BFGS needs far fewer
       iterations. Only the search path changes: the minimised function and its stationary points stay the same.

    The Gauss-Newton matrix needs the source image and its pull-back, the source position that is warped onto every
    pixel, estimated as the blurred mean of the source positions of the cells around the pixel. If ``whitening`` of an
    earlier call is given, its factor L is re-used and only the start moves (``image_precondition="level"``).

    Returns (parameters, SciPy result, whitening).
    """
    if whitening is not None:
        # Re-use the factor of the previous alternation (image_precondition="level"), moved to the new start
        whitening.start = np.asarray(parameters, float).copy()
        return _run_whitened(objective_and_gradient, whitening, parameters, options)

    # Current density image and pull-back (source position) of every pixel
    current_coefficients = _to_coefficients(parameters, start_coefficients, normalised_nodes, n_control, affine)
    warped = backend.to_numpy(warp(current_coefficients))
    source_image = backend.to_numpy(density_image(warp(current_coefficients)))
    occupancy = source_channels[:, :1]
    moments = mesh.blur(mesh.splat(warped, np.c_[occupancy, occupancy * source_coords]), sigma)
    pullback = moments[..., 1:] / np.maximum(moments[..., :1], 1e-300)

    # Preconditioner in the optimiser parameters
    matrix = data_weight * _gauss_newton_matrix(mesh, lattice, source_image, pullback, pixel_weights,
                                                channel_weights, sigma)
    matrix = matrix + sp.kron(prior_precision, sp.eye(2)).toarray()
    if affine:
        jacobian = _affine_jacobian(normalised_nodes)
        matrix = jacobian.T @ matrix @ jacobian
    whitening = _Whitening(matrix, parameters)
    return _run_whitened(objective_and_gradient, whitening, parameters, options)


def _run_whitened(objective_and_gradient, whitening, parameters, options):
    """
    L-BFGS over the whitened variables, starting at zero, that is at ``parameters`` (= ``whitening.start``).

    Returns (parameters, SciPy result, whitening).
    """
    def whitened_objective(whitened):
        value, gradient = objective_and_gradient(whitening.to_parameters(whitened))
        return value, whitening.to_whitened_gradient(gradient)

    result = minimize(whitened_objective, np.zeros(len(parameters)), jac=True, method="L-BFGS-B", options=options)
    return whitening.to_parameters(result.x), result, whitening


def _rotation_search(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    source_channels: np.ndarray,
    target_channels: np.ndarray,
    channel_weights: np.ndarray,
    sigma: float,
    lattice: Lattice,
    coefficients: np.ndarray,
    source_area: float,
    target_area: float,
    config: PairwiseConfig,
    backend=None,
):
    """
    Exhaustive search over global rotations of the source, moved by the current (affine) field, about its centroid.

    The image data term (unit robust weights) is evaluated on a grid of angles (``config.rotation_range``,
    ``config.rotation_step``, degrees); the current field followed by the best rotation (reproduced exactly by the
    cubic B-spline) initialises the affine stage. Returns (coefficients, best angle in degrees, energy of every angle).
    """
    backend = get_backend(backend)
    n_source, n_target = len(source_coords), len(target_coords)
    pixel_size = sigma / config.pixels_per_sigma
    basis = lattice.basis(source_coords)
    moved_source = source_coords + basis @ coefficients
    all_points = np.r_[moved_source, target_coords]
    extent = float((all_points.max(0) - all_points.min(0)).max())
    mesh = Mesh.covering([moved_source, target_coords], pixel_size, 4 * sigma + 0.3 * extent)
    device_channel_weights, device_source_channels = backend.asarray(channel_weights), backend.asarray(source_channels)
    target_image = backend.blur(mesh, backend.splat(mesh, target_coords, target_channels), sigma) / pixel_size ** 2 * (
        target_area / n_target
    )
    centre = moved_source.mean(0)
    nodes = lattice.nodes
    moved_nodes = nodes + coefficients

    def rotated(angle_degrees):
        """Coefficients of the current field followed by a rotation about the centroid of the moved source."""
        angle = np.deg2rad(angle_degrees)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        return (moved_nodes - centre) @ rotation.T + centre - nodes

    angles = np.arange(-config.rotation_range, config.rotation_range + 1e-9, config.rotation_step)
    energies = []
    for angle in angles:
        warped = backend.asarray(source_coords) + backend.spmm(basis, backend.asarray(rotated(angle)))
        image = backend.blur(mesh, backend.splat(mesh, warped, device_source_channels), sigma) / pixel_size ** 2 * (
            source_area / n_source
        )
        energies.append(float(backend.sum(device_channel_weights * (image - target_image) ** 2)))
    best_angle = float(angles[int(np.argmin(energies))])
    return rotated(best_angle), best_angle, np.asarray(energies)


def _auto_schedule(
    config: PairwiseConfig,
    extent: float,
    spacing: float,
    initial_lattice: Lattice,
    n_domain_levels: int,
):
    """
    Annealing schedule of the image stage ("auto").

    Blur widths halve from ``image_sigma_start * extent`` down to ``image_sigma_floor`` cell spacings; the lattice is
    refined until its spacing is about ``lattice_per_sigma`` blur widths (but never beyond ``max_control_points``);
    domain levels go from the coarsest level to ``image_max_domain_level``.

    Returns
    -------
    sigmas : list of float
        Blur width of every level.
    refinements : list of int
        Number of lattice halvings at every level (non-decreasing).
    domain_levels : list of int
        Index of the domain level used at every level.
    """
    # Blur widths
    sigma_floor = config.image_sigma_floor * spacing
    sigmas = [config.image_sigma_start * extent]
    while sigmas[-1] / 2.0 >= sigma_floor:
        sigmas.append(sigmas[-1] / 2.0)
    if sigmas[-1] / sigma_floor > 1.3 and len(sigmas) == 1:
        sigmas.append(sigma_floor)

    # Largest refinement level that respects the control-point budget
    lattice_shapes = [initial_lattice.shape]
    for _ in range(8):
        nx, ny = lattice_shapes[-1]
        lattice_shapes.append((2 * nx - 1, 2 * ny - 1))
    max_refinement = max(
        refinement for refinement, (nx, ny) in enumerate(lattice_shapes)
        if nx * ny <= config.max_control_points or refinement == 0
    )

    # Refinement level per blur width (never coarsening)
    refinements, previous = [], 0
    for sigma in sigmas:
        halvings = np.round(np.log2(initial_lattice.spacing / (config.lattice_per_sigma * sigma)))
        previous = max(previous, int(np.clip(halvings, 0, max_refinement)))
        refinements.append(previous)

    # Domain hierarchy level per blur width
    n_levels = len(sigmas)
    top_level = int(min(config.image_max_domain_level, n_domain_levels - 1))
    domain_levels = [int(round(level * top_level / max(n_levels - 1, 1))) for level in range(n_levels)]
    return sigmas, refinements, domain_levels
