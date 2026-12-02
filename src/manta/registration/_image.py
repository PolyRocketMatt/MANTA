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

from scipy.ndimage import binary_dilation, gaussian_filter1d
from scipy.optimize import minimize

from ..backend import get_backend, Backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.mesh import Mesh


class _MeshKernels:
    """
    NumPy particle-mesh kernels bound to one mesh, numerically identical to :class:`Mesh`'s splat / blur / sample.

    :meth:`corners` returns the four (pixel index, bilinear weight) pairs of every point; :meth:`splat` and
    :meth:`sample` take them, so that one objective evaluation computes them only once.
    """

    def __init__(self, mesh: Mesh, sigma: float):
        self.mesh = mesh
        self.n_pixels = mesh.shape[0] * mesh.shape[1]
        self.upper = np.array(mesh.shape, float) - 1.000001
        corrected_variance = sigma ** 2 - mesh.h ** 2 / 3.0
        self.sigma_pixels = np.sqrt(max(corrected_variance, 1e-12)) / mesh.h

    def corners(self, points: np.ndarray) -> list:
        position = (np.asarray(points, float) - self.mesh.origin) / self.mesh.h
        position = np.clip(position, 0.0, self.upper)
        cell = np.floor(position).astype(int)
        fraction = position - cell
        corners = []
        for di in (0, 1):
            for dj in (0, 1):
                index = (cell[:, 0] + di) * self.mesh.shape[1] + (cell[:, 1] + dj)
                weight = (fraction[:, 0] if di else 1 - fraction[:, 0]) * (fraction[:, 1] if dj else 1 - fraction[:, 1])
                corners.append((index, weight))
        return corners

    def splat(self, corners: list, values: np.ndarray) -> np.ndarray:
        """Deposit values (N, C) -> image (nx, ny, C), one ``bincount`` per corner for all channels."""
        n_channels = values.shape[1]
        offsets = np.arange(n_channels)
        image = np.zeros(self.n_pixels * n_channels)
        for index, weight in corners:
            flat_index = (index[:, None] * n_channels + offsets).ravel()
            image += np.bincount(flat_index, weights=(weight[:, None] * values).ravel(),
                                 minlength=self.n_pixels * n_channels)
        return image.reshape(self.mesh.shape[0], self.mesh.shape[1], n_channels)

    def blur(self, image: np.ndarray) -> np.ndarray:
        """Separable Gaussian blur of all channels at once (the same filter as ``Mesh.blur``)."""
        blurred = gaussian_filter1d(image, self.sigma_pixels, axis=0, mode="constant", truncate=4.0)
        return gaussian_filter1d(blurred, self.sigma_pixels, axis=1, mode="constant", truncate=4.0)

    def sample(self, corners: list, image: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of an image (nx, ny, C) at the points of ``corners`` -> (N, C)."""
        flat = image.reshape(-1, image.shape[2])
        samples = np.zeros((len(corners[0][0]), image.shape[2]))
        for index, weight in corners:
            samples += weight[:, None] * flat[index]
        return samples


def _aggregate_cells(coords: np.ndarray, channels: np.ndarray, bin_size: float):
    """Merge cells that share a square bin into one particle at their centroid carrying their summed channels."""
    bins = np.floor((coords - coords.min(0)) / bin_size).astype(np.int64)
    keys = bins[:, 0] * (int(bins[:, 1].max()) + 1) + bins[:, 1]
    _, group, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_groups = len(counts)
    centroids = np.stack([np.bincount(group, coords[:, d], n_groups) for d in range(2)], 1) / counts[:, None]
    summed = np.stack([np.bincount(group, channels[:, c], n_groups) for c in range(channels.shape[1])], 1)
    return centroids, summed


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
    kernels = _MeshKernels(mesh, sigma) if use_kernels else None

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
    if use_kernels and kernels is not None:
        target_splat = kernels.splat(kernels.corners(target_coords), np.asarray(target_channels, float))
        target_image = kernels.blur(target_splat) / pixel_size ** 2 * (target_area / n_target)
    else:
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

    def warp(theta_p):
        return particle_coords_b + bk.spmm(basis, bk.asarray(theta_p))

    def density_image(warped, channels, channels_b, corners=None):
        if use_kernels and kernels is not None:
            corners = corners if corners is not None else kernels.corners(warped)
            return kernels.blur(kernels.splat(corners, channels)) / pixel_size ** 2 * (source_area / n_source)
        return bk.blur(mesh, bk.splat(mesh, warped, channels_b), sigma) / pixel_size ** 2 * (source_area / n_source)

    # Initial residual level, occupied pixels and robust pixel weights (Student-t scale mixture)
    current_image = density_image(warp(theta), particle_channels, particle_channels_b)
    occupied = (current_image[..., 0] + target_image[..., 0]) > 0.05
    n_occupied_values = max(int(bk.sum(occupied)) * target_image.shape[2], 1)  # type: ignore
    pixel_weights = bk.asarray(np.ones(tuple(target_image.shape[:2]) + (1,)))
    overlap = None
    if overlap_mask:
        both = (bk.to_numpy(current_image[..., 0]) > 0.05) & (bk.to_numpy(target_image[..., 0]) > 0.05)
        dilation = getattr(cfg, "overlap_dilation", 2.0)
        both = binary_dilation(both, iterations=max(1, int(round(dilation * sigma / pixel_size))))
        overlap = bk.asarray(both[..., None].astype(float))
        pixel_weights = pixel_weights * overlap
    noise_var = max(
        float(bk.sum((channel_weights_b * (current_image - target_image) ** 2)[occupied]) / n_occupied_values), 1e-12
    )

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
    for outer in range(cfg.image_outer):
        data_weight = 1.0 / (noise_var * pixels_per_noise_sample)

        def objective_and_gradient(p):
            theta_p = _to_theta(p, theta_start, normalised_nodes, n_control, affine)
            warped = warp(theta_p)
            corners = kernels.corners(warped) if use_kernels else None  # type: ignore

            # Data term
            residual = density_image(warped, particle_channels, particle_channels_b, corners) - target_image
            data_energy = 0.5 * float(bk.sum(pixel_weights * channel_weights_b * residual ** 2))  # type: ignore

            # Adjoint gradient: blur the weighted residual, sample its spatial gradient at the warped particles
            if use_kernels and kernels is not None:
                blurred_residual = kernels.blur(pixel_weights * residual * channel_weights_b) 
                gradient_images = np.concatenate(
                    [np.gradient(blurred_residual, pixel_size, axis=0),
                     np.gradient(blurred_residual, pixel_size, axis=1)],
                    axis=2,
                )
                sampled = kernels.sample(corners, gradient_images) # type: ignore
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