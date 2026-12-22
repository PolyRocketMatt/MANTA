"""Metrics of a reconstructed stack that need no ground truth."""
import numpy as np

from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..core.mesh import Mesh
from ._common import _grid_for, _jsd, _spacing


def _pull_back(reconstructed_section, original_section, points, n_neighbours=8):
    """Map points from the reconstructed frame of a section into its original frame, by inverse-distance
    interpolation of the displacements (reconstructed -> original) of the section's own cells."""
    distances, neighbours = cKDTree(reconstructed_section).query(points, n_neighbours)
    weights = 1.0 / (distances + 1e-9)
    displacements = original_section - reconstructed_section
    return points + (displacements[neighbours] * weights[..., None]).sum(1) / weights.sum(1, keepdims=True)


def loso_divergence(original: list, reconstructed: list, posteriors: list, z, sigma: float | None = None,
                    seed: int = 0) -> dict:
    """
    Leave-one-section-out divergence between every section and the prediction from its two neighbours.

    For every interior section k, the sections k - 1 and k + 1 are mapped into the original frame of section k
    through the reconstruction. Their domain densities are interpolated linearly in z and compared with the domain
    density of section k by the Jensen-Shannon divergence (JSD, in bits). Lower is better.

    Parameters
    ----------
    original : list of (n_cells, 2) arrays
        Cell positions of every section before the reconstruction, ordered by z.
    reconstructed : list of (n_cells, 2) arrays
        Aligned positions of the same cells. Any method that returns aligned cells can be scored.
    posteriors : list of (n_cells, n_domains) arrays
        Domain posteriors of the cells.
    z : (n_sections,) array
        Section positions.
    sigma : float, optional
        Width of the Gaussian blur of the densities, in the units of the coordinates. By default, four times the
        median cell spacing of section k.
    seed : int
        Seed of the random halves used for the noise floor.

    Returns
    -------
    dict
        ``jsd``, ``floor`` and ``excess`` : (n_sections,) arrays, NaN for the first and the last section. ``floor``
        is the JSD between two random halves of section k, rescaled to the numbers of cells that are compared, and
        ``excess = jsd - floor``.

        ``mean_jsd`` and ``mean_excess`` : means over the interior sections.

        ``maps`` : for every interior section, a dict with the ``mesh`` and the ``pixel_map`` (JSD between the domain
        compositions of every pixel, NaN where there is too little tissue).

    Notes
    -----
    * Only the position of the sections relative to each other matters: a transform common to all sections changes
      the score only through the interpolation between cells. A deformation that is linear in z cancels to first
      order between the two neighbours. Neither can be identified without an external reference.
    * The densities are compared in the original frame of section k, so shrinking the whole reconstruction does not
      improve the score.
    * ``excess`` contains misalignment and also anatomical change that is not linear in z.
    """
    z = np.asarray(z, float)
    n_sections = len(original)
    rng = np.random.default_rng(seed)
    jsd, floor, maps = np.full(n_sections, np.nan), np.full(n_sections, np.nan), {}
    for k in range(1, n_sections - 1):
        # Both neighbours in the original frame of section k, weighted by their proximity in z
        weight_below = (z[k + 1] - z[k]) / (z[k + 1] - z[k - 1])
        neighbours = []
        for j, z_weight in ((k - 1, weight_below), (k + 1, 1.0 - weight_below)):
            neighbours.append((_pull_back(reconstructed[k], original[k], reconstructed[j]), posteriors[j], z_weight))

        # Mesh over section k with a margin for the blur
        blur_width = sigma or 4.0 * _spacing(original[k])
        pixel_size = blur_width / 2.0
        lower, shape = _grid_for(original[k], step=pixel_size)
        lower = lower - 3 * blur_width
        shape = (shape[0] + int(6 * blur_width / pixel_size), shape[1] + int(6 * blur_width / pixel_size))
        mesh = Mesh(lower, pixel_size, shape)

        def domain_density(points, point_posteriors):
            """Blurred density of every domain per cell, shape (nx, ny, n_domains)."""
            return mesh.blur(mesh.splat(points, np.asarray(point_posteriors, float)), blur_width) / len(points)

        predicted = sum(z_weight * domain_density(points, point_posteriors)
                        for points, point_posteriors, z_weight in neighbours)
        observed = domain_density(original[k], posteriors[k])
        jsd[k] = _jsd((predicted / predicted.sum()).ravel(), (observed / observed.sum()).ravel())   # type: ignore

        # Noise floor from two random halves. The plug-in JSD is biased upwards by finite sampling, roughly in
        # proportion to 1 / n_a + 1 / n_b: rescale from the halves (4 / n_observed) to prediction against observation
        permutation = rng.permutation(len(original[k]))
        first_half, second_half = permutation[::2], permutation[1::2]
        first_density = domain_density(original[k][first_half], posteriors[k][first_half])
        second_density = domain_density(original[k][second_half], posteriors[k][second_half])
        n_predicted = len(reconstructed[k - 1]) + len(reconstructed[k + 1])
        n_observed = len(original[k])
        floor[k] = (_jsd((first_density / first_density.sum()).ravel(), (second_density / second_density.sum()).ravel())
                    * (1.0 / n_predicted + 1.0 / n_observed) / (4.0 / n_observed))

        # JSD between the domain compositions of every pixel
        predicted_occupancy = predicted.sum(2)  # type: ignore
        observed_occupancy = observed.sum(2)
        composition_jsd = _jsd(predicted / np.maximum(predicted_occupancy[..., None], 1e-300),
                               observed / np.maximum(observed_occupancy[..., None], 1e-300), axis=2)
        has_tissue = np.minimum(predicted_occupancy, observed_occupancy) > 1e-3 * observed_occupancy.max()
        maps[k] = dict(mesh=mesh, pixel_map=np.where(has_tissue, composition_jsd, np.nan))
    excess = jsd - floor
    return dict(jsd=jsd, floor=floor, excess=excess, mean_jsd=float(np.nanmean(jsd)),
                mean_excess=float(np.nanmean(excess)), maps=maps)


def correction_smoothness(original: list, corrected: list, z, degree: int = 2, grid: int = 40) -> dict:
    """
    Fraction of the correction of a reconstruction that is smooth along z.

    Sectioning artefacts are independent between sections, whereas anatomy changes smoothly along z. A high fraction
    means that the reconstruction mostly bends, tilts or straightens the specimen along z, i.e. that it removes
    anatomy rather than artefacts of single sections.

    Parameters
    ----------
    original : list of (n_cells, 2) arrays
        Cell positions of every section before the reconstruction, ordered by z.
    corrected : list of (n_cells, 2) arrays
        Aligned positions of the same cells.
    z : (n_sections,) array
        Section positions.
    degree : int
        Degree of the polynomial in z that counts as smooth.
    grid : int
        Number of grid points per axis at which the corrections are compared.

    Returns
    -------
    dict
        ``smooth_rms`` and ``residual_rms`` : rms per component of the smooth part and of the rest, in the units of
        the coordinates.

        ``smooth_fraction`` : smooth energy / (smooth + residual energy), between 0 and 1.

    Notes
    -----
    The corrections (corrected - original) are interpolated on a common grid, restricted to the points covered by
    all sections. The mean over sections is a deformation shared by the whole stack and is removed. At every grid
    point, the remaining trajectory along z is split into its least-squares polynomial and a residual.
    """
    z = np.asarray(z, float)
    n_sections = len(z)
    all_points = np.concatenate(original)
    lower, upper = all_points.min(0), all_points.max(0)
    grid_x, grid_y = np.meshgrid(np.linspace(lower[0], upper[0], grid), np.linspace(lower[1], upper[1], grid))
    grid_points = np.c_[grid_x.ravel(), grid_y.ravel()]

    # Corrections of every section on the grid, shape (n_sections, n_grid_points, 2)
    corrections, covered = [], []
    for k in range(n_sections):
        distances, neighbours = cKDTree(original[k]).query(grid_points, 8)
        weights = 1 / (distances + 1e-6)
        displacements = corrected[k] - original[k]
        corrections.append((displacements[neighbours] * weights[:, :, None]).sum(1) / weights.sum(1)[:, None])
        covered.append(distances[:, 0] < 3 * _spacing(original[k]))
    corrections = np.stack(corrections)
    covered_by_all = np.all(covered, 0)
    corrections = corrections[:, covered_by_all] - corrections[:, covered_by_all].mean(0, keepdims=True)

    # Polynomial in z without its constant
    z_scaled = (z - z.mean()) / max(np.ptp(z), 1e-9)
    polynomials = np.stack([z_scaled ** power for power in range(1, degree + 1)], 1)
    polynomials = polynomials - polynomials.mean(0)
    coefficients = np.linalg.lstsq(polynomials, corrections.reshape(n_sections, -1), rcond=None)[0]
    smooth = (polynomials @ coefficients).reshape(corrections.shape)
    residual = corrections - smooth
    smooth_energy, residual_energy = float((smooth ** 2).mean()), float((residual ** 2).mean())
    return dict(smooth_rms=float(np.sqrt(smooth_energy)), residual_rms=float(np.sqrt(residual_energy)),
                smooth_fraction=smooth_energy / max(smooth_energy + residual_energy, 1e-300))
