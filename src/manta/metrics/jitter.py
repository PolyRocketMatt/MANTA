"""Jitter of a stack: sections whose outline sticks out of the smooth, possibly bent shape that the other sections form."""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np

from scipy.ndimage import binary_fill_holes, distance_transform_edt, label
from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..core.graph import median_spacing
from ..core.mesh import Mesh

__all__ = ["SurfaceJitter", "surface_jitter"]

_ORDER = 3                      # derivative along z that is penalised: a shape that shifts, grows or bends steadily has none
_SMALLEST_PART = 0.02           # smaller pieces of tissue, relative to the whole section, are debris
_LARGEST_LEVERAGE = 0.9         # above, the expectation for a section rests on extrapolation


@dataclass
class SurfaceJitter:
    """
    Result of :func:`surface_jitter`.

    Attributes
    ----------
    z : (n_sections,) array
        Position of every section.
    outlines : list of (n_points, 2) arrays
        Points on the outline of every section.
    deviations : list of (n_points,) arrays
        Distance of these points from the outline that the other sections let expect, in the units of the coordinates: positive
        where the section sticks out, negative where it falls short. NaN if ``reliable`` is False.
    rms : (n_sections,) array
        Root mean square of the deviations of every section.
    threshold : float
        Sections with a larger ``rms`` are flagged.
    reliable : (n_sections,) bool array
        False for sections that can only be compared with an extrapolation: the first and the last one.
    """

    z: np.ndarray
    outlines: list
    deviations: list
    rms: np.ndarray
    threshold: float
    reliable: np.ndarray

    @property
    def flagged(self) -> np.ndarray:
        """Indices of the sections that stick out, (n_flagged,)."""
        return np.flatnonzero(np.where(self.reliable, self.rms, 0.0) > self.threshold)

    def at(self, section: int, points, depth: float) -> np.ndarray:
        """
        Deviation of the outline next to given positions of a section.

        Parameters
        ----------
        section : int
            Index of the section.
        points : (n_points, 2) array
            Positions, for example those of the cells.
        depth : float
            Largest distance from the outline.

        Returns
        -------
        (n_points,) array
            NaN for positions farther from the outline than ``depth``.
        """
        distance, nearest = cKDTree(self.outlines[section]).query(np.asarray(points, float))
        return np.where(distance <= depth, self.deviations[section][nearest], np.nan)


def _roughness(z: np.ndarray) -> np.ndarray:
    """Penalty matrix of the derivative ``_ORDER`` along z, in units of the median distance of the sections."""
    t, rows = z / np.median(np.diff(z)), np.zeros((len(z) - _ORDER, len(z)))
    for i in range(len(rows)):
        s = t[i:i + _ORDER + 1]
        rows[i, i:i + _ORDER + 1] = [factorial(_ORDER) / np.prod(np.delete(s[a] - s, a)) for a in range(_ORDER + 1)]
    return rows.T @ rows


def _signed_distance(points: np.ndarray, mesh: Mesh, sigma: float) -> np.ndarray:
    """Distance of every pixel from the outline of the tissue, positive inside. Holes count as tissue."""
    density = mesh.blur(mesh.splat(points, np.ones((len(points), 1))), sigma)[..., 0]
    tissue = binary_fill_holes(density > 0.3 * np.median(mesh.sample(density[..., None], points)))
    parts, n_parts = label(tissue)
    sizes = np.bincount(parts.ravel(), minlength=n_parts + 1)
    sizes[0] = 0
    tissue = (sizes >= _SMALLEST_PART * sizes.sum())[parts] & (parts > 0)
    return mesh.pixel_size * np.where(tissue, distance_transform_edt(tissue) - 0.5, 0.5 - distance_transform_edt(~tissue))


def surface_jitter(coords_per_section: list, z, wavelength: float = 6.0, threshold: float | None = None, sigma: float | None = None) -> SurfaceJitter:
    """
    Find sections that stick out of the shape of the stack.

    The outline of every section is compared with the one that the other sections let expect at its place. This expectation follows
    any smooth course along z: a stack that shifts, grows or bends steadily has no jitter. Only the positions of the cells are used,
    so the output of any method can be tested, and the same stack before and after a reconstruction.

    Parameters
    ----------
    coords_per_section : list of (n_cells, 2) arrays
        Positions of the cells of at least five sections in one frame, e.g. ``[result.aligned(k) for k in range(n_sections)]``.
    z : (n_sections,) array
        Positions of the sections, strictly increasing.
    wavelength : float
        Changes along z that repeat within fewer sections than this count as jitter, slower ones as shape.
    threshold : float, optional
        Root mean square deviation above which a section is flagged, in the units of the coordinates. By default the median
        over the sections plus three robust standard deviations; use one value to compare several stacks.
    sigma : float, optional
        Blur of the cell density from which the outline is taken (default: four times the median cell spacing).

    Returns
    -------
    SurfaceJitter

    Raises
    ------
    ValueError
        If there are fewer than five sections, or z does not fit to them or does not increase strictly.

    Notes
    -----
    * The first and the last section are not tested, because a deviation there cannot be told from a stronger bend.
    * A section with missing or torn tissue also deviates, even if it is placed correctly.
    * Only the outline is tested. Jitter inside the tissue is measured by :func:`loso_divergence`.
    * A common drift of the whole stack, or a bend that was straightened, leaves no trace here.
    * Outlines are compared at the same place, so neighbouring sections must not be shifted far against each other. In simulated ellipses of
      3 x 2.2 mm, bends with up to 130 µm between neighbours had no influence; with 400 µm, a section displaced by 80 µm was missed.
    """
    coords, z = [np.asarray(c, float) for c in coords_per_section], np.asarray(z, float)
    if len(coords) < 5:
        raise ValueError(f"at least five sections are needed, got {len(coords)}")
    if z.shape != (len(coords),) or not np.all(np.diff(z) > 0):
        raise ValueError("z needs one strictly increasing value per section")
    if wavelength <= 2:
        raise ValueError("wavelength must be larger than 2 sections")
    sigma = 4.0 * float(np.median([median_spacing(c) for c in coords])) if sigma is None else sigma
    mesh = Mesh.covering(coords, sigma / 2, 3 * sigma)
    distance = np.stack([_signed_distance(c, mesh, sigma) for c in coords])

    # Pixels next to the outline of every section
    n_sections = len(coords)
    edges = [np.abs(d) < mesh.pixel_size for d in distance]
    used = np.any(edges, 0)
    course = distance[:, used].reshape(n_sections, -1)
    edge = np.stack([e[used] for e in edges])

    # Smooth course of the distance along z. Sections that stick out get less weight, so that they do not pull their neighbours along
    penalty = _roughness(z) * (2 * np.sin(np.pi / wavelength)) ** (-2 * _ORDER)
    weights = np.ones(n_sections)
    for _ in range(20):
        smoother = np.linalg.solve(np.diag(weights) + penalty, np.diag(weights))
        leverage = np.diag(smoother)
        # Difference to the expectation from the other sections only (leave-one-out)
        residual = (course - smoother @ course) / (1.0 - np.minimum(leverage, _LARGEST_LEVERAGE))[:, None]
        rms = np.array([np.sqrt(np.mean(residual[k, edge[k]] ** 2)) for k in range(n_sections)])
        reliable = np.zeros(n_sections, bool)
        reliable[1:-1] = leverage[1:-1] < _LARGEST_LEVERAGE
        typical = max(float(np.median(rms[reliable])), 0.1 * mesh.pixel_size) if reliable.any() else 1.0
        update = np.minimum(1.0, (1.5 * typical / np.maximum(rms, 1e-12)) ** 2)
        update[~reliable] = 1.0
        if np.abs(update - weights).max() < 1e-3:
            break
        weights = 0.5 * (weights + update)
    if threshold is None:
        center = float(np.median(rms[reliable]))
        threshold = center + 3 * 1.4826 * max(float(np.median(np.abs(rms[reliable] - center))), 0.1 * center)

    places = mesh.origin + mesh.pixel_size * np.argwhere(used)
    outlines = [places[edge[k]] for k in range(n_sections)]
    # Distances are positive inside, so a section sticks out where the others let expect less: their outline lies further inside
    deviations = [residual[k, edge[k]] if reliable[k] else np.full(int(edge[k].sum()), np.nan) for k in range(n_sections)]
    return SurfaceJitter(z, outlines, deviations, np.where(reliable, rms, np.nan), float(threshold), reliable)
