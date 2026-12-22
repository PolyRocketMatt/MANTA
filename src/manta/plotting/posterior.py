"""Prior and posterior of the displacement field."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from scipy.linalg import eigh

from ..registration._common import _smoothness_from_scale, _unstack_coefficients
from ._figure import plot_function
from ._marks import Axis, ColorScale, Line, Panel, Points, Raster, Rule
from ._theme import get_theme
from .displacement import _field_scale, displacement_grid, grid_lines, plot_displacement_quiver


__all__ = ["plot_information_spectrum", "plot_posterior_correlation", "plot_posterior_samples", "plot_prior_samples"]


@plot_function
def plot_information_spectrum(result) -> Panel:
    """
    Share of the information that comes from the data, for every independent direction of the parameter space.

    One: determined by the data; zero: determined by the prior. The sum is ``result.dof``, the effective number of
    parameters. The directions are the generalised eigenvectors of the data information and the prior precision.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose posterior is shown.
    """
    theme = get_theme()
    prior_precision = np.linalg.inv(result.posterior_covariance) - result.information
    ratio = np.maximum(eigh(result.information, 0.5 * (prior_precision + prior_precision.T), eigvals_only=True)[::-1], 0.0)
    share = ratio / (1 + ratio)
    rank = np.arange(1, len(share) + 1)
    return Panel([Line(rank, share, label="one direction"), Rule(result.dof, axis="x", color=theme.accent, label=f"effective parameters: {result.dof:.0f} of {len(share)}")],
                 aspect=0.6, legend="figure", x=Axis("direction (sorted)", log=True), y=Axis("share from the data", limits=(0, 1.02)))


@plot_function
def plot_posterior_correlation(result, points=None, component: int = 0, resolution: int = 300) -> list[Panel]:
    """
    Posterior correlation between the displacement at a reference point and at all other positions.

    High values mark tissue that moves together with the reference point if the estimate is wrong.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose posterior is shown.
    points : (n_points, 2) array, optional
        Reference points, one panel each (default: a source cell with a small and one with a large standard deviation,
        the 1 % and 99 % quantiles).
    component : int
        Component of the displacement: 0 for x, 1 for y.
    resolution : int
        Number of grid points along the longer side.
    """
    theme = get_theme()
    if points is None:
        order = np.argsort(result.cell_displacement_sd)
        points = result.source_coords[[order[int(0.01 * len(order))], order[int(0.99 * len(order))]]]
    points = np.atleast_2d(np.asarray(points, float))
    grid = displacement_grid(result, resolution=resolution)
    lattice = result.posterior_lattice
    block = slice(component * lattice.n_control, (component + 1) * lattice.n_control)
    covariance = result.posterior_covariance[block, block]
    grid_basis, reference_basis = lattice.basis(grid["points"]), lattice.basis(points).toarray()
    variance = lattice.pointwise_variance(grid["points"], covariance)
    scale, panels = ColorScale(theme.diverging, -1.0, 1.0, "correlation"), []
    for i, (point, weights) in enumerate(zip(points, reference_basis)):
        correlation = (grid_basis @ (covariance @ weights)) / np.sqrt(variance * (weights @ covariance @ weights))
        correlation = np.where(grid["mask"], np.nan, correlation.reshape(grid["mask"].shape))
        sd = float(result.displacement_sd(point[None])[0])
        panels.append(Panel([Raster(correlation, grid["extent"], scale, "correlation"),
                             Points(point[:1], point[1:], color="white", edge=theme.ink, edge_width=0.7, size=3.6)],
                            kind="map", title=f"reference sd {sd:.1f} µm", scalebar=None if i == 0 else 0))
    return panels


@plot_function
def plot_posterior_samples(result, n_samples: int = 3, resolution: int = 200, seed: int = 0) -> list[Panel]:
    """
    Random draws from the posterior, shown as their difference from the estimate.

    All panels are equally plausible errors of the estimated field. The arrows are twelve times longer than the deviation.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose posterior is shown.
    n_samples : int
        Number of draws, one panel each.
    resolution : int
        Number of grid points along the longer side.
    seed : int
        Seed of the draws.
    """
    rng = np.random.default_rng(seed)
    factor = np.linalg.cholesky(result.posterior_covariance + 1e-10 * np.eye(len(result.posterior_covariance)))
    draws = [_unstack_coefficients(factor @ rng.standard_normal(len(factor))) for _ in range(n_samples)]
    grids = [displacement_grid(result, resolution=resolution, lattice=result.posterior_lattice, coefficients=draw) for draw in draws]
    scale = _field_scale(np.concatenate([np.linalg.norm(grid["displacement"], axis=2)[~grid["mask"]] for grid in grids]), "magnitude", label="deviation (µm)")
    panels = [plot_displacement_quiver.panel(grid=grid, scale=scale, title=f"draw {i + 1}", arrow_scale=12.0) for i, grid in enumerate(grids)]
    for panel in panels[1:]:
        panel.scalebar = 0
    return panels


def _prior_draw(stencils, rng) -> np.ndarray:
    """
    Coefficients (n_control, 2) with precision D^T D (D: ``stencils``), without the directions that have no bending energy.

    The random numbers are drawn per stencil: L^+ D^T xi has the covariance L^+ for L = D^T D. Unlike random weights of
    eigenvectors, which are not unique, the result does not depend on the linear algebra library.
    """
    noise = stencils.T @ rng.standard_normal((stencils.shape[0], 2))
    return np.linalg.pinv((stencils.T @ stencils).toarray(), rcond=1e-9, hermitian=True) @ noise


def without_affine(lattice, coefficients, coords) -> np.ndarray:
    """Coefficients of a field minus the affine map that fits it best on the cells (cubic B-splines contain affine maps exactly)."""
    design = np.c_[coords, np.ones(len(coords))]
    affine = np.linalg.lstsq(design, lattice.displacement(coords, coefficients), rcond=None)[0]
    return coefficients - np.c_[lattice.nodes, np.ones(lattice.n_control)] @ affine


@plot_function
def plot_prior_samples(lattice, coords, deformation_scales: Sequence[float] = (0.003, 0.01, 0.03), extent: float | None = None, seed: int = 0) -> list[Panel]:
    """
    A regular grid displaced by a random field from the smoothness prior: what a value of ``deformation_scale`` means.

    The affine part, which the bending energy does not penalise, is left out. The same random numbers are used in all
    panels, so only the size of the deformation changes.

    Parameters
    ----------
    lattice : Lattice
        Lattice of the displacement field, e.g. ``result.lattice``.
    coords : (n_cells, 2) array
        Cells that define the tissue.
    deformation_scales : sequence of float
        Values of ``PairwiseConfig.deformation_scale``, one panel each.
    extent : float, optional
        Extent of the tissue to which the values refer (default: the longer side of ``coords``).
    seed : int
        Seed of the random field.
    """
    coords = np.asarray(coords, float)
    extent = extent or float((coords.max(0) - coords.min(0)).max())
    stencils, _ = lattice.bending_stencils()
    unit_field = without_affine(lattice, _prior_draw(stencils, np.random.default_rng(seed)), coords)
    panels = []
    for i, deformation_scale in enumerate(deformation_scales):
        coefficients = unit_field / np.sqrt(_smoothness_from_scale(lattice.n_control, extent, deformation_scale))
        panels.append(Panel([grid_lines(coords, lattice, coefficients)], kind="map", title=f"<i>s</i> = {deformation_scale:g}", scalebar=None if i == 0 else 0))
    return panels
