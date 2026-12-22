"""Prior and posterior of the displacement field."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from scipy.linalg import eigh

from ..registration._common import _alpha_from_scale, _unstack_theta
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
    """
    theme = get_theme()
    prior = np.linalg.inv(result.Sigma) - result.info
    ratio = np.maximum(eigh(result.info, 0.5 * (prior + prior.T), eigvals_only=True)[::-1], 0.0)
    share = ratio / (1 + ratio)
    rank = np.arange(1, len(share) + 1)
    return Panel([Line(rank, share, label="one direction"), Rule(result.dof, axis="x", color=theme.accent, label=f"effective parameters: {result.dof:.0f} of {len(share)}")],
                 aspect=0.6, legend="figure", x=Axis("direction (sorted)", log=True), y=Axis("share from the data", limits=(0, 1.02)))


@plot_function
def plot_posterior_correlation(result, points=None, component: int = 0, resolution: int = 300) -> list[Panel]:
    """
    Posterior correlation between the displacement at a reference point and at all other positions.

    Parameters
    ----------
    points : (R, 2) array, optional
        Reference points (default: the source cells with the smallest and the largest standard deviation).
    component : int
        Component of the displacement: 0 for x, 1 for y.
    """
    theme = get_theme()
    if points is None:
        order = np.argsort(result.disp_sd)
        points = result.source_coords[[order[int(0.01 * len(order))], order[int(0.99 * len(order))]]]
    points = np.atleast_2d(np.asarray(points, float))
    grid = displacement_grid(result, resolution=resolution)
    P = result.post_lattice.P
    S = result.Sigma[component * P:(component + 1) * P, component * P:(component + 1) * P]
    basis, reference = result.post_lattice.basis(grid["points"]), result.post_lattice.basis(points).toarray()
    variance = result.post_lattice.pointwise_variance(grid["points"], S)
    scale, panels = ColorScale(theme.diverging, -1.0, 1.0, "correlation"), []
    for i, (point, row) in enumerate(zip(points, reference)):
        values = (basis @ (S @ row)) / np.sqrt(variance * (row @ S @ row))
        values = np.where(grid["mask"], np.nan, values.reshape(grid["mask"].shape))
        sd = float(result.displacement_sd(point[None])[0])
        panels.append(Panel([Raster(values, grid["extent"], scale, "correlation"), Points(point[:1], point[1:], color="white", edge=theme.ink, edge_width=0.7, size=3.6)],
                            kind="map", title=f"reference sd {sd:.1f} µm", scalebar=None if i == 0 else 0))
    return panels


@plot_function
def plot_posterior_samples(result, n_samples: int = 3, resolution: int = 200, seed: int = 0) -> list[Panel]:
    """Random draws from the posterior, shown as their difference from the estimate. All panels are equally plausible errors."""
    rng = np.random.default_rng(seed)
    factor = np.linalg.cholesky(result.Sigma + 1e-10 * np.eye(len(result.Sigma)))
    draws = [_unstack_theta(factor @ rng.standard_normal(len(factor))) for _ in range(n_samples)]
    grids = [displacement_grid(result, resolution=resolution, lattice=result.post_lattice, theta=t) for t in draws]
    scale = _field_scale(np.concatenate([np.linalg.norm(g["disp"], axis=2)[~g["mask"]] for g in grids]), "magnitude", label="deviation (µm)")
    panels = [plot_displacement_quiver.panel(grid=g, colorscale=scale, title=f"draw {i + 1}", scale=12.0) for i, g in enumerate(grids)]
    for panel in panels[1:]:
        panel.scalebar = 0
    return panels


def _prior_draw(stencils, rng) -> np.ndarray:
    """
    Coefficients (P, 2) with precision D^T D, without the directions that have no bending energy.

    The random numbers are drawn per stencil: L^+ D^T xi has the covariance L^+ for L = D^T D. Unlike random weights of
    eigenvectors, which are not unique, the result does not depend on the linear algebra library.
    """
    noise = stencils.T @ rng.standard_normal((stencils.shape[0], 2))
    return np.linalg.pinv((stencils.T @ stencils).toarray(), rcond=1e-9, hermitian=True) @ noise


def without_affine(lattice, theta, coords) -> np.ndarray:
    """Coefficients of a field minus the affine map that fits it best on the cells (cubic B-splines contain affine maps exactly)."""
    design = np.c_[coords, np.ones(len(coords))]
    affine = np.linalg.lstsq(design, lattice.displacement(coords, theta), rcond=None)[0]
    return theta - np.c_[lattice.nodes, np.ones(lattice.P)] @ affine


@plot_function
def plot_prior_samples(lattice, coords, scales: Sequence[float] = (0.003, 0.01, 0.03), extent: float | None = None, seed: int = 0) -> list[Panel]:
    """
    A regular grid displaced by a random field from the smoothness prior: what a value of ``deformation_scale`` means.

    The affine part, which the bending energy does not penalise, is left out. The same random numbers are used in all
    panels, so only the size of the deformation changes.
    """
    coords = np.asarray(coords, float)
    extent = extent or float((coords.max(0) - coords.min(0)).max())
    stencils, _ = lattice.bending_stencils()
    unit = without_affine(lattice, _prior_draw(stencils, np.random.default_rng(seed)), coords)
    panels = []
    for i, s in enumerate(scales):
        theta = unit / np.sqrt(_alpha_from_scale(lattice.P, extent, s))
        panels.append(Panel([grid_lines(coords, lattice, theta)], kind="map", title=f"<i>s</i> = {s:g}", scalebar=None if i == 0 else 0))
    return panels
