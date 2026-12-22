"""Displacement fields: components, control points, deformed grid, local area change and uncertainty."""
from __future__ import annotations

from typing import Callable

import numpy as np

from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..core.graph import median_spacing
from ._cells import cell_points
from ._figure import plot_function
from ._marks import Arrows, Axis, Bars, ColorScale, Line, Panel, Points, Raster, Rule
from ._theme import get_theme


__all__ = ["displacement_grid", "affine_part", "plot_displacement_heatmap", "plot_displacement_quiver", "plot_jacobian", "plot_displacement_sd",
           "plot_control_points", "plot_deformed_grid", "plot_affine_split", "plot_displacement_distribution", "plot_field_levels"]


def displacement_grid(result=None, coords=None, resolution: int = 300, mask_factor: float = 6.0, lattice=None, theta=None) -> dict:
    """
    Evaluate a displacement field on a regular grid covering the tissue.

    Parameters
    ----------
    result : NonRigidAlignment, optional
        Its source cells define the tissue unless ``coords`` is given.
    resolution : int
        Number of grid points along the longer side.
    mask_factor : float
        Grid points farther than ``mask_factor`` x the cell spacing from any cell count as outside the tissue.
    lattice, theta : optional
        Another field, e.g. a stack correction ``stack.lattice, stack.u[k]``.

    Returns
    -------
    dict with ``x``, ``y`` (1D), ``points`` (G, 2), ``disp`` (ny, nx, 2), ``mask`` (ny, nx; True outside the tissue),
    ``extent`` (outer edges) and ``step``.
    """
    coords = np.asarray(result.source_coords if coords is None else coords, float)
    lattice = result.lattice if lattice is None else lattice
    theta = result.theta if theta is None else theta
    low, high = coords.min(0), coords.max(0)
    step = float((high - low).max() / resolution)
    x, y = np.arange(low[0], high[0] + step, step), np.arange(low[1], high[1] + step, step)
    gx, gy = np.meshgrid(x, y)
    points = np.c_[gx.ravel(), gy.ravel()]
    distance, _ = cKDTree(coords).query(points)
    mask = (distance > mask_factor * median_spacing(coords)).reshape(gx.shape)
    return dict(x=x, y=y, points=points, disp=lattice.displacement(points, theta).reshape(gx.shape + (2,)), mask=mask,
                extent=(x[0] - step / 2, x[-1] + step / 2, y[0] - step / 2, y[-1] + step / 2), step=step)


def affine_part(points, displacement) -> np.ndarray:
    """Least-squares affine map fitted to a displacement, evaluated at the same points."""
    design = np.c_[np.asarray(points, float), np.ones(len(points))]
    return design @ np.linalg.lstsq(design, np.asarray(displacement, float), rcond=None)[0]


_COMPONENTS = {"magnitude": "|<b>d</b>| (µm)", "x": "<i>d</i><sub>x</sub> (µm)", "y": "<i>d</i><sub>y</sub> (µm)", "angle": "direction (°)"}


def _component(displacement: np.ndarray, component: str) -> np.ndarray:
    if component == "magnitude":
        return np.linalg.norm(displacement, axis=-1)
    if component in ("x", "y"):
        return displacement[..., "xy".index(component)]
    if component == "angle":
        return np.degrees(np.arctan2(displacement[..., 1], displacement[..., 0]))
    raise ValueError("component must be 'magnitude', 'x', 'y' or 'angle'")


def _field_scale(values, component: str, cmap=None, vmax=None, label=None) -> ColorScale:
    theme, label = get_theme(), label or _COMPONENTS[component]
    if component == "angle":
        return ColorScale(cmap or theme.cyclic, -180.0, 180.0, label, ticks=(-180, -90, 0, 90, 180))
    if component == "magnitude":
        return ColorScale.of(values, cmap or theme.sequential, label, vmin=0.0, vmax=vmax)
    return ColorScale.of(values, cmap or theme.diverging, label, vmax=vmax, center=0.0)


def _masked(values, grid) -> np.ndarray:
    return np.where(grid["mask"], np.nan, values)


@plot_function
def plot_displacement_heatmap(result=None, component: str = "magnitude", resolution: int = 300, cmap: str | None = None,
                              vmax: float | None = None, title: str | None = None, grid: dict | None = None, coords=None, lattice=None,
                              theta=None, colorbar: bool = True, scale: ColorScale | None = None) -> Panel:
    """
    Displacement field as an image.

    Parameters
    ----------
    component : {"magnitude", "x", "y", "angle"}
        Signed components use a diverging colour map centred at zero.
    grid : dict, optional
        Output of :func:`displacement_grid`, to avoid computing it again.
    lattice, theta, coords : optional
        Another field on the tissue ``coords``.
    scale : ColorScale, optional
        Scale shared with other panels.
    """
    grid = grid or displacement_grid(result, coords=coords, resolution=resolution, lattice=lattice, theta=theta)
    values = _masked(_component(grid["disp"], component), grid)
    scale = scale or _field_scale(values, component, cmap, vmax)
    return Panel([Raster(values, grid["extent"], scale, _COMPONENTS[component].split(" (")[0])], kind="map", title=title or "", colorbar=colorbar)


def _arrows(grid: dict, every: int, scale: float, color: str, label: str | None = None, displacement=None, width: float = 0.7) -> Arrows:
    start = every // 2
    pick = (slice(start, None, every), slice(start, None, every))
    gx, gy = np.meshgrid(grid["x"], grid["y"])
    keep = ~grid["mask"][pick]
    d = (grid["disp"] if displacement is None else displacement)[pick][keep]
    return Arrows(gx[pick][keep], gy[pick][keep], scale * d[:, 0], scale * d[:, 1], color, width=width, label=label,
                  hover={"d_x (µm)": d[:, 0], "d_y (µm)": d[:, 1], "|d| (µm)": np.hypot(d[:, 0], d[:, 1])})


@plot_function
def plot_displacement_quiver(result=None, every: int | None = None, scale: float = 1.0, reference: Callable | None = None,
                             background: str | None = "magnitude", resolution: int = 300, title: str | None = None, color: str | None = None,
                             reference_color: str | None = None, grid: dict | None = None, colorscale: ColorScale | None = None,
                             colorbar: bool = True) -> Panel:
    """
    Arrows of the displacement field, optionally over an image and with a reference field.

    Parameters
    ----------
    every : int, optional
        One arrow per ``every`` grid points (default: about 15 arrows along the longer side).
    scale : float
        Length of the arrows relative to the true displacement.
    reference : callable, optional
        ``f(points) -> (G, 2)``, a displacement to compare with, drawn in grey.
    background : {"magnitude", "x", "y", None}
    """
    theme = get_theme()
    grid = grid or displacement_grid(result, resolution=resolution)
    every = every or max(1, max(len(grid["x"]), len(grid["y"])) // 15)
    panel = Panel(kind="map", title=title or "", colorbar=colorbar)
    if background:
        panel = plot_displacement_heatmap.panel(component=background, grid=grid, title=title, scale=colorscale, colorbar=colorbar)
    if reference is not None:
        true = np.asarray(reference(grid["points"])).reshape(grid["disp"].shape)
        panel.marks.append(_arrows(grid, every, scale, reference_color or theme.context, "reference", true))
    panel.marks.append(_arrows(grid, every, scale, color or ("white" if background else theme.primary), "MANTA" if reference is not None else None))
    if reference is None:
        panel.legend = None
    return panel


@plot_function
def plot_jacobian(result, resolution: int = 300, title: str | None = None, vrange: float | None = None) -> Panel:
    """Local change of area, det(I + ∇d): below one compression, above one expansion, below zero a fold."""
    grid = displacement_grid(result, resolution=resolution)
    values = _masked(result.lattice.jacobian_det(grid["points"], result.theta).reshape(grid["mask"].shape), grid)
    scale = ColorScale.of(values, get_theme().diverging, "area ratio", vmax=None if vrange is None else 1.0 + vrange, center=1.0)
    return Panel([Raster(values, grid["extent"], scale, "area ratio")], kind="map", title=title or "")


@plot_function
def plot_displacement_sd(result, resolution: int = 300, title: str | None = None, vmax: float | None = None) -> Panel:
    """Posterior standard deviation of the displacement (root mean square of both components)."""
    grid = displacement_grid(result, resolution=resolution)
    values = _masked(result.displacement_sd(grid["points"]).reshape(grid["mask"].shape), grid)
    scale = ColorScale.of(values, get_theme().uncertainty, "posterior sd (µm)", vmin=0.0, vmax=vmax)
    return Panel([Raster(values, grid["extent"], scale, "sd (µm)")], kind="map", title=title or "")


@plot_function
def plot_control_points(result=None, lattice=None, theta=None, coords=None, scale: float = 1.0, margin: float = 0.12, title: str | None = None) -> Panel:
    """
    The parameters of the field: the displacement of every control point of the B-spline lattice.

    Control points outside the tissue are not constrained by cells and follow the smoothness prior; those farther away
    than ``margin`` x the extent of the tissue are left out.
    """
    theme = get_theme()
    lattice = result.lattice if lattice is None else lattice
    theta = np.asarray(result.theta if theta is None else theta, float)
    coords = result.source_coords if coords is None else coords
    coords = np.asarray(coords, float)
    reach = margin * (coords.max(0) - coords.min(0)).max()
    near = ((lattice.nodes > coords.min(0) - reach) & (lattice.nodes < coords.max(0) + reach)).all(1)
    nodes, theta, number = lattice.nodes[near], theta[near], np.flatnonzero(near)
    length = np.linalg.norm(theta, axis=1)
    values = ColorScale.of(length, theme.sequential, "|<b>θ</b>| (µm)", vmin=0.0)
    return Panel([cell_points(coords, color=theme.faint),
                  Arrows(nodes[:, 0], nodes[:, 1], scale * theta[:, 0], scale * theta[:, 1], theme.ink, width=0.5,
                         hover={"θ_x (µm)": theta[:, 0], "θ_y (µm)": theta[:, 1]}),
                  Points(nodes[:, 0], nodes[:, 1], values=length, scale=values, size=2.4, hover={"node": number, "|θ| (µm)": length})],
                 kind="map", title=title or "")


@plot_function
def plot_deformed_grid(result, n_lines: int = 26, exaggeration: float = 1.0, title: str | None = None, theta=None, lattice=None) -> Panel:
    """
    A regular grid on the source section after the displacement.

    Parameters
    ----------
    n_lines : int
        Grid lines along the longer side.
    exaggeration : float
        Factor on the displacement, to make small deformations visible.
    """
    lattice, theta = lattice or result.lattice, result.theta if theta is None else theta
    return Panel([grid_lines(result.source_coords, lattice, theta, n_lines, exaggeration)], kind="map", title=title or "")


def grid_lines(coords, lattice, theta, n_lines: int = 26, exaggeration: float = 1.0) -> Line:
    """Lines of a regular grid over the tissue, moved by a displacement field."""
    low, high = coords.min(0), coords.max(0)
    spacing = (high - low).max() / n_lines
    tree, reach = cKDTree(coords), 6 * median_spacing(coords)
    paths = []
    for axis in (0, 1):
        fine = np.arange(low[1 - axis], high[1 - axis], spacing / 8)
        for value in np.arange(low[axis] + spacing / 2, high[axis], spacing):
            line = np.empty((len(fine), 2))
            line[:, axis], line[:, 1 - axis] = value, fine
            moved = line + exaggeration * lattice.displacement(line, theta)
            moved[tree.query(line)[0] > reach] = np.nan
            paths += [moved, np.full((1, 2), np.nan)]
    path = np.concatenate(paths)
    return Line(path[:, 0], path[:, 1], color=get_theme().primary, width=0.5)


@plot_function
def plot_affine_split(result, resolution: int = 300, arrow_scale: float = 1.0) -> list[Panel]:
    """The field split into its best affine map and the local remainder, on separate colour scales."""
    grid = displacement_grid(result, resolution=resolution)
    inside = ~grid["mask"].ravel()
    d = grid["disp"].reshape(-1, 2)
    design = np.c_[grid["points"], np.ones(len(d))]
    affine = (design @ np.linalg.lstsq(design[inside], d[inside], rcond=None)[0]).reshape(grid["disp"].shape)
    panels = []
    for title, part in (("affine part", affine), ("local part", grid["disp"] - affine)):
        panels.append(plot_displacement_quiver.panel(grid=dict(grid, disp=part), title=title, scale=arrow_scale))
    return panels


@plot_function
def plot_displacement_distribution(result, bins: int = 60) -> Panel:
    """Distribution of the length of the displacement over the source cells: whole field and part that no affine map explains."""
    theme = get_theme()
    d = result.displacement()
    local = d - affine_part(result.source_coords, d)
    top = np.linalg.norm(d, axis=1).max()
    panel = Panel(aspect=0.6, legend="auto", x=Axis("|<b>d</b>| (µm)", limits=(0, top)), y=Axis("share of cells (%)"))
    edges = np.linspace(0, top, bins + 1)
    for values, color, label in ((local, theme.accent, "local part"), (d, theme.primary, "whole field")):
        length = np.linalg.norm(values, axis=1)
        share = 100 * np.histogram(length, edges)[0] / len(length)
        panel.marks += [Line(np.repeat(edges, 2)[1:-1], np.repeat(share, 2), color=color, label=label),
                        Rule(float(np.median(length)), axis="x", color=color)]
    panel.y.limits = (0, 1.08 * max(float(np.max(m.y)) for m in panel.marks if isinstance(m, Line)))
    return panel


@plot_function
def plot_field_levels(snapshots, result, resolution: int = 200, arrow_scale: float = 2.0) -> list[list[Panel]]:
    """
    Build-up of the field: total displacement after every level (top) and the change made by each level (bottom).

    Parameters
    ----------
    snapshots : list of (stage, step, lattice, theta)
        Collected with ``callback`` of :func:`manta.align_non_rigid`; the levels of the image stage are used, followed
        by the final field.
    """
    levels = [("affine" if s[0] == "affine" else f"level {i + 1}", s[2], s[3]) for i, s in enumerate(s for s in snapshots if s[0] in ("affine", "image"))]
    levels.append(("point stage", result.lattice, result.theta))
    grids = [displacement_grid(result, resolution=resolution, lattice=l, theta=t) for _, l, t in levels]
    changes = [g["disp"] - (grids[i - 1]["disp"] if i else 0) for i, g in enumerate(grids)]
    inside = ~grids[0]["mask"]
    total = _field_scale(np.linalg.norm(grids[-1]["disp"], axis=2)[inside], "magnitude")
    step = _field_scale(np.concatenate([np.linalg.norm(c, axis=2)[inside] for c in changes[1:]]), "magnitude", label="|Δ<b>d</b>| (µm)")
    top = [plot_displacement_quiver.panel(grid=g, colorscale=total, title=name, scale=arrow_scale, every=resolution // 9) for g, (name, _, _) in zip(grids, levels)]
    bottom: list = [None] + [plot_displacement_heatmap.panel(grid=dict(g, disp=c), scale=step) for g, c in zip(grids[1:], changes[1:])]
    for i, panel in enumerate([*top, *bottom[1:]]):
        panel.scalebar = None if i == 0 else 0
    top[0].row_label, bottom[1].row_label = "field", "change"
    return [top, bottom]
