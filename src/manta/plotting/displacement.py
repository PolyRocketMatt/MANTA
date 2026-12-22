"""Displacement fields: components, control points, deformed grid, local area change and uncertainty."""
from __future__ import annotations

from typing import Callable

import numpy as np

from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..core.graph import median_spacing
from ._cells import cell_points
from ._figure import plot_function
from ._marks import Arrows, Axis, ColorScale, Line, Panel, Points, Raster, Rule
from ._theme import get_theme


__all__ = ["displacement_grid", "affine_part", "plot_displacement_heatmap", "plot_displacement_quiver", "plot_jacobian", "plot_displacement_sd",
           "plot_control_points", "plot_deformed_grid", "plot_affine_split", "plot_displacement_distribution", "plot_field_levels"]


def displacement_grid(result=None, coords=None, resolution: int = 300, mask_factor: float = 6.0, lattice=None, coefficients=None) -> dict:
    """
    Evaluate a displacement field on a regular grid covering the tissue.

    Parameters
    ----------
    result : NonRigidAlignment, optional
        Registration whose field is evaluated. Not needed if ``coords``, ``lattice`` and ``coefficients`` are given.
    coords : (n_cells, 2) array, optional
        Cells that define the tissue (default: the source cells of ``result``).
    resolution : int
        Number of grid points along the longer side.
    mask_factor : float
        Grid points farther than ``mask_factor`` x the cell spacing from any cell count as outside the tissue.
    lattice : Lattice, optional
        Lattice of another field, e.g. ``stack.lattice``.
    coefficients : (n_control, 2) array, optional
        Coefficients of another field, e.g. ``stack.artefact_fields[k]``.

    Returns
    -------
    dict
        ``x`` (nx,) and ``y`` (ny,), the grid positions; ``points`` (nx * ny, 2), all grid points;
        ``displacement`` (ny, nx, 2); ``mask`` (ny, nx), True outside the tissue; ``extent`` (x0, x1, y0, y1), the
        outer edges; ``step``, the distance between grid points.
    """
    coords = np.asarray(result.source_coords if coords is None else coords, float)
    lattice = result.lattice if lattice is None else lattice
    coefficients = result.coefficients if coefficients is None else coefficients
    low, high = coords.min(0), coords.max(0)
    step = float((high - low).max() / resolution)
    x, y = np.arange(low[0], high[0] + step, step), np.arange(low[1], high[1] + step, step)
    grid_x, grid_y = np.meshgrid(x, y)
    points = np.c_[grid_x.ravel(), grid_y.ravel()]
    distance, _ = cKDTree(coords).query(points)
    mask = (distance > mask_factor * median_spacing(coords)).reshape(grid_x.shape)
    return dict(x=x, y=y, points=points, displacement=lattice.displacement(points, coefficients).reshape(grid_x.shape + (2,)), mask=mask,
                extent=(x[0] - step / 2, x[-1] + step / 2, y[0] - step / 2, y[-1] + step / 2), step=step)


def affine_part(points, displacement) -> np.ndarray:
    """
    Least-squares affine map fitted to a displacement, evaluated at the same points.

    Parameters
    ----------
    points : (n_points, 2) array
        Positions at which the displacement is known.
    displacement : (n_points, 2) array
        Displacement at these positions.

    Returns
    -------
    (n_points, 2) array
        Displacement of the fitted affine map.
    """
    design = np.c_[np.asarray(points, float), np.ones(len(points))]
    return design @ np.linalg.lstsq(design, np.asarray(displacement, float), rcond=None)[0]


_COMPONENTS = {"magnitude": "|<b>d</b>| (µm)", "x": "<i>d</i><sub>x</sub> (µm)", "y": "<i>d</i><sub>y</sub> (µm)", "angle": "direction (°)"}


def _component(displacement: np.ndarray, component: str) -> np.ndarray:
    """Length, one coordinate or direction of a displacement."""
    if component == "magnitude":
        return np.linalg.norm(displacement, axis=-1)
    if component in ("x", "y"):
        return displacement[..., "xy".index(component)]
    if component == "angle":
        return np.degrees(np.arctan2(displacement[..., 1], displacement[..., 0]))
    raise ValueError("component must be 'magnitude', 'x', 'y' or 'angle'")


def _field_scale(values, component: str, cmap=None, vmax=None, label=None) -> ColorScale:
    """Colour scale that suits a component of the displacement."""
    theme, label = get_theme(), label or _COMPONENTS[component]
    if component == "angle":
        return ColorScale(cmap or theme.cyclic, -180.0, 180.0, label, ticks=(-180, -90, 0, 90, 180))
    if component == "magnitude":
        return ColorScale.of(values, cmap or theme.sequential, label, vmin=0.0, vmax=vmax)
    return ColorScale.of(values, cmap or theme.diverging, label, vmax=vmax, center=0.0)


def _masked(values, grid) -> np.ndarray:
    """Values on the grid with NaN outside the tissue."""
    return np.where(grid["mask"], np.nan, values)


@plot_function
def plot_displacement_heatmap(result=None, component: str = "magnitude", resolution: int = 300, cmap: str | None = None,
                              vmax: float | None = None, title: str | None = None, grid: dict | None = None, coords=None, lattice=None,
                              coefficients=None, colorbar: bool = True, scale: ColorScale | None = None) -> Panel:
    """
    Displacement field as an image.

    Parameters
    ----------
    result : NonRigidAlignment, optional
        Registration whose field is shown. Not needed if ``grid``, or ``coords``, ``lattice`` and ``coefficients`` are given.
    component : {"magnitude", "x", "y", "angle"}
        Length, one coordinate (diverging colour map centred at zero) or direction in degrees (cyclic colour map).
    resolution : int
        Number of grid points along the longer side.
    cmap : str, optional
        Matplotlib colour map (default: chosen by ``component``).
    vmax : float, optional
        Upper limit of the colours in µm (default: from the data); not used for "angle".
    title : str, optional
        Title of the panel.
    grid : dict, optional
        Output of :func:`displacement_grid`, to avoid computing it again.
    coords, lattice, coefficients : optional
        Another field on the tissue ``coords``, see :func:`displacement_grid`.
    colorbar : bool
        Draw the colour bar.
    scale : ColorScale, optional
        Scale shared with other panels (replaces ``cmap`` and ``vmax``).
    """
    grid = grid or displacement_grid(result, coords=coords, resolution=resolution, lattice=lattice, coefficients=coefficients)
    values = _masked(_component(grid["displacement"], component), grid)
    scale = scale or _field_scale(values, component, cmap, vmax)
    return Panel([Raster(values, grid["extent"], scale, _COMPONENTS[component].split(" (")[0])], kind="map", title=title or "", colorbar=colorbar)


def _arrows(grid: dict, every: int, arrow_scale: float, color: str, label: str | None = None, displacement=None, width: float = 0.7) -> Arrows:
    """Arrows at every ``every``-th grid point inside the tissue."""
    start = every // 2
    chosen = (slice(start, None, every), slice(start, None, every))
    grid_x, grid_y = np.meshgrid(grid["x"], grid["y"])
    inside = ~grid["mask"][chosen]
    shown = (grid["displacement"] if displacement is None else displacement)[chosen][inside]
    return Arrows(grid_x[chosen][inside], grid_y[chosen][inside], arrow_scale * shown[:, 0], arrow_scale * shown[:, 1], color, width=width, label=label,
                  hover={"d_x (µm)": shown[:, 0], "d_y (µm)": shown[:, 1], "|d| (µm)": np.hypot(shown[:, 0], shown[:, 1])})


@plot_function
def plot_displacement_quiver(result=None, every: int | None = None, arrow_scale: float = 1.0, reference: Callable | None = None,
                             background: str | None = "magnitude", resolution: int = 300, title: str | None = None, color: str | None = None,
                             reference_color: str | None = None, grid: dict | None = None, scale: ColorScale | None = None,
                             colorbar: bool = True) -> Panel:
    """
    Arrows of the displacement field, optionally over an image and with a reference field.

    Parameters
    ----------
    result : NonRigidAlignment, optional
        Registration whose field is shown. Not needed if ``grid`` is given.
    every : int, optional
        One arrow per ``every`` grid points (default: about 15 arrows along the longer side).
    arrow_scale : float
        Length of the arrows relative to the true displacement.
    reference : callable, optional
        ``f(points) -> (n_points, 2)``, a displacement to compare with, drawn in grey.
    background : {"magnitude", "x", "y", "angle"} or None
        Component shown as an image below the arrows; None for no image.
    resolution : int
        Number of grid points along the longer side.
    title : str, optional
        Title of the panel.
    color, reference_color : str, optional
        Colours of the arrows and of the reference arrows.
    grid : dict, optional
        Output of :func:`displacement_grid`, to avoid computing it again.
    scale : ColorScale, optional
        Colour scale of the background shared with other panels.
    colorbar : bool
        Draw the colour bar of the background.
    """
    theme = get_theme()
    grid = grid or displacement_grid(result, resolution=resolution)
    every = every or max(1, max(len(grid["x"]), len(grid["y"])) // 15)
    panel = Panel(kind="map", title=title or "", colorbar=colorbar)
    if background:
        panel = plot_displacement_heatmap.panel(component=background, grid=grid, title=title, scale=scale, colorbar=colorbar)
    if reference is not None:
        reference_displacement = np.asarray(reference(grid["points"])).reshape(grid["displacement"].shape)
        panel.marks.append(_arrows(grid, every, arrow_scale, reference_color or theme.context, "reference", reference_displacement))
    panel.marks.append(_arrows(grid, every, arrow_scale, color or ("white" if background else theme.primary), "MANTA" if reference is not None else None))
    if reference is None:
        panel.legend = None
    return panel


@plot_function
def plot_jacobian(result, resolution: int = 300, title: str | None = None, vrange: float | None = None) -> Panel:
    """
    Local change of area, det(I + ∇d): below one compression, above one expansion, below zero a fold.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose field is shown.
    resolution : int
        Number of grid points along the longer side.
    title : str, optional
        Title of the panel.
    vrange : float, optional
        The colours cover 1 - ``vrange`` to 1 + ``vrange`` (default: from the data).
    """
    grid = displacement_grid(result, resolution=resolution)
    values = _masked(result.lattice.jacobian_det(grid["points"], result.coefficients).reshape(grid["mask"].shape), grid)
    scale = ColorScale.of(values, get_theme().diverging, "area ratio", vmax=None if vrange is None else 1.0 + vrange, center=1.0)
    return Panel([Raster(values, grid["extent"], scale, "area ratio")], kind="map", title=title or "")


@plot_function
def plot_displacement_sd(result, resolution: int = 300, title: str | None = None, vmax: float | None = None) -> Panel:
    """
    Posterior standard deviation of the displacement (root mean square of both components).

    High values mark regions in which few or ambiguous matches determine the field, such as holes and the tissue border.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose uncertainty is shown.
    resolution : int
        Number of grid points along the longer side.
    title : str, optional
        Title of the panel.
    vmax : float, optional
        Upper limit of the colours in µm (default: from the data).
    """
    grid = displacement_grid(result, resolution=resolution)
    values = _masked(result.displacement_sd(grid["points"]).reshape(grid["mask"].shape), grid)
    scale = ColorScale.of(values, get_theme().uncertainty, "posterior sd (µm)", vmin=0.0, vmax=vmax)
    return Panel([Raster(values, grid["extent"], scale, "sd (µm)")], kind="map", title=title or "")


@plot_function
def plot_control_points(result=None, lattice=None, coefficients=None, coords=None, arrow_scale: float = 1.0, margin: float = 0.12,
                        title: str | None = None) -> Panel:
    """
    The parameters of the field: the coefficient vector of every control point of the B-spline lattice.

    Control points outside the tissue are not constrained by cells and follow the smoothness prior.

    Parameters
    ----------
    result : NonRigidAlignment, optional
        Registration whose field is shown. Not needed if ``lattice``, ``coefficients`` and ``coords`` are given.
    lattice : Lattice, optional
        Lattice of another field.
    coefficients : (n_control, 2) array, optional
        Coefficients of another field.
    coords : (n_cells, 2) array, optional
        Cells drawn in the background (default: the source cells of ``result``).
    arrow_scale : float
        Length of the arrows relative to the coefficients.
    margin : float
        Control points farther from the tissue than ``margin`` x its extent are left out.
    title : str, optional
        Title of the panel.
    """
    theme = get_theme()
    lattice = result.lattice if lattice is None else lattice
    coefficients = np.asarray(result.coefficients if coefficients is None else coefficients, float)
    coords = result.source_coords if coords is None else coords
    coords = np.asarray(coords, float)
    reach = margin * (coords.max(0) - coords.min(0)).max()
    near = ((lattice.nodes > coords.min(0) - reach) & (lattice.nodes < coords.max(0) + reach)).all(1)
    nodes, coefficients, node_index = lattice.nodes[near], coefficients[near], np.flatnonzero(near)
    length = np.linalg.norm(coefficients, axis=1)
    scale = ColorScale.of(length, theme.sequential, "|<b>θ</b>| (µm)", vmin=0.0)
    return Panel([cell_points(coords, color=theme.faint),
                  Arrows(nodes[:, 0], nodes[:, 1], arrow_scale * coefficients[:, 0], arrow_scale * coefficients[:, 1], theme.ink, width=0.5,
                         hover={"θ_x (µm)": coefficients[:, 0], "θ_y (µm)": coefficients[:, 1]}),
                  Points(nodes[:, 0], nodes[:, 1], values=length, scale=scale, size=2.4, hover={"node": node_index, "|θ| (µm)": length})],
                 kind="map", title=title or "")


@plot_function
def plot_deformed_grid(result, n_lines: int = 26, exaggeration: float = 1.0, title: str | None = None, coefficients=None, lattice=None) -> Panel:
    """
    A regular grid on the source section after the displacement.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose field moves the grid.
    n_lines : int
        Grid lines along the longer side.
    exaggeration : float
        Factor on the displacement, to make small deformations visible.
    title : str, optional
        Title of the panel.
    coefficients : (n_control, 2) array, optional
        Coefficients of another field on the source section.
    lattice : Lattice, optional
        Lattice of another field on the source section.
    """
    lattice, coefficients = lattice or result.lattice, result.coefficients if coefficients is None else coefficients
    return Panel([grid_lines(result.source_coords, lattice, coefficients, n_lines, exaggeration)], kind="map", title=title or "")


def grid_lines(coords, lattice, coefficients, n_lines: int = 26, exaggeration: float = 1.0) -> Line:
    """Lines of a regular grid over the tissue, moved by a displacement field."""
    low, high = coords.min(0), coords.max(0)
    spacing = (high - low).max() / n_lines
    tree, reach = cKDTree(coords), 6 * median_spacing(coords)
    paths = []
    for axis in (0, 1):
        along = np.arange(low[1 - axis], high[1 - axis], spacing / 8)
        for value in np.arange(low[axis] + spacing / 2, high[axis], spacing):
            line = np.empty((len(along), 2))
            line[:, axis], line[:, 1 - axis] = value, along
            moved = line + exaggeration * lattice.displacement(line, coefficients)
            moved[tree.query(line)[0] > reach] = np.nan
            paths += [moved, np.full((1, 2), np.nan)]
    path = np.concatenate(paths)
    return Line(path[:, 0], path[:, 1], color=get_theme().primary, width=0.5)


@plot_function
def plot_affine_split(result, resolution: int = 300, arrow_scale: float = 1.0) -> list[Panel]:
    """
    The field split into its best affine map and the local remainder, on separate colour scales.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose field is shown.
    resolution : int
        Number of grid points along the longer side.
    arrow_scale : float
        Length of the arrows relative to the true displacement.
    """
    grid = displacement_grid(result, resolution=resolution)
    inside = ~grid["mask"].ravel()
    displacement = grid["displacement"].reshape(-1, 2)
    design = np.c_[grid["points"], np.ones(len(displacement))]
    affine = (design @ np.linalg.lstsq(design[inside], displacement[inside], rcond=None)[0]).reshape(grid["displacement"].shape)
    panels = []
    for title, part in (("affine part", affine), ("local part", grid["displacement"] - affine)):
        panels.append(plot_displacement_quiver.panel(grid=dict(grid, displacement=part), title=title, arrow_scale=arrow_scale))
    return panels


@plot_function
def plot_displacement_distribution(result, bins: int = 60) -> Panel:
    """
    Distribution of the length of the displacement over the source cells: whole field and part that no affine map explains.

    Dashed lines mark the medians.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration whose field is shown.
    bins : int
        Number of histogram bins.
    """
    theme = get_theme()
    displacement = result.displacement()
    local = displacement - affine_part(result.source_coords, displacement)
    longest = np.linalg.norm(displacement, axis=1).max()
    panel = Panel(aspect=0.6, legend="auto", x=Axis("|<b>d</b>| (µm)", limits=(0, longest)), y=Axis("share of cells (%)"))
    edges = np.linspace(0, longest, bins + 1)
    for values, color, label in ((local, theme.accent, "local part"), (displacement, theme.primary, "whole field")):
        length = np.linalg.norm(values, axis=1)
        share = 100 * np.histogram(length, edges)[0] / len(length)
        panel.marks += [Line(np.repeat(edges, 2)[1:-1], np.repeat(share, 2), color=color, label=label),
                        Rule(float(np.median(length)), axis="x", color=color)]
    panel.y.limits = (0, 1.08 * max(float(np.max(mark.y)) for mark in panel.marks if isinstance(mark, Line)))
    return panel


@plot_function
def plot_field_levels(snapshots, result, resolution: int = 200, arrow_scale: float = 2.0) -> list[list[Panel]]:
    """
    Build-up of the field: total displacement after every level (top) and the change made by each level (bottom).

    Parameters
    ----------
    snapshots : list of (stage, step, lattice, coefficients)
        Collected with ``callback`` of :func:`manta.align_non_rigid`; the levels of the image stage are used, followed
        by the final field.
    result : NonRigidAlignment
        Registration that made the snapshots.
    resolution : int
        Number of grid points along the longer side.
    arrow_scale : float
        Length of the arrows relative to the true displacement.
    """
    image_stage = [snapshot for snapshot in snapshots if snapshot[0] in ("affine", "image")]
    fields = [("affine" if stage == "affine" else f"level {i + 1}", lattice, coefficients)
              for i, (stage, _, lattice, coefficients) in enumerate(image_stage)]
    fields.append(("point stage", result.lattice, result.coefficients))
    grids = [displacement_grid(result, resolution=resolution, lattice=lattice, coefficients=coefficients) for _, lattice, coefficients in fields]
    changes = [grid["displacement"] - (grids[i - 1]["displacement"] if i else 0) for i, grid in enumerate(grids)]
    inside = ~grids[0]["mask"]
    field_scale = _field_scale(np.linalg.norm(grids[-1]["displacement"], axis=2)[inside], "magnitude")
    change_scale = _field_scale(np.concatenate([np.linalg.norm(change, axis=2)[inside] for change in changes[1:]]), "magnitude", label="|Δ<b>d</b>| (µm)")
    top = [plot_displacement_quiver.panel(grid=grid, scale=field_scale, title=name, arrow_scale=arrow_scale, every=resolution // 9)
           for grid, (name, _, _) in zip(grids, fields)]
    bottom: list = [None] + [plot_displacement_heatmap.panel(grid=dict(grid, displacement=change), scale=change_scale)
                             for grid, change in zip(grids[1:], changes[1:])]
    for i, panel in enumerate([*top, *bottom[1:]]):
        panel.scalebar = None if i == 0 else 0
    top[0].row_label, bottom[1].row_label = "field", "change"
    return [top, bottom]
