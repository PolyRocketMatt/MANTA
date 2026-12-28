"""Positions of single slices, and of two sections before and after registration."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..core.graph import median_spacing
from ..core.mesh import Mesh
from ..data import Slice
from ..registration._common import _occupied_area
from ._cells import box_outline, cell_diameter, cell_points, common_limits, equal_windows, in_box, subsample, value_map
from ._figure import plot_function
from ._marks import RGB, ColorScale, Line, MixedPoints, Panel
from ._theme import get_theme, slice_colors


__all__ = ["plot_slices", "plot_overlay", "plot_pairwise", "plot_alignment_steps", "plot_density_overlay", "plot_error_map"]


@plot_function
def plot_slices(slices: Sequence, names: Sequence[str] | None = None, ncols: int = 4, s: float | None = None,
                max_points: int | None = None) -> list[list[Panel]]:
    """
    Cells of several slices, with one panel and one colour per slice.

    Every panel is centred on its slice and all panels have the same scale, so sizes can be compared but positions cannot.
    The colours are those of scanpy's default palettes, in the order of the slices.

    Parameters
    ----------
    slices : sequence of Slice or (n_cells, 2) arrays
        Slices to show, or the positions of their cells.
    names : sequence of str, optional
        Titles of the panels (default: the names of the slices, or slice 1, slice 2, ...).
    ncols : int
        Largest number of panels in a row.
    s : float, optional
        Marker area in points^2 (default: from the cell density).
    max_points : int, optional
        Random subset of this size per slice.
    """
    slices = list(slices)
    coords = [np.asarray(item.coords if isinstance(item, Slice) else item, float) for item in slices]
    if not coords:
        raise ValueError("no slices to plot")
    if any(points.ndim != 2 or points.shape[1] != 2 or not len(points) for points in coords):
        raise ValueError("every slice must be a Slice or an (n_cells, 2) array with at least one cell")
    if names is None:
        names = [getattr(item, "name", "") or f"slice {k + 1}" for k, item in enumerate(slices)]
    elif len(names) != len(coords):
        raise ValueError(f"got {len(names)} names for {len(coords)} slices")
    panels = []
    for k, (points, color, (x, y)) in enumerate(zip(coords, slice_colors(len(coords)), equal_windows(coords))):
        index = subsample(len(points), max_points)
        cells = cell_points(points, index, s, sampled=len(index) < len(points), color=color, hover={"cell": index})
        panels.append(Panel([cells], kind="map", title=names[k], x=x, y=y, scalebar=None if k == 0 else 0, legend=None))
    return [panels[i:i + ncols] for i in range(0, len(panels), ncols)]


@plot_function
def plot_overlay(source, target, title: str | None = None, s: float | None = None, alpha: float = 1.0, max_points: int | None = None,
                 legend: bool = True, source_label: str = "source", target_label: str = "target", seed: int = 0) -> Panel:
    """
    Source and target cells in one map.

    The cells of both sections are drawn in one random order, so neither section hides the other: aligned tissue shows
    an even mixture of both colours, and misaligned borders show one pure colour.

    Parameters
    ----------
    source, target : (n_cells, 2) arrays
        Positions to compare, e.g. ``result.transform()`` and ``result.target_coords``.
    title : str, optional
        Title of the panel.
    s : float, optional
        Marker area in points^2 (default: from the cell density).
    alpha : float
        Opacity of the cells.
    max_points : int, optional
        Random subset of this size per section.
    legend : bool
        Add a legend with the two sections.
    source_label, target_label : str
        Names of the sections in the legend.
    seed : int
        Seed of the drawing order and of the subset.
    """
    theme = get_theme()
    layers = []
    for coords, color, label, offset in ((source, theme.source, source_label, 0), (target, theme.target, target_label, 1)):
        index = subsample(len(coords), max_points, seed + offset)
        layers.append(cell_points(coords, index, s, fill=0.8, sampled=len(index) < len(coords), color=color, alpha=alpha, label=label, hover={"cell": index}))
    return Panel([MixedPoints(layers, seed)], kind="map", title=title or "", legend="figure" if legend else None)


@plot_function
def plot_pairwise(source, target, result: Any = None, mapped=None, max_points: int | None = None,
                  titles: tuple[str, str] = ("before", "after"), s: float | None = None) -> list[Panel]:
    """
    Source on target before and after registration, with equal limits.

    Parameters
    ----------
    source, target : (n_cells, 2) arrays
        Positions before the registration.
    result : NonRigidAlignment, optional
        Used to warp ``source`` if ``mapped`` is not given.
    mapped : (n_source, 2) array, optional
        Warped source positions.
    max_points : int, optional
        Random subset of this size per section.
    titles : (str, str)
        Titles of the two panels.
    s : float, optional
        Marker area in points^2 (default: from the cell density).
    """
    mapped = result.transform(source) if mapped is None else mapped
    return _steps({titles[0]: source, titles[1]: mapped}, target, max_points, s)


def _steps(steps: Mapping[str, np.ndarray], target, max_points, s=None) -> list[Panel]:
    """One overlay per step, with equal limits."""
    axes = common_limits(target, *steps.values())
    panels = []
    for i, (title, coords) in enumerate(steps.items()):
        panel = plot_overlay.panel(coords, target, title=title, max_points=max_points, s=s)
        panel.x, panel.y = axes
        panel.scalebar = None if i == 0 else 0
        panels.append(panel)
    return panels


@plot_function
def plot_alignment_steps(steps: Mapping[str, np.ndarray], target, region=None, keep_source=None, keep_target=None,
                         max_points: int | None = None) -> list[list[Panel]]:
    """
    Overlay after every step of the registration, and optionally an enlarged region below.

    Parameters
    ----------
    steps : dict {title: (n_source, 2) array}
        Positions of the source cells after every step.
    target : (n_target, 2) array
        Positions of the target cells.
    region : (x0, x1, y0, y1), optional
        Region to enlarge in a second row.
    keep_source, keep_target : bool arrays, optional
        Cells shown in the enlarged region (for example one thin domain; default: all).
    max_points : int, optional
        Random subset of this size per section in the first row; the enlarged region shows all cells.
    """
    theme = get_theme()
    target = np.asarray(target, float)
    rows = [_steps(steps, target, max_points)]
    if region is None:
        return rows
    zooms = []
    diameter = 0.8 * cell_diameter(target)
    x0, x1, y0, y1 = region
    margin = 0.01 * (x1 - x0)
    keep_target = np.ones(len(target), bool) if keep_target is None else np.asarray(keep_target, bool)
    for i, (panel, coords) in enumerate(zip(rows[0], steps.values())):
        panel.marks.append(box_outline(region))
        coords = np.asarray(coords, float)
        shown = np.ones(len(coords), bool) if keep_source is None else np.asarray(keep_source, bool)
        layers = [cell_points(coords[shown & in_box(coords, region)], color=theme.source, label="source"),
                  cell_points(target[keep_target & in_box(target, region)], color=theme.target, label="target")]
        for layer in layers:
            layer.diameter, layer.dense = diameter, len(layer.x) > 5000
        zoom = Panel([MixedPoints(layers), box_outline(region)], kind="map", legend="figure", scalebar=None if i == 0 else 0)
        zoom.x.limits, zoom.y.limits = (x0 - margin, x1 + margin), (y0 - margin, y1 + margin)
        zooms.append(zoom)
    return [rows[0], zooms]


@plot_function
def plot_density_overlay(source, target, sigma: float | None = None, source_weights=None, target_weights=None, title: str = "",
                         limits=None) -> Panel:
    """
    Densities of both sections as one image: overlap is dark, mismatch keeps the colour of its section.

    Parameters
    ----------
    source, target : (n_cells, 2) arrays
        Positions to compare, e.g. ``result.transform()`` and ``result.target_coords``.
    sigma : float, optional
        Blur width in µm (default: three cell spacings of the target).
    source_weights, target_weights : (n_cells,) arrays, optional
        Weight per cell, for example the probability of one domain.
    title : str
        Title of the panel.
    limits : (Axis, Axis), optional
        Axes shared with other panels.
    """
    from matplotlib.colors import to_rgb
    source, target, theme = np.asarray(source, float), np.asarray(target, float), get_theme()
    sigma = sigma or 3.0 * median_spacing(target)
    mesh = Mesh.covering([source, target], sigma / 2, 3 * sigma)
    images = []
    for coords, weights in ((source, source_weights), (target, target_weights)):
        weights = np.ones(len(coords)) if weights is None else np.asarray(weights, float)
        density = mesh.blur(mesh.splat(coords, weights), sigma)[..., 0].T / mesh.pixel_size ** 2 * _occupied_area(coords) / len(coords)
        images.append(np.clip(density / np.percentile(density[density > 0.02 * density.max()], 90), 0, 1))
    rgb = np.ones(images[0].shape + (3,))
    for image, color in zip(images, (theme.source, theme.target)):
        rgb *= 1 - image[..., None] * (1 - np.array(to_rgb(color)))                     # colours multiply, like inks
    x0, y0 = mesh.origin - mesh.pixel_size / 2
    panel = Panel([RGB(rgb, (x0, x0 + mesh.shape[0] * mesh.pixel_size, y0, y0 + mesh.shape[1] * mesh.pixel_size))], kind="map", title=title)
    if limits is not None:
        panel.x, panel.y = limits
    return panel


@plot_function
def plot_error_map(coords, errors, vmax: float | None = None, cmap: str | None = None, title: str | None = None,
                   label: str = "error (µm)", max_points: int | None = None, seam=None, circle=None, scale: ColorScale | None = None) -> Panel:
    """
    Cells coloured by an error, such as the distance to the true position.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells.
    errors : (n_cells,) array
        Error of every cell; cells without a value (NaN) are grey.
    vmax : float, optional
        Upper limit of the colours (default: the 95 % quantile of the errors).
    cmap : str, optional
        Matplotlib colour map.
    title : str, optional
        Title of the panel.
    label : str
        Label of the colour bar.
    max_points : int, optional
        Random subset of this size.
    seam : ((x, y), (nx, ny)), optional
        Point and normal of a straight tear, drawn as a dashed line.
    circle : ((x, y), radius), optional
        Region to outline, for example removed tissue.
    scale : ColorScale, optional
        Scale shared with other panels (replaces ``vmax``, ``cmap`` and ``label``).
    """
    theme, errors, coords = get_theme(), np.asarray(errors, float), np.asarray(coords, float)
    scale = scale or ColorScale.of(errors, cmap or theme.sequential, label, vmin=0.0, vmax=vmax, percentile=95)
    panel = value_map(coords, errors, scale, title or "", max_points)
    if seam is not None:
        point, normal = np.asarray(seam[0], float), np.asarray(seam[1], float)
        along = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
        position = (coords - point) @ along
        ends = point + np.outer([position.min(), position.max()], along)
        panel.marks.append(Line(ends[:, 0], ends[:, 1], color=theme.highlight, dash="dash"))
    if circle is not None:
        (x, y), radius = circle
        angle = np.linspace(0, 2 * np.pi, 121)
        panel.marks.append(Line(x + radius * np.cos(angle), y + radius * np.sin(angle), color=theme.highlight, dash="dash"))
    return panel
