"""Positions of two sections before and after registration."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..core.graph import median_spacing
from ..core.mesh import Mesh
from ..registration._common import _occupied_area
from ._cells import box_outline, cell_diameter, cell_points, common_limits, in_box, subsample, value_map
from ._figure import plot_function
from ._marks import RGB, ColorScale, Line, MixedPoints, Panel
from ._theme import get_theme


__all__ = ["plot_overlay", "plot_pairwise", "plot_alignment_steps", "plot_density_overlay", "plot_error_map"]


@plot_function
def plot_overlay(source, target, title: str | None = None, s: float | None = None, alpha: float = 1.0, max_points: int | None = None,
                 legend: bool = True, source_label: str = "source", target_label: str = "target", seed: int = 0) -> Panel:
    """
    Source and target cells in one map.

    The cells of both sections are drawn in one random order, so neither section hides the other: aligned tissue shows
    an even mixture of both colours, and misaligned borders show one pure colour.

    Parameters
    ----------
    source, target : (N, 2) arrays
        Positions to compare, e.g. ``result.transform()`` and the target.
    s : float, optional
        Marker area in points^2 (default: from the cell spacing).
    max_points : int, optional
        Random subset of this size per section.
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
    result : NonRigidAlignment, optional
        Used to warp ``source`` if ``mapped`` is not given.
    mapped : (N, 2) array, optional
        Warped source positions.
    """
    mapped = result.transform(source) if mapped is None else mapped
    return _steps({titles[0]: source, titles[1]: mapped}, target, max_points, s)


def _steps(steps: Mapping[str, np.ndarray], target, max_points, s=None) -> list[Panel]:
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
    steps : dict {title: (N_A, 2) positions of the source cells}
    target : (N_B, 2) array
    region : (x0, x1, y0, y1), optional
        Region to enlarge in a second row.
    keep_source, keep_target : bool arrays, optional
        Cells shown in the enlarged region (for example one thin domain; default: all).
    """
    target = np.asarray(target, float)
    rows = [_steps(steps, target, max_points)]
    if region is None:
        return rows
    below = []
    keep_target = np.ones(len(target), bool) if keep_target is None else np.asarray(keep_target, bool)
    for i, (panel, coords) in enumerate(zip(rows[0], steps.values())):
        panel.marks.append(box_outline(region))
        coords = np.asarray(coords, float)
        chosen = np.ones(len(coords), bool) if keep_source is None else np.asarray(keep_source, bool)
        a, b = coords[chosen & in_box(coords, region)], target[keep_target & in_box(target, region)]
        theme = get_theme()
        size = 0.8 * cell_diameter(target)
        layers = [cell_points(p, color=c, label=l) for p, c, l in ((a, theme.source, "source"), (b, theme.target, "target"))]
        for layer in layers:
            layer.diameter, layer.dense = size, len(layer.x) > 5000
        zoom = Panel([MixedPoints(layers), box_outline(region)], kind="map", legend="figure", scalebar=None if i == 0 else 0)
        x0, x1, y0, y1 = region
        edge = 0.01 * (x1 - x0)
        zoom.x.limits, zoom.y.limits = (x0 - edge, x1 + edge), (y0 - edge, y1 + edge)
        below.append(zoom)
    return [rows[0], below]


@plot_function
def plot_density_overlay(source, target, sigma: float | None = None, source_weights=None, target_weights=None, title: str = "",
                         limits=None) -> Panel:
    """
    Densities of both sections as one image: overlap is dark, mismatch keeps the colour of its section.

    Parameters
    ----------
    sigma : float, optional
        Blur width (default: three cell spacings).
    source_weights, target_weights : (N,) arrays, optional
        Weight per cell, for example the probability of one domain.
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
        density = mesh.blur(mesh.splat(coords, weights), sigma)[..., 0].T / mesh.h ** 2 * _occupied_area(coords) / len(coords)
        images.append(np.clip(density / np.percentile(density[density > 0.02 * density.max()], 90), 0, 1))
    rgb = np.ones(images[0].shape + (3,))
    for image, color in zip(images, (theme.source, theme.target)):
        rgb *= 1 - image[..., None] * (1 - np.array(to_rgb(color)))                     # colours multiply, like inks
    x0, y0 = mesh.origin - mesh.h / 2
    panel = Panel([RGB(rgb, (x0, x0 + mesh.shape[0] * mesh.h, y0, y0 + mesh.shape[1] * mesh.h))], kind="map", title=title)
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
    seam : ((x, y), (nx, ny)), optional
        Point and normal of a straight tear, drawn as a dashed line.
    circle : ((x, y), radius), optional
        Region to outline, for example removed tissue.
    scale : ColorScale, optional
        Scale shared with other panels.
    """
    theme, errors, coords = get_theme(), np.asarray(errors, float), np.asarray(coords, float)
    scale = scale or ColorScale.of(errors, cmap or theme.sequential, label, vmin=0.0, vmax=vmax, percentile=95)
    panel = value_map(coords, errors, scale, title or "", max_points)
    if seam is not None:
        point, normal = np.asarray(seam[0], float), np.asarray(seam[1], float)
        along = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
        reach = (coords - point) @ along
        ends = point + np.outer([reach.min(), reach.max()], along)
        panel.marks.append(Line(ends[:, 0], ends[:, 1], color=theme.highlight, dash="dash"))
    if circle is not None:
        angle = np.linspace(0, 2 * np.pi, 121)
        panel.marks.append(Line(circle[0][0] + circle[1] * np.cos(angle), circle[0][1] + circle[1] * np.sin(angle), color=theme.highlight, dash="dash"))
    return panel
