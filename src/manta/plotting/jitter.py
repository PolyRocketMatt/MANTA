"""Jitter of a stack: sections that stick out of its smooth shape, as curves and on the tissue in three dimensions."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..metrics.jitter import SurfaceJitter
from ._figure import plot_function
from ._marks import Axis, ColorScale, Line, Panel, Points, Rule
from ._theme import get_theme
from .tissue import LATERAL, Tissue3D
from .tissue_figures import plot_tissue_3d

__all__ = ["plot_jitter", "plot_jitter_3d"]

MARKERS = ("o", "s", "^", "D")


@plot_function
def plot_jitter(jitter: SurfaceJitter | Mapping[str, SurfaceJitter], threshold: float | None = None, section_names: Sequence | None = None,
                title: str | None = None) -> Panel:
    """
    How far every section sticks out of the smooth shape of the stack; sections above the threshold are circled.

    Parameters
    ----------
    jitter : SurfaceJitter or dict {name: SurfaceJitter}
        Output of :func:`manta.metrics.surface_jitter`, for up to four versions of one stack, e.g. before and after the reconstruction.
    threshold : float, optional
        Value above which sections are circled, the same for all versions (default: that of the last version).
    section_names : sequence, optional
        Name of every section of the stack (default: 1, 2, ...).
    title : str, optional
        Title of the panel.

    Raises
    ------
    ValueError
        If there are more than four versions, or versions with different numbers of sections.
    """
    theme = get_theme()
    versions = dict(jitter) if isinstance(jitter, Mapping) else {"": jitter}
    if len(versions) > 4:
        raise ValueError("more than four curves cannot be told apart; split them into several plots")
    n_sections = {len(version.z) for version in versions.values()}
    if len(n_sections) != 1:
        raise ValueError("all versions need the same sections")
    count = n_sections.pop()
    names = [str(k + 1) for k in range(count)] if section_names is None else [str(name) for name in section_names]
    threshold = list(versions.values())[-1].threshold if threshold is None else threshold
    colors = {1: [theme.primary], 2: [theme.context, theme.primary], 3: [theme.context, theme.accent, theme.primary]}.get(len(versions), theme.categories)
    x, top = np.arange(count), 0.0
    step = max(1, int(np.ceil(count / 24)))
    panel = Panel(title=title or "", aspect=0.55, legend="figure", y=Axis("jitter of the outline (µm)"),
                  x=Axis("section", limits=(-0.5, count - 0.5), ticks=x[::step], ticktext=names[::step]))
    flagged = []
    for (name, version), color, marker in zip(versions.items(), colors, MARKERS):
        panel.marks.append(Line(x, version.rms, color=color, marker=marker, label=name or None))
        above = np.flatnonzero(np.where(version.reliable, version.rms, 0.0) > threshold)
        flagged += [(k, version.rms[k]) for k in above]
        top = max(top, float(np.nanmax(version.rms)) if version.reliable.any() else 0.0)
    panel.marks.append(Rule(threshold, color=theme.context, label="threshold"))
    if flagged:         # below the curves, so that their markers stay visible inside the circles
        panel.marks.insert(0, Points(*np.array(flagged, float).T, color="#FFFFFF", edge=theme.highlight, edge_width=1.0, size=2.6 * theme.marker_size,
                                     label="sticks out"))
    panel.y.limits = (0, 1.12 * max(top, threshold, 1e-9))
    return panel


@plot_function
def plot_jitter_3d(tissue: Tissue3D, jitter: SurfaceJitter, coords_per_section: Sequence, limit: float | None = None, depth: float | None = None,
                   flagged_only: bool = False, view=LATERAL, pixels: int = 1600, title: str | None = None, scale: ColorScale | None = None,
                   render: Mapping | None = None) -> Panel:
    """
    Surface of the tissue, coloured by how far every section sticks out (red) or falls short (blue).

    Parameters
    ----------
    tissue : Tissue3D
        Tissue of the same sections, e.g. ``Tissue3D.from_sections(coords_per_section, z)``.
    jitter : SurfaceJitter
        Output of :func:`manta.metrics.surface_jitter`.
    coords_per_section : list of (n_cells, 2) arrays
        The positions from which ``jitter`` and ``tissue`` were made.
    limit : float, optional
        Deviation with the strongest colour, in the units of the coordinates (default: from the data).
    depth : float, optional
        Cells within this distance of the outline are coloured, the others are grey (default: 3 % of the extent).
    flagged_only : bool
        Only colour the sections that are flagged.
    view : (float, float, float)
        Direction from the tissue to the viewer.
    pixels : int
        Width of the picture in pixels.
    title : str, optional
        Title of the panel.
    scale : ColorScale, optional
        Scale shared with other panels; replaces ``limit``.
    render : mapping, optional
        Further arguments of :meth:`Tissue3D.render`.

    Raises
    ------
    ValueError
        If the tissue does not have the cells of ``coords_per_section``.
    """
    coords = [np.asarray(c, float) for c in coords_per_section]
    if len(coords) != len(jitter.z) or sum(len(c) for c in coords) != tissue.points.shape[0]:
        raise ValueError("tissue, jitter and coords_per_section must have the same sections and cells")
    depth = 0.03 * float(np.ptp(np.concatenate(coords), axis=0).max()) if depth is None else depth
    values = [jitter.at(k, c, depth) for k, c in enumerate(coords)]
    if flagged_only:
        values = [v if k in jitter.flagged else np.full(len(v), np.nan) for k, v in enumerate(values)]
    values = np.concatenate(values)
    if scale is None:
        scale = ColorScale.of(values, get_theme().diverging, "sticks out (µm)", center=0.0, vmax=limit)
    return plot_tissue_3d.panel(tissue, values=values, scale=scale, view=view, pixels=pixels, title=title, opacity=0.8, render=render)
