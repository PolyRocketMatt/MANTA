"""One-page overview of a pairwise registration."""
from __future__ import annotations

import numpy as np

from ._cells import common_limits
from ._figure import DOUBLE, Figure
from .alignment import plot_overlay
from .backends import get_plot_backend
from .diagnostics import plot_support
from .displacement import displacement_grid, plot_displacement_heatmap, plot_displacement_quiver, plot_displacement_sd, plot_jacobian
from .domains import plot_domains


__all__ = ["plot_summary"]


def plot_summary(result, source_coords=None, target_coords=None, source_labels=None, n_domains: int | None = None, panel_size=None,
                 max_points: int | None = None, resolution: int = 300, backend=None, domain_model=None):
    """
    Overview of a registration in two rows of four panels.

    Top: domains of the source (or its support), overlay before and after the registration, length of the displacement.
    Bottom: the two components of the displacement, its posterior standard deviation and the local change of area.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    source_coords, target_coords : (n_cells, 2) arrays, optional
        Cells of the overlays (default: those of ``result``).
    source_labels : (n_source,) int array, optional
        Domain of every source cell; without it, the first panel shows the support.
    n_domains : int, optional
        Number of domains; fix it to keep the colours equal between figures.
    panel_size : (float, float), optional
        Size of a panel in inches; only the width is used (default: a figure of 180 mm).
    max_points : int, optional
        Random subset of this size per section.
    resolution : int
        Number of grid points along the longer side of the fields, at most 400 (200 for the standard deviation).
    backend : str or Renderer, optional
        Plotting backend (default: see :func:`set_plot_backend`).
    domain_model : DomainModel, optional
        Keeps the domain colours comparable between hierarchy levels, see :func:`domain_colors`.

    Returns
    -------
    fig, axes
        The figure and an array (2, 4) of its axes; with Plotly the names of the axes.
    """
    source = result.source_coords if source_coords is None else source_coords
    target = result.target_coords if target_coords is None else target_coords
    mapped, resolution = result.transform(source), min(resolution, 400)
    if source_labels is None:
        first = plot_support.panel(result)
    else:
        first = plot_domains.panel(source, source_labels, n_domains=n_domains, title="source domains", max_points=max_points, domain_model=domain_model)
    grid = displacement_grid(result, resolution=resolution)
    panels = [first, plot_overlay.panel(source, target, title="before", max_points=max_points), plot_overlay.panel(mapped, target, title="after", max_points=max_points),
              plot_displacement_quiver.panel(grid=grid, title="displacement"), plot_displacement_heatmap.panel(component="x", grid=grid),
              plot_displacement_heatmap.panel(component="y", grid=grid), plot_displacement_sd.panel(result, resolution=min(resolution, 200)),
              plot_jacobian.panel(result, resolution=resolution)]
    x_axis, y_axis = common_limits(source, target, mapped)
    for i, panel in enumerate(panels):
        panel.x, panel.y = x_axis, y_axis
        panel.scalebar = None if i == 0 else 0
    scale = 1.0 if panel_size is None else panel_size[0] * 4 * 25.4 / DOUBLE
    fig, handles = Figure(panels, ncols=4, scale=scale).render(get_plot_backend(backend))
    return fig, np.array(handles, dtype=object).reshape(2, 4)
