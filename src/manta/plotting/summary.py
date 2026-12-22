"""One-page overview of a pairwise registration."""
from __future__ import annotations

import numpy as np

from ._figure import DOUBLE, Figure
from .alignment import plot_overlay
from ._cells import common_limits
from .backends import get_plot_backend
from .diagnostics import plot_support
from .displacement import displacement_grid, plot_displacement_heatmap, plot_displacement_quiver, plot_displacement_sd, plot_jacobian
from .domains import plot_domains


__all__ = ["plot_summary"]


def plot_summary(result, source_coords=None, target_coords=None, source_labels=None, n_domains: int | None = None, panel_size=None,
                 max_points: int | None = None, resolution: int = 300, backend=None, model=None):
    """
    Overview of a registration in two rows: domains (or support), overlay before and after, length of the displacement;
    its two components, posterior standard deviation and local change of area.

    Returns ``(fig, axes)`` like :func:`compose`.
    """
    source = result.source_coords if source_coords is None else source_coords
    target = result.target_coords if target_coords is None else target_coords
    mapped, resolution = result.transform(source), min(resolution, 400)
    first = plot_domains.panel(source, source_labels, n_domains=n_domains, title="source domains", max_points=max_points, model=model) if source_labels is not None \
        else plot_support.panel(result)
    grid = displacement_grid(result, resolution=resolution)
    panels = [first, plot_overlay.panel(source, target, title="before", max_points=max_points), plot_overlay.panel(mapped, target, title="after", max_points=max_points),
              plot_displacement_quiver.panel(grid=grid, title="displacement"), plot_displacement_heatmap.panel(component="x", grid=grid),
              plot_displacement_heatmap.panel(component="y", grid=grid), plot_displacement_sd.panel(result, resolution=min(resolution, 200)),
              plot_jacobian.panel(result, resolution=resolution)]
    axes_ = common_limits(source, target, mapped)
    for i, panel in enumerate(panels):
        panel.x, panel.y = axes_
        panel.scalebar = None if i == 0 else 0
    scale = 1.0 if panel_size is None else panel_size[0] * 4 * 25.4 / DOUBLE
    fig, handles = Figure(panels, ncols=4, scale=scale).render(get_plot_backend(backend))
    return fig, np.array(handles, dtype=object).reshape(2, 4)
