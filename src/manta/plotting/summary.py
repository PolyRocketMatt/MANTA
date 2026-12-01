"""Ready-made multi-panel summary figures."""

import matplotlib.pyplot as plt
import numpy as np

from ._layout import label_panels, panel_grid
from .alignment import plot_overlay
from .diagnostics import plot_outlier_probability, plot_support
from .displacement import displacement_grid, plot_displacement_heatmap, plot_displacement_quiver, plot_displacement_sd, plot_jacobian
from .domains import plot_domains


__all__ = ["plot_summary"]


def plot_summary(
    result,
    source_coords=None, 
    target_coords=None, 
    source_labels=None, 
    n_domains=None,
    panel_size=(4.2, 4.2), 
    max_points: int | None = 6000,
    resolution: int = 200
):
    """Standard 2 x 4 figure of a pairwise registration.

    Panels: source domains, overlay before, overlay after, displacement magnitude, displacement x / y components,
    posterior sd, outlier probability of target cells.
    """
    src = result.source_coords if source_coords is None else source_coords
    tgt = result.target_coords if target_coords is None else target_coords
    fig, axes = panel_grid(2, 4, panel_size)
    a = axes.ravel()
    if source_labels is not None:
        plot_domains(src, source_labels, ax=a[0], n_domains=n_domains, title="source domains", max_points=max_points)
    else:
        plot_support(result, ax=a[0])
    plot_overlay(src, tgt, ax=a[1], title="before", max_points=max_points, alpha=1.0)
    plot_overlay(result.transform(src), tgt, ax=a[2], title="after", legend=False, max_points=max_points, alpha=1.0)
    g = displacement_grid(result, resolution=resolution)
    plot_displacement_quiver(result, ax=a[3], grid=g, every=max(4, len(g["x"]) // 16), title="|displacement|")
    plot_displacement_heatmap(component="x", ax=a[4], grid=g)
    plot_displacement_heatmap(component="y", ax=a[5], grid=g)
    plot_displacement_sd(result, ax=a[6], resolution=resolution)
    plot_jacobian(result, ax=a[7], resolution=resolution)

    label_panels(a)
    return fig, axes