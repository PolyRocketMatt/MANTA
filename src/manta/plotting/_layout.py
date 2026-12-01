"""Multi-panel figure composition."""
import string

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from matplotlib.figure import Figure


__all__ = ["panel_grid", "label_panels", "compose", "save_figure"]


def panel_grid(
    nrows: int = 1, 
    ncols: int = 1, 
    panel_size=(4.0, 4.0), 
    wspace: float = 0.25, 
    hspace: float = 0.3,
    **subplots_kw
) -> tuple[Figure, np.ndarray]:
    """
    Create a figure with a regular grid of panels.

    Parameters
    ----------
    nrows, ncols : int
        Grid shape.
    panel_size : (float, float)
        Size of one panel in inches (colorbars added with :func:`add_colorbar` are carved out of the panel).
    wspace, hspace : float
        Spacing between panels.

    Returns
    -------
    fig : Figure
    axes : 2D ndarray of Axes (always 2D, also for a single row or column)
    """
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), squeeze=False,
                             gridspec_kw=dict(wspace=wspace, hspace=hspace), **subplots_kw)
    return fig, axes


def label_panels(
    axes: np.ndarray, 
    labels: Optional[list[str]] = None, 
    loc: tuple[float, float] = (-0.06, 1.04), 
    fontsize: int = 15, 
    weight: str = "bold"
) -> np.ndarray:
    """Write panel labels (a, b, c, ... by default) in the upper-left corner of every axes."""
    flat = [a for a in np.ravel(axes) if a is not None and a.get_visible()]
    labels = labels or list(string.ascii_lowercase)
    for a, lab in zip(flat, labels):
        a.text(loc[0], loc[1], lab, transform=a.transAxes, fontsize=fontsize, fontweight=weight, va="bottom",
               ha="right")
    return axes


def compose(
    panels,
    ncols: int = 3,
    panel_size: tuple[float, float] = (4.0, 4.0), 
    labels: bool = True, 
    titles: Optional[list[str]] = None, 
    **grid_kw
) -> tuple[Figure, np.ndarray]:
    """Build a multi-panel figure from plotting calls.

    Parameters
    ----------
    panels : list
        Each entry is either a callable ``f(ax)`` or a tuple ``(plot_function, kwargs)``; every MANTA plotting
        function accepts ``ax=`` and can be used directly. ``None`` leaves a panel empty.
    ncols : int
        Number of columns.
    labels : bool
        Add panel labels a, b, c, ...
    titles : list of str, optional
        Titles overriding those set by the plotting functions.

    Returns
    -------
    fig, axes

    Examples
    --------
    >>> fig, axes = compose([(plot_domains, dict(coords=xy, labels=lab)),
    ...                      (plot_displacement_heatmap, dict(result=res))], ncols=2)
    """
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    fig, axes = panel_grid(nrows, ncols, panel_size, **grid_kw)
    flat = axes.ravel()
    for i, p in enumerate(panels):
        ax = flat[i]
        if p is None:
            ax.set_visible(False)
            continue
        if callable(p):
            p(ax)
        else:
            func, kw = p
            func(ax=ax, **kw)
        if titles is not None and i < len(titles) and titles[i]:
            ax.set_title(titles[i])
    for ax in flat[n:]:
        ax.set_visible(False)
    if labels:
        label_panels(flat[:n])
    return fig, axes


def save_figure(
    fig: Figure, 
    path: str | Path, 
    dpi: int = 300, 
    **kwargs
) -> None:
    """Save a figure (tight bounding box, high resolution by default)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", **kwargs)
