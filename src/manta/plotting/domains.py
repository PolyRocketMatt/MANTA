"""Visualisation of shared spatial domains."""
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from ._style import _get_ax, _marker_size, _subsample, _tissue_axes, add_colorbar, domain_palette
from ._layout import panel_grid

__all__ = ["plot_domains", "plot_domain_posterior", "plot_domain_hierarchy", "domain_legend"]


def plot_domains(
    coords: np.ndarray, 
    labels: np.ndarray, 
    ax: Optional[Axes] = None, 
    n_domains: int | None = None, 
    title: str | None = None,
    legend: bool = False, 
    names: Optional[list[str]] = None, 
    s: float | None = None, 
    max_points: int | None = None
) -> Axes:
    """
    Colour cells by their (arg-max) domain.

    Parameters
    ----------
    coords : (N, 2) array
    labels : (N,) int array or (N, K) posterior matrix (the arg-max is shown)
    n_domains : int, optional
        Number of colours (default: ``labels.max() + 1``); fix it to keep colours consistent across panels.
    legend : bool
        Draw a legend with one entry per domain.
    names : list of str, optional
        Domain names for the legend.

    Returns
    -------
    ax
    """
    ax = _get_ax(ax)
    labels = np.asarray(labels)
    if labels.ndim == 2:
        labels = labels.argmax(1)
    K = int(n_domains or labels.max() + 1)
    cmap = domain_palette(K)
    idx = _subsample(len(coords), max_points)
    ax.scatter(coords[idx, 0], coords[idx, 1], c=labels[idx], cmap=cmap, vmin=-0.5, vmax=K - 0.5,
               s=s or _marker_size(len(idx)), linewidths=0, rasterized=True)
    _tissue_axes(ax, title)
    if legend:
        domain_legend(ax, K, names)
    return ax


def domain_legend(
    ax, 
    n_domains: int, 
    names: Optional[list[str]] = None, 
    loc: str = "center left", 
    bbox: tuple[float, float] = (1.01, 0.5), 
    **kwargs
) -> Axes:
    """Add a legend mapping domain colours to names (or indices)."""
    cmap = domain_palette(n_domains)
    handles = [Line2D([], [], marker="o", ls="", color=cmap(k), label=(names[k] if names else f"domain {k}"))
               for k in range(n_domains)]
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=bbox, frameon=False, **kwargs)
    return ax


def plot_domain_posterior(
    coords: np.ndarray, 
    posteriors: np.ndarray, 
    domain: int, 
    ax: Optional[Axes] = None, 
    title: str | None = None,
    max_points: int | None = None,
    cmap: str = "Greens",
) -> Axes:
    """Soft membership of every cell to one domain (heat map of a posterior column)."""
    ax = _get_ax(ax)
    idx = _subsample(len(coords), max_points)
    sc = ax.scatter(
        coords[idx, 0], 
        coords[idx, 1], 
        c=np.asarray(posteriors)[idx, domain], 
        cmap=cmap, 
        vmin=0,
        vmax=1, 
        s=_marker_size(len(idx)), 
        linewidths=0, 
        rasterized=True
    )
    _tissue_axes(ax, title or f"P(domain {domain})")
    add_colorbar(sc, ax, "posterior")
    return ax


def plot_domain_hierarchy(
    domain_model, 
    section: int, 
    coords: np.ndarray, 
    axes: Optional[np.ndarray] = None, 
    max_points: int | None = None
) -> np.ndarray:
    """Arg-max domains of one section at every level of the Ward hierarchy (coarse to fine)."""
    levels = domain_model.levels
    if axes is None:
        _, axes = panel_grid(1, len(levels))
        axes = axes.ravel()
    for a, L in zip(axes, levels):
        plot_domains(coords, domain_model.labels(section, L), ax=a, n_domains=L, title=f"{L} domains",
                     max_points=max_points)
    return axes
