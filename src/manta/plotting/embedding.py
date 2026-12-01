"""Visualisation of the joint molecular representation (PCA scores, NMF loadings) on the tissue."""
from typing import Optional

import numpy as np

from matplotlib.axes import Axes

from ._layout import panel_grid
from ._style import _get_ax, _marker_size, _subsample, _tissue_axes, add_colorbar


__all__ = ["plot_feature", "plot_embedding_components"]


def plot_feature(
    coords: np.ndarray, 
    values: np.ndarray, 
    ax: Optional[Axes] = None, 
    cmap: str = "viridis", 
    title: str | None = None, 
    label: str | None = None,
    vmin: float | None = None, 
    vmax: float | None = None, 
    symmetric: bool = False, 
    s: float | None = None, 
    alpha: float = 1.0,
    max_points: int | None = None,
    colorbar: bool = True
) -> Axes:
    """
    Colour cells by a scalar (a gene, a PCA score, an NMF loading, an uncertainty...).

    Parameters
    ----------
    coords : (N, 2) array
        Cell positions.
    values : (N,) array
        Value per cell.
    symmetric : bool
        Use limits symmetric around zero (diverging colormaps for signed quantities such as PCA scores).
    max_points : int, optional
        Random subsample for speed / readability.

    Returns
    -------
    ax
    """
    ax = _get_ax(ax)
    coords, values = np.asarray(coords), np.asarray(values)
    idx = _subsample(len(coords), max_points)
    if symmetric:
        m = np.nanpercentile(np.abs(values), 99)
        vmin, vmax = -m, m
    sc = ax.scatter(coords[idx, 0], coords[idx, 1], c=values[idx], cmap=cmap, vmin=vmin, vmax=vmax,
                    s=s or _marker_size(len(idx)), alpha=alpha, linewidths=0, rasterized=True)
    _tissue_axes(ax, title)
    if colorbar:
        add_colorbar(sc, ax, label)
    return ax


def plot_embedding_components(
    coords: np.ndarray, 
    embedding: np.ndarray, 
    kind: str = "pca", 
    components=(0, 1, 2), 
    axes: Optional[np.ndarray] = None,
    max_points: int | None = None
) -> np.ndarray:
    """Show several joint PCA components or NMF factors of one section on the tissue.

    Parameters
    ----------
    coords : (N, 2) array
    embedding : tuple ``(pca, nmf)`` as returned by :func:`manta.fit_joint_representation`, or an (N, d) array
    kind : {"pca", "nmf"}
    components : sequence of int
    axes : sequence of Axes, optional

    Returns
    -------
    axes
    """
    E = embedding[0 if kind == "pca" else 1] if isinstance(embedding, (tuple, list)) else embedding
    if axes is None:
        _, axes = panel_grid(1, len(components))
        axes = axes.ravel()
    for a, c in zip(axes, components):
        if kind == "pca":
            plot_feature(coords, E[:, c], ax=a, cmap="RdBu_r", symmetric=True, title=f"Joint PC {c + 1}",
                         max_points=max_points)
        elif kind == "nmf":
            plot_feature(coords, E[:, c], ax=a, cmap="viridis", vmin=0, vmax=np.percentile(E[:, c], 99),
                         title=f"Joint NMF factor {c + 1}", max_points=max_points)
        else:
            plot_feature(coords, E[:, c], ax=a, cmap="viridis", vmin=0, vmax=np.percentile(E[:, c], 99),
                         title=f"Component {c + 1}", max_points=max_points)
    return axes
