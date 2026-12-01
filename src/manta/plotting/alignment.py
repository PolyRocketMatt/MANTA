"""Before/after overlays and per-cell error maps."""
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from matplotlib.patches import Circle

from ._layout import panel_grid
from ._style import SOURCE_COLOR, TARGET_COLOR, _get_ax, _marker_size, _subsample, _tissue_axes, add_colorbar


__all__ = ["plot_overlay", "plot_pairwise", "plot_error_map"]


def plot_overlay(
    source: np.ndarray, 
    target: np.ndarray, 
    ax: Optional[Axes] = None, 
    title: str | None = None, 
    s: float | None = None, 
    alpha: float = 0.55,
    max_points: int | None = 6000, 
    legend: bool = True, 
    source_label: str = "source",
    target_label: str = "target", 
    seed: int = 0
) -> Axes:
    """
    Overlay of source (red) and target (blue) cell positions.

    Parameters
    ----------
    source, target : (N, 2) arrays
        Positions to overlay (e.g. raw source and target, or warped source and target).
    max_points : int, optional
        Random subsample per section (same seed for reproducible figures).
    """
    src_pts = source
    tgt_pts = target

    ax = _get_ax(ax)
    i = _subsample(len(tgt_pts), max_points, seed + 1)
    j = _subsample(len(src_pts), max_points, seed)
    size = s or _marker_size(max(len(i), len(j)), 3.0)
    ax.scatter(tgt_pts[i, 0], tgt_pts[i, 1], c=TARGET_COLOR, s=size, alpha=alpha, linewidths=0, rasterized=True,
               label=target_label)
    ax.scatter(src_pts[j, 0], src_pts[j, 1], c=SOURCE_COLOR, s=size, alpha=alpha, linewidths=0, rasterized=True,
               label=source_label)
    _tissue_axes(ax, title)
    if legend:
        ax.legend(loc="lower left", markerscale=max(1.0, 4.0 / np.sqrt(size)), frameon=False, fontsize=9)
    return ax


def plot_pairwise(
    source: np.ndarray, 
    target: np.ndarray,
    result: Any = None, 
    mapped: Optional[np.ndarray] = None, 
    axes: Optional[np.ndarray] = None, 
    max_points: int | None = 6000,
    titles: tuple[str, str] = ("before", "after MANTA")
) -> np.ndarray:
    """
    Two panels: source on target before alignment, and the warped source on the target after alignment.

    Parameters
    ----------
    source, target : (N, 2) arrays
    result : PairResult, optional
        Used to warp ``source`` (``result.transform(source)``) if ``mapped`` is not given.
    mapped : (N, 2) array, optional
        Pre-computed warped source positions.
    """
    if mapped is None:
        mapped = result.transform(source)
    if axes is None:
        _, axes = panel_grid(1, 2)
        axes = axes.ravel()
    plot_overlay(source, target, ax=axes[0], title=titles[0], max_points=max_points)
    plot_overlay(mapped, target, ax=axes[1], title=titles[1], max_points=max_points, legend=False) # type: ignore
    return axes


def plot_error_map(
    coords: np.ndarray, 
    errors: np.ndarray, 
    ax: Optional[Axes] = None, 
    vmax: float | None = None, 
    cmap: str = "viridis", 
    title: str | None = None,
    label: str = "error (µm)", 
    max_points: int | None = None, 
    seam: tuple[tuple[int,int],tuple[int,int]] | None = None, 
    circle: tuple[tuple[int, int], int] | None =None
) -> Axes:
    """
    Colour cells by their error (e.g. distance to the true position).

    Parameters
    ----------
    seam : ((x, y), (nx, ny)), optional
        Point and normal of a straight tear seam to draw as a dashed line.
    circle : ((x, y), r), optional
        Region (e.g. removed tissue) to outline.
    """
    ax = _get_ax(ax)
    errors = np.asarray(errors)
    idx = _subsample(len(coords), max_points)
    vmax = vmax if vmax is not None else max(np.percentile(errors, 95), 1e-9)
    sc = ax.scatter(coords[idx, 0], coords[idx, 1], c=errors[idx], cmap=cmap, vmin=0, vmax=vmax,
                    s=_marker_size(len(idx)), linewidths=0, rasterized=True)
    _tissue_axes(ax, title or f"mean {errors.mean():.1f} / median {np.median(errors):.1f}")
    if seam is not None:
        p, n = np.asarray(seam[0]), np.asarray(seam[1])
        t = np.array([-n[1], n[0]])
        L = np.array([-1e5, 1e5])
        xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.plot(p[0] + L * t[0], p[1] + L * t[1], color="c", ls="--", lw=1.0)
        ax.set_xlim(xl); ax.set_ylim(yl)
    if circle is not None:
        ax.add_patch(Circle(circle[0], circle[1], fill=False, ec="c", ls="--", lw=1.0))
    add_colorbar(sc, ax, label)
    return ax
