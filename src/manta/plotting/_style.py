"""Shared style helpers: palettes, colorbars and tissue-axis formatting."""
from typing import Any, Sequence, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable


__all__ = ["set_style", "domain_palette", "add_colorbar", "SOURCE_COLOR", "TARGET_COLOR"]

SOURCE_COLOR = "#d62728"
TARGET_COLOR = "#1f77b4"


def set_style(font_size: int = 11) -> None:
    """Apply MANTA's default matplotlib style."""
    mpl.rcParams.update(
        {
            "font.size": font_size, 
            "axes.titlesize": font_size + 1, 
            "axes.labelsize": font_size,
            "axes.spines.top": False, 
            "axes.spines.right": False,
            "figure.dpi": 100,
            "savefig.dpi": 300, 
            "savefig.bbox": "tight", 
            "image.interpolation": "nearest"
        }
    )


def domain_palette(n: int) -> ListedColormap:
    """Qualitative colormap with n distinguishable colours."""

    def _get_colors(name: str) -> list[Any]:
        cmap = cast(ListedColormap, plt.get_cmap(name))
        return list(cast(Sequence[Any], cmap.colors))

    cols = (
        _get_colors("tab20")
        + _get_colors("tab20b")
        + _get_colors("tab20c")
    )

    reorder = cols[0::2] + cols[1::2] if n <= 20 else cols

    return ListedColormap(
        reorder[:max(n, 1)],
        name=f"manta_domains_{n}",
    )


def add_colorbar(
    mappable, 
    ax, 
    label: str | None = None, 
    size: str = "4%", 
    pad: float = 0.05,
    position: str = "right", 
    **kwargs
):
    """
    Attach a colorbar that exactly matches the height (or width) of ``ax``.

    Uses :func:`mpl_toolkits.axes_grid1.make_axes_locatable`, so the colorbar never overlaps or resizes
    neighbouring panels in multi-panel figures.

    Parameters
    ----------
    mappable : matplotlib ScalarMappable
        The image / scatter collection to describe.
    ax : matplotlib Axes
        Axes the colorbar belongs to.
    label : str, optional
        Colorbar label.
    size, pad : str, float
        Width of the colorbar relative to ``ax`` and gap between them.
    position : {"right", "left", "top", "bottom"}
    """
    divider = make_axes_locatable(ax)
    cax = divider.append_axes(position, size=size, pad=pad)
    orientation = "vertical" if position in ("right", "left") else "horizontal"
    cb = ax.figure.colorbar(mappable, cax=cax, orientation=orientation, **kwargs)
    if label:
        cb.set_label(label)
    if position == "left":
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("left")
    return cb


def _get_ax(ax, figsize=(4.5, 4.5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _tissue_axes(ax, title=None, equal=True, frame=True):
    if equal:
        ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame)
    if title:
        ax.set_title(title)
    return ax


def _marker_size(n: int, base: float = 6.0) -> float:
    return float(np.clip(base * 4000.0 / max(n, 1), 0.15, 12.0))


def _subsample(n: int, max_points: int | None, seed: int = 0):
    if max_points is None or n <= max_points:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))
