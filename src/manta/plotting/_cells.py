"""Building blocks shared by the plotting modules: cells on the tissue and limits common to several panels."""
from __future__ import annotations

import numpy as np

from ..registration._common import _occupied_area
from ._marks import Axis, ColorScale, Line, Panel, Points
from ._theme import get_theme


def subsample(n: int, max_points: int | None, seed: int = 0) -> np.ndarray:
    """Sorted random indices of at most ``max_points`` of ``n`` cells."""
    if max_points is None or n <= max_points:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))


def cell_diameter(coords) -> float:
    """Side of the square that one cell occupies on average, in data units."""
    coords = np.asarray(coords, float)
    return float(np.sqrt(_occupied_area(coords) / len(coords))) if len(coords) > 2 else 1.0


def cell_points(coords, index=None, s: float | None = None, fill: float = 1.0, sampled: bool = False, **style) -> Points:
    """
    Cells as points whose diameter follows the cell density, so that they cover the tissue at any size of the panel.

    ``index`` selects cells. With ``sampled``, they stand for all cells and grow to cover the same area. ``s`` is a
    fixed marker area in points^2.
    """
    coords = np.asarray(coords, float)
    index = np.arange(len(coords)) if index is None else np.asarray(index)
    shown = coords[index]
    size = dict(size=float(np.sqrt(s))) if s else {}
    if not s:
        size = dict(diameter=fill * cell_diameter(coords) * (float(np.sqrt(len(coords) / max(len(shown), 1))) if sampled else 1.0))
    return Points(shown[:, 0], shown[:, 1], dense=len(shown) > 1500, **size, **style)


def value_map(coords, values, scale: ColorScale, title: str = "", max_points: int | None = None, s: float | None = None,
              background=None, alpha: float = 1.0) -> Panel:
    """Map of cells coloured by a value; cells without a value (NaN) are grey."""
    coords, values = np.asarray(coords, float), np.asarray(values, float)
    index = subsample(len(coords), max_points)
    missing = ~np.isfinite(values[index])
    panel = Panel(kind="map", title=title)
    if background is not None:
        panel.marks.append(cell_points(background, color=get_theme().faint))
    if missing.any():
        panel.marks.append(cell_points(coords, index[missing], s, color=get_theme().faint, label="no value"))
    sampled = len(index) < len(coords)
    index = index[~missing]
    panel.marks.append(cell_points(coords, index, s, sampled=sampled, values=values[index], scale=scale, alpha=alpha,
                                   hover={"cell": index, scale.label or "value": values[index]}))
    return panel


def common_limits(*coords, room: float = 0.09) -> tuple[Axis, Axis]:
    """Axes that cover all point sets, with room for a scale bar below them."""
    points = np.concatenate([np.asarray(point_set, float).reshape(-1, 2) for point_set in coords])
    points = points[np.isfinite(points).all(1)]
    low, high = points.min(0), points.max(0)
    pad = 0.02 * (high - low)
    return Axis(limits=(low[0] - pad[0], high[0] + pad[0])), Axis(limits=(low[1] - pad[1] - room * (high[1] - low[1]), high[1] + pad[1]))


def equal_windows(coords_per_slice) -> list[tuple[Axis, Axis]]:
    """Axes of one panel per point set, each centred on its points and all of the same size, so that the panels have one scale."""
    limits = np.array([[axis.limits for axis in common_limits(coords)] for coords in coords_per_slice])         # (slice, x or y, low or high)
    centers, half = limits.mean(2), np.ptp(limits, axis=2).max(0) / 2
    return [(Axis(limits=(x - half[0], x + half[0])), Axis(limits=(y - half[1], y + half[1]))) for x, y in centers]


def in_box(coords, box) -> np.ndarray:
    """Cells inside ``box`` = (x0, x1, y0, y1)."""
    coords = np.asarray(coords, float)
    return (coords[:, 0] >= box[0]) & (coords[:, 0] <= box[1]) & (coords[:, 1] >= box[2]) & (coords[:, 1] <= box[3])


def box_outline(box, **style) -> Line:
    """Frame around ``box`` = (x0, x1, y0, y1), drawn on top of the data."""
    x0, x1, y0, y1 = box
    return Line([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=get_theme().highlight, width=0.9, **style)
