"""Backend-free description of a plot: marks, axes, colour scales and panels.

A plotting function returns a :class:`Panel`. It holds everything a renderer needs, so all backends show the same data,
limits, colours and labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


__all__ = ["ColorScale", "Points", "MixedPoints", "Line", "Band", "Raster", "RGB", "Arrows", "Bars", "Text", "Rule", "Span",
           "Points3D", "Axis", "Panel", "segments"]


@dataclass(eq=False)
class ColorScale:
    """
    Mapping from values to colours, with its colour bar.

    Panels that use the *same object* share one colour bar.

    Parameters
    ----------
    cmap : str
        Matplotlib colour map.
    vmin, vmax : float
        Limits of the colours.
    label : str
        Label of the colour bar.
    extend : {"neither", "min", "max", "both"}
        Ends at which values are clipped; they are marked by a triangle.
    log : bool
        Use a logarithmic scale.
    ticks, ticktext : sequence, optional
        Positions and labels of the ticks (default: chosen automatically).
    """
    cmap: str
    vmin: float
    vmax: float
    label: str = ""
    extend: str = "neither"                 # "neither", "min", "max" or "both"
    log: bool = False
    ticks: Sequence[float] | None = None
    ticktext: Sequence[str] | None = None

    @classmethod
    def of(cls, values, cmap: str, label: str = "", vmin: float | None = None, vmax: float | None = None,
           center: float | None = None, percentile: float = 99.0, **kwargs) -> "ColorScale":
        """
        Scale that fits ``values``; limits that are not given come from the data.

        Parameters
        ----------
        values : array
            Data shown with the scale; NaN is ignored.
        cmap : str
            Matplotlib colour map.
        label : str
            Label of the colour bar.
        vmin, vmax : float, optional
            Limits of the colours.
        center : float, optional
            Use limits symmetric around this value (diverging colour maps).
        percentile : float
            Percentile of the data at which an automatic limit is placed. Clipping is recorded in ``extend``.
        **kwargs
            Other fields of the scale, such as ``log`` or ``ticks``.

        Returns
        -------
        ColorScale
            The new scale.
        """
        finite = np.asarray(values, float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            finite = np.zeros(1)
        if center is not None:
            half = max(abs(v - center) for v in (vmin, vmax) if v is not None) if (vmin is not None or vmax is not None) \
                else np.percentile(np.abs(finite - center), percentile)
            half = max(float(half), 1e-12)
            vmin, vmax = center - half, center + half
        vmin = float(np.percentile(finite, 100 - percentile) if vmin is None else vmin)
        vmax = float(np.percentile(finite, percentile) if vmax is None else vmax)
        if not vmax > vmin:
            vmax = vmin + max(abs(vmin), 1.0) * 1e-6
        slack = 1e-9 * (vmax - vmin)
        below, above = finite.min() < vmin - slack, finite.max() > vmax + slack
        extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[(bool(below), bool(above))]
        return cls(cmap, vmin, vmax, label, extend, **kwargs)


@dataclass(eq=False)
class Points:
    """Scatter. Coloured by ``color`` (one colour, or one per point) or by ``values`` through ``scale``."""
    x: Any
    y: Any
    color: Any = None
    values: Any = None
    scale: ColorScale | None = None
    size: float = 3.0                       # diameter in points
    diameter: float | None = None           # diameter in data units; replaces ``size``
    alpha: float = 1.0
    marker: str = "o"                       # "o", "s", "^", "D", "x" or "+"
    edge: str | None = None
    edge_width: float = 0.3
    label: str | None = None
    dense: bool = False                     # many points: rasterised in vector files
    hover: dict = field(default_factory=dict)


@dataclass(eq=False)
class MixedPoints:
    """Several point sets drawn in one random order, so that none of them hides another."""
    layers: list[Points]
    seed: int = 0


@dataclass(eq=False)
class Line:
    """Line through points; NaN interrupts it."""
    x: Any
    y: Any
    color: str | None = None
    width: float | None = None              # points; None: line width of the theme
    dash: str = "solid"                     # "solid", "dash" or "dot"
    marker: str | None = None
    marker_size: float | None = None
    marker_fill: str | None = None
    alpha: float = 1.0
    step: bool = False
    label: str | None = None
    hover: dict = field(default_factory=dict)


@dataclass(eq=False)
class Band:
    """Shaded area between the curves ``low`` and ``high`` over ``x``."""
    x: Any
    low: Any
    high: Any
    color: str
    alpha: float = 0.15
    label: str | None = None


@dataclass(eq=False)
class Raster:
    """Image of values, row 0 at the bottom. ``extent`` holds the outer edges (x0, x1, y0, y1); NaN is transparent."""
    values: Any
    extent: tuple[float, float, float, float]
    scale: ColorScale
    hover: str = "value"


@dataclass(eq=False)
class RGB:
    """Image of colours (ny, nx, 3) in 0..1, row 0 at the bottom."""
    colors: Any
    extent: tuple[float, float, float, float]


@dataclass(eq=False)
class Arrows:
    """Arrows from (x, y) to (x + u, y + v) in data units."""
    x: Any
    y: Any
    u: Any
    v: Any
    color: str
    width: float = 0.7                      # shaft in points
    label: str | None = None
    hover: dict = field(default_factory=dict)


@dataclass(eq=False)
class Bars:
    """Bars from ``base`` to ``base + length``."""
    position: Any
    length: Any
    color: Any
    base: Any = 0.0
    width: float = 0.75
    horizontal: bool = False
    label: str | None = None
    hover: dict = field(default_factory=dict)


@dataclass(eq=False)
class Text:
    """Text at a data position, or at a fraction of the panel with ``coords="panel"``."""
    x: float
    y: float
    text: str
    color: str | None = None
    size: float | None = None
    ha: str = "left"                        # "left", "center" or "right"
    va: str = "bottom"                      # "bottom", "center" or "top"
    coords: str = "data"
    halo: bool = False
    bold: bool = False


@dataclass(eq=False)
class Rule:
    """Reference line across the panel at a value of the ``axis``."""
    value: float
    axis: str = "y"
    color: str | None = None
    width: float | None = None
    dash: str = "dash"
    label: str | None = None


@dataclass(eq=False)
class Span:
    """Shaded range of one axis across the panel."""
    low: float
    high: float
    axis: str = "x"
    color: str = "#8C8C8C"
    alpha: float = 0.15
    label: str | None = None


@dataclass(eq=False)
class Points3D:
    """Scatter in three dimensions."""
    x: Any
    y: Any
    z: Any
    color: Any
    size: float = 1.0
    alpha: float = 1.0
    label: str | None = None


@dataclass(eq=False)
class Axis:
    """One axis. Without ``limits``, they are chosen from the marks."""
    label: str = ""
    limits: tuple[float, float] | None = None
    log: bool = False
    ticks: Sequence[float] | None = None
    ticktext: Sequence[str] | None = None
    n_ticks: int = 5
    rotate: bool = False                    # tick labels at 45 degrees
    visible: bool = True                    # ticks, tick labels and the axis label
    reverse: bool = False


@dataclass(eq=False)
class Panel:
    """
    One panel of a figure.

    Parameters
    ----------
    marks : list
        Marks such as :class:`Points` and :class:`Line`, drawn in their order, the last one on top.
    kind : {"xy", "map", "3d", "blank"}
        Two scaled axes; tissue (equal units on both axes, a scale bar instead of axes); three dimensions; text only.
    title : str
        Title above the panel.
    x, y, z : Axis
        Description of the axes.
    aspect : float, optional
        Height / width; not used for maps, whose shape follows from their limits.
    scalebar : float, optional
        Length of the scale bar of a map in data units; 0 for none (default: chosen automatically).
    unit : str
        Unit of the scale bar.
    colorbar : bool
        Draw colour bars.
    legend : str, optional
        "auto" (free corner), a corner such as "upper left", "figure" (below all panels) or None.
    row_label : str
        Label at the left of a row of panels.
    view : (float, float)
        Elevation and azimuth of a 3D panel in degrees.
    box : (float, float, float), optional
        Relative side lengths of a 3D panel.
    """
    marks: list = field(default_factory=list)
    kind: str = "xy"
    title: str = ""
    x: Axis = field(default_factory=Axis)
    y: Axis = field(default_factory=Axis)
    z: Axis = field(default_factory=Axis)
    aspect: float | None = None             # height / width; maps: from the limits
    scalebar: float | None = None           # length in data units, 0: none, None: chosen automatically for maps
    unit: str = "µm"
    colorbar: bool = True
    legend: str | None = "auto"             # "auto" (free corner), a corner such as "upper left", "figure" or None
    row_label: str = ""
    view: tuple[float, float] = (18.0, -62.0)           # elevation and azimuth of a 3D panel
    box: tuple[float, float, float] | None = None       # relative side lengths of a 3D panel

    def add(self, *marks) -> "Panel":
        """Append marks (drawn on top of the existing ones) and return the panel."""
        self.marks.extend(marks)
        return self

    def scales(self) -> list[ColorScale]:
        """Colour scales of the marks, without repetition."""
        found = []
        for mark in self.marks:
            for part in (mark.layers if isinstance(mark, MixedPoints) else [mark]):
                scale = getattr(part, "scale", None)
                if scale is not None and all(scale is not other for other in found):
                    found.append(scale)
        return found


def segments(x0, y0, x1, y1, **style) -> Line:
    """Separate straight segments as one interrupted line."""
    x0, y0, x1, y1 = (np.asarray(v, float) for v in (x0, y0, x1, y1))
    gap = np.full(len(x0), np.nan)
    return Line(np.stack([x0, x1, gap], 1).ravel(), np.stack([y0, y1, gap], 1).ravel(), **style)
