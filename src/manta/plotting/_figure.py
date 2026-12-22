"""Figures: a grid of panels that can be drawn and saved with every backend."""
from __future__ import annotations

import functools
import inspect
import string
import warnings

from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes

from ._layout import Layout, solve
from ._marks import Panel
from ._theme import get_theme, set_theme
from .backends import get_plot_backend


__all__ = ["SINGLE", "DOUBLE", "Figure", "plot_function", "compose", "panel_grid", "label_panels", "save_figure", "set_style"]

SINGLE, DOUBLE = 89.0, 180.0                                # widths of one and two journal columns in mm
SCREEN_SCALE = 1.7                                          # magnification of interactive figures


class Figure:
    """
    Panels in rows, with their size on paper.

    Parameters
    ----------
    panels : Panel, list of Panel (one row) or list of rows
        ``None`` leaves a cell empty.
    ncols : int, optional
        Break a flat list into rows of this length.
    width : float
        Width in mm. The height follows from the panels.
    letters : bool or sequence of str
        Panel letters; True: a, b, c, ... if there is more than one panel.
    ratios : sequence of float, optional
        Relative widths of the columns.
    colorbars : {"right", "bottom"}
        Panels of a row ("right") or column ("bottom") that use the same colour scale share one colour bar.
    gap : float
        Space between the columns in mm, in addition to the room for labels and ticks.
    max_height : float, optional
        Largest total height of the panels in mm.
    scale : float
        Magnification of the finished figure, including its text and lines.

    Examples
    --------
    >>> fig = Figure([plot_overlay.panel(source, target), plot_jacobian.panel(result)])
    >>> fig.save("overview", formats=("pdf", "png", "html"))
    """

    def __init__(self, panels, ncols: int | None = None, width: float = DOUBLE, letters: bool | Sequence[str] = True,
                 ratios: Sequence[float] | None = None, colorbars: str = "right", gap: float = 2.5, max_height: float | None = None,
                 scale: float = 1.0):
        if isinstance(panels, Panel):
            panels = [panels]
        panels = list(panels)
        if not any(isinstance(p, (list, tuple)) for p in panels):
            n = ncols or len(panels)
            panels = [panels[i:i + n] for i in range(0, len(panels), n)]
        self.rows: list[list[Panel | None]] = [list(row) for row in panels]
        self.width, self.ratios, self.colorbars, self.gap, self.max_height, self.scale = width, ratios, colorbars, gap, max_height, scale
        n_panels = sum(p is not None for row in self.rows for p in row)
        if letters is True:
            letters = _letters(n_panels) if n_panels > 1 else []
        self.letters = list(letters) if letters else []

    def layout(self) -> Layout:
        """Positions of all parts in mm."""
        return solve(self.rows, self.width, self.ratios, self.letters, self.colorbars, self.gap, self.max_height)

    def render(self, backend=None, scale: float | None = None) -> tuple[Any, list]:
        """
        Draw the figure with one backend.

        Parameters
        ----------
        backend : str or Renderer, optional
            Plotting backend (default: see :func:`set_plot_backend`).
        scale : float, optional
            Magnification (default: that of the figure; Plotly figures are enlarged further for the screen).

        Returns
        -------
        figure, handles
            The native figure and one handle per panel (Matplotlib: axes; Plotly: names such as ``"x2y2"``).
        """
        renderer = get_plot_backend(backend)
        if scale is None:
            scale = self.scale * (SCREEN_SCALE if renderer.name == "plotly" else 1.0)
        return renderer.render(self.layout(), scale)

    def save(self, path: str | Path, formats: Sequence[str] = ("pdf", "svg", "png", "html"), dpi: int = 600,
             include_plotlyjs: bool | str = True) -> list[Path]:
        """
        Write the figure once per format; HTML is drawn with Plotly, everything else with Matplotlib.

        Parameters
        ----------
        path : str or Path
            File name without suffix.
        formats : sequence of str
            Suffixes of the files: "pdf", "svg", "png", "eps", "tif" or "html".
        dpi : int
            Resolution of images and of rasterised cells in vector files.
        include_plotlyjs : bool or str
            Passed to Plotly: True makes a self-contained file, "directory" shares one copy of the library between all
            files of a folder.

        Returns
        -------
        list of Path
            The written files.
        """
        path = Path(path)
        formats = [f.lower().lstrip(".") for f in formats]
        written = []
        print_formats = [f for f in formats if f != "html"]
        if print_formats:
            fig, _ = self.render("matplotlib")
            for suffix in print_formats:
                written.append(path.with_name(f"{path.name}.{suffix}"))
                get_plot_backend("matplotlib").save(fig, written[-1], dpi)
            plt.close(fig)
        if "html" in formats:
            renderer = get_plot_backend("plotly")
            fig, _ = self.render(renderer)
            written.append(path.with_name(f"{path.name}.html"))
            renderer.save(fig, written[-1], include_plotlyjs=include_plotlyjs)
        return written


def _letters(n: int) -> list[str]:
    """Panel letters a, ..., z, aa, ab, ..."""
    alphabet = string.ascii_lowercase
    return [alphabet[i] if i < 26 else alphabet[i // 26 - 1] + alphabet[i % 26] for i in range(n)]


# ---------------------------------------------------------------- plotting functions
# added to the docstring of every plotting function
_COMMON_DOC = """

Returns
-------
matplotlib.axes.Axes, array of Axes, or plotly.graph_objects.Figure
    With Matplotlib the axes (an array if there are several panels), with Plotly the figure.

Other Parameters
----------------
ax, axes : matplotlib.axes.Axes, optional
    Existing Matplotlib axes to draw into (one, or one per panel).
backend : {"matplotlib", "plotly"}, optional
    Plotting backend (default: see :func:`set_plot_backend`).
width : float, optional
    Width of a new figure in mm (default: 89 for one panel, 180 for several).
"""


def plot_function(build: Callable) -> Callable:
    """
    Turn a function that returns a Panel, a list of them (one row) or a list of rows into a plotting function.

    The plotting function accepts the arguments of ``build`` and in addition ``ax`` or ``axes`` (Matplotlib axes to draw
    into: one, or one per panel), ``backend`` ("matplotlib" or "plotly") and ``width`` (of a new figure in mm). With
    Matplotlib it returns the axes (one, or an array), with Plotly the figure. ``build`` itself is available as the
    attribute ``panel``, for use in :class:`Figure`.

    Parameters
    ----------
    build : callable
        Function that describes the panels.

    Returns
    -------
    callable
        The plotting function.
    """
    signature = inspect.signature(build)

    @functools.wraps(build)
    def plot(*args, ax=None, axes=None, backend=None, width: float | None = None, **kwargs):
        positional_ax = next((arg for arg in args if isinstance(arg, Axes)), None)
        if positional_ax is not None:
            ax, args = positional_ax, tuple(arg for arg in args if arg is not positional_ax)
        target = ax if ax is not None else axes
        panels = build(*args, **kwargs)
        single = isinstance(panels, Panel)
        rows = [[panels]] if single else (panels if isinstance(panels[0], (list, tuple)) else [panels])
        flat = [p for row in rows for p in row if p is not None]
        if target is not None:
            if get_plot_backend(backend).name != "matplotlib":
                raise ValueError("ax= takes Matplotlib axes; it cannot be used with the Plotly backend")
            handles = np.atleast_1d(np.asarray(target, dtype=object)).ravel()
            if len(handles) < len(flat):
                raise ValueError(f"{build.__name__} draws {len(flat)} panels but got {len(handles)} axes")
            renderer = get_plot_backend("matplotlib")
            for panel, handle in zip(flat, handles):
                renderer.draw_on(panel, handle)                                         # type: ignore[attr-defined]
            return target
        fig, handles = Figure(rows, width=width or (SINGLE if len(flat) == 1 else DOUBLE)).render(backend)
        if get_plot_backend(backend).name == "plotly":
            return fig
        return handles[0] if single else np.array(handles, dtype=object)

    extra = [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None) for name in ("ax", "axes", "backend", "width")
             if name not in signature.parameters]
    plot.__signature__ = signature.replace(parameters=[*signature.parameters.values(), *extra], return_annotation=inspect.Signature.empty)  # type: ignore
    plot.__doc__ = (inspect.getdoc(build) or "") + _COMMON_DOC
    plot.panel = build                                                                  # type: ignore[attr-defined]
    return plot


def compose(panels, ncols: int = 3, panel_size: tuple[float, float] | None = None, labels: bool = True, titles: Sequence[str] | None = None,
            backend=None, width: float | None = None, colorbars: str = "right", **grid_kw) -> tuple[Any, np.ndarray]:
    """
    Build a multi-panel figure from plotting calls.

    Parameters
    ----------
    panels : list
        Each entry is a tuple ``(plot_function, kwargs)``, a :class:`Panel`, a callable ``f(ax)`` that draws into
        Matplotlib axes, or None for an empty cell. Functions that draw several panels fill several cells.
    ncols : int
        Number of columns.
    panel_size : (float, float), optional
        Width and height of a panel in inches. The figure is designed at print size and magnified to this width; the
        height of a map follows from the tissue. Default: print size.
    labels : bool
        Add panel letters a, b, c, ...
    titles : list of str, optional
        Titles overriding those set by the plotting functions.
    backend : str or Renderer, optional
        Plotting backend (default: see :func:`set_plot_backend`).
    width : float, optional
        Width of the figure in mm (default: 89 for one column, otherwise 180).
    colorbars : {"right", "bottom"}
        Position of shared colour bars, see :class:`Figure`.
    **grid_kw
        ``wspace`` and ``hspace`` are accepted but have no effect.

    Returns
    -------
    fig, axes
        The figure and an array (rows, columns) of its axes; with Plotly the names of the axes.
    """
    if grid_kw:
        unknown = set(grid_kw) - {"wspace", "hspace"}
        if unknown:
            raise TypeError(f"compose got unexpected arguments: {sorted(unknown)}")
        warnings.warn("wspace and hspace have no effect: the layout is computed from the labels", stacklevel=2)
    flat: list[Panel | None] = []
    callbacks: dict[int, Callable] = {}
    for entry in panels:
        if entry is None or isinstance(entry, Panel):
            flat.append(entry)
        elif callable(entry):
            callbacks[len(flat)] = entry
            flat.append(Panel(kind="xy", aspect=1.0))
        else:
            function, kwargs = entry
            built = getattr(function, "panel", None)
            if built is None:
                callbacks[len(flat)] = functools.partial(lambda function, kwargs, ax: function(ax=ax, **kwargs), function, kwargs)
                flat.append(Panel(kind="xy", aspect=1.0))
                continue
            result = built(**kwargs)
            flat += [result] if isinstance(result, Panel) else [p for row in result for p in (row if isinstance(row, (list, tuple)) else [row])]
    for i, title in enumerate(titles or []):
        if title and i < len(flat) and flat[i] is not None:
            flat[i].title = title                                                       # type: ignore[union-attr]
    renderer = get_plot_backend(backend)
    if callbacks and renderer.name != "matplotlib":
        raise ValueError("functions that draw into Matplotlib axes cannot be used with the Plotly backend")
    ncols = min(ncols, len(flat))
    width = width or (SINGLE if ncols == 1 else DOUBLE)
    scale = 1.0 if panel_size is None else panel_size[0] * ncols * 25.4 / width
    figure = Figure(flat, ncols=ncols, width=width, letters=bool(labels), colorbars=colorbars, scale=scale)
    fig, handles = figure.render(renderer)
    axes = np.full((int(np.ceil(len(flat) / ncols)), ncols), None, dtype=object)
    remaining = iter(handles)
    for i, panel in enumerate(flat):
        if panel is not None:
            axes[i // ncols, i % ncols] = next(remaining)
    for i, draw in callbacks.items():
        ax = axes[i // ncols, i % ncols]
        ax.clear()
        draw(ax)
    return fig, axes


# ---------------------------------------------------------------- helpers for hand-made Matplotlib figures
def set_style(font_size: float = 7.0) -> None:
    """
    Apply the theme to Matplotlib's global settings, so that hand-made plots match.

    Parameters
    ----------
    font_size : float
        Text size of all figures in points; ticks and legends are one point smaller, panel letters one point larger.
    """
    theme = set_theme(text_size=float(font_size), small_size=float(font_size) - 1.0, letter_size=float(font_size) + 1.0)
    mpl.rcParams.update({**theme.rc(), "figure.dpi": 200 if font_size < 9 else 100})


def panel_grid(nrows: int = 1, ncols: int = 1, panel_size=(4.0, 4.0), wspace: float = 0.25, hspace: float = 0.3, **subplots_kw):
    """
    Matplotlib figure with a regular grid of axes.

    Parameters
    ----------
    nrows, ncols : int
        Number of rows and columns.
    panel_size : (float, float)
        Width and height of a panel in inches.
    wspace, hspace : float
        Space between the panels as a fraction of their size.
    **subplots_kw
        Passed to ``matplotlib.pyplot.subplots``.

    Returns
    -------
    fig, axes
        The figure and an array (nrows, ncols) of its axes.
    """
    return plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), squeeze=False,
                        gridspec_kw=dict(wspace=wspace, hspace=hspace), **subplots_kw)


def label_panels(axes, labels: list[str] | None = None, loc: tuple[float, float] = (-0.06, 1.04), fontsize: float | None = None,
                 weight: str = "bold"):
    """
    Write panel letters at the upper-left corner of Matplotlib axes.

    Parameters
    ----------
    axes : Axes or array of Axes
        Axes to label; hidden ones are skipped.
    labels : list of str, optional
        Letters (default: a, b, c, ...).
    loc : (float, float)
        Position in fractions of the axes.
    fontsize : float, optional
        Size in points (default: that of the theme).
    weight : str
        Font weight.

    Returns
    -------
    Axes or array of Axes
        ``axes``.
    """
    visible = [ax for ax in np.ravel(axes) if ax is not None and ax.get_visible()]
    for ax, label in zip(visible, labels or _letters(len(visible))):
        ax.text(loc[0], loc[1], label, transform=ax.transAxes, fontsize=fontsize or get_theme().letter_size, fontweight=weight, va="bottom", ha="right")
    return axes


def save_figure(fig, path: str | Path, dpi: int = 600, **kwargs) -> None:
    """
    Save a figure of any backend at its exact size.

    Parameters
    ----------
    fig : Figure, matplotlib.figure.Figure or plotly.graph_objects.Figure
        Figure to save.
    path : str or Path
        Output file; the suffix selects the format.
    dpi : int
        Resolution of images and of rasterised cells in vector files.
    **kwargs
        Passed to :meth:`Figure.save` or to the backend.

    Raises
    ------
    ValueError
        If the format is not available for this kind of figure.
    """
    path = Path(path)
    if isinstance(fig, Figure):
        fig.save(path.with_suffix(""), formats=(path.suffix,), dpi=dpi, **kwargs)
        return
    renderer = get_plot_backend("matplotlib" if isinstance(fig, mpl.figure.Figure) else "plotly")
    if path.suffix.lower().lstrip(".") not in renderer.formats:
        raise ValueError(f"a {renderer.name} figure cannot be saved as {path.suffix!r}; possible: {', '.join(renderer.formats)}")
    renderer.save(fig, path, dpi, **kwargs)
