"""Matplotlib renderer: print files (PDF, SVG, PNG) and drawing into existing axes."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .._layout import (GAP, KEY_GAP, KEY_WIDTH, ENTRY_GAP, Cell, Layout, LegendEntry, _colorbar_ticks, _place_legend, _scalebar,
                       _ticks, legend_entries, legend_rows, panel_limits)
from .._marks import (RGB, Arrows, Band, Bars, ColorScale, Line, MixedPoints, Panel, Points, Points3D, Raster, Rule, Span, Text)
from .._text import text_size, to_mathtext
from .._theme import get_theme
from ._base import MM_PER_POINT, Renderer, arrow_polygons


DASHES = {"solid": "-", "dash": (0, (4, 2.2)), "dot": (0, (1.2, 1.6))}


def _norm(scale: ColorScale):
    return LogNorm(scale.vmin, scale.vmax) if scale.log else Normalize(scale.vmin, scale.vmax)


def _colors(points: Points) -> np.ndarray:
    """One RGBA colour per point."""
    n = len(np.atleast_1d(points.x))
    if points.values is not None:
        rgba = plt.get_cmap(points.scale.cmap)(_norm(points.scale)(np.asarray(points.values, float)))
        rgba = np.array(rgba)
    else:
        color = points.color if points.color is not None else get_theme().primary
        rgba = np.tile(to_rgba(color), (n, 1)) if isinstance(color, str) else mpl.colors.to_rgba_array(color)
    rgba[:, 3] *= points.alpha
    return rgba


class MatplotlibRenderer(Renderer):
    """Draws layouts with Matplotlib."""

    name = "matplotlib"
    formats = ("pdf", "svg", "png", "eps", "tif", "tiff")

    # ------------------------------------------------------------ figures
    def render(self, layout: Layout, scale: float = 1.0):
        theme = get_theme()
        with mpl.rc_context({**theme.rc(scale), "figure.dpi": mpl.rcParams["figure.dpi"]}):
            fig = plt.figure(figsize=(layout.width * scale / 25.4, layout.height * scale / 25.4), layout="none")
            fig.set_facecolor("white")
            handles = []
            for cell in layout.cells:
                x, y, w, h = cell.rect
                box = [x / layout.width, y / layout.height, w / layout.width, h / layout.height]
                if cell.panel.kind == "3d":
                    ax = fig.add_axes(box, projection="3d", computed_zorder=False)
                    self._draw_3d(ax, cell, scale)
                else:
                    ax = fig.add_axes(box)
                    self._draw(ax, cell, scale)
                    self._axes(ax, cell, scale, layout)
                for bar in cell.colorbars:
                    bx, by, bw, bh = bar.rect
                    cax = fig.add_axes([bx / layout.width, by / layout.height, bw / layout.width, bh / layout.height])
                    self._colorbar(fig, cax, bar.scale, bar.horizontal, bar.ticks, bar.ticktext, scale)
                self._header(fig, cell, layout, scale)
                if cell.legend:
                    self._legend(ax, cell.legend, cell.legend_corner, scale)
                handles.append(ax)
            self._figure_legend(fig, layout, scale)
        return fig, handles

    def save(self, figure, path: Path, dpi: int = 600) -> None:
        with mpl.rc_context({**get_theme().rc(), "savefig.bbox": None}):
            figure.savefig(path, dpi=dpi)

    def draw_on(self, panel: Panel, ax) -> None:
        """Draw a panel into existing axes; the colour bar is attached to them."""
        theme = get_theme()
        with mpl.rc_context(theme.rc()):
            limits = panel_limits(panel)
            if panel.kind == "3d":
                self._draw_3d(ax, Cell(panel, 0, 0, limits), 1.0)
                if panel.title:
                    ax.set_title(to_mathtext(panel.title))
                return
            if panel.kind == "map":
                ax.set_xlim(*limits[0]), ax.set_ylim(*limits[1])
                ax.set_aspect("equal", adjustable="box")
            ax.apply_aspect()
            box = ax.get_window_extent()
            to_mm = 25.4 / ax.figure.dpi
            cell = Cell(panel, 0, 0, limits, rect=(0.0, 0.0, max(box.width * to_mm, 1.0), max(box.height * to_mm, 1.0)))
            if panel.kind == "xy":
                cell.xticks, cell.rotate = _ticks(panel.x, limits[0], cell.rect[2], True)
                cell.yticks, _ = _ticks(panel.y, limits[1], cell.rect[3], False)
            _scalebar(cell)
            cell.legend = legend_entries(panel) if panel.legend else []
            if cell.legend:
                if panel.legend == "figure":
                    cell.legend_corner = "lower left"
                else:
                    _place_legend(cell)
            self._draw(ax, cell, 1.0)
            self._axes(ax, cell, 1.0, None)
            if panel.title:
                ax.set_title(to_mathtext(panel.title), loc="left")
            if panel.row_label:
                ax.text(-0.02, 0.5, to_mathtext(panel.row_label), transform=ax.transAxes, rotation=90, ha="right", va="center")
            if panel.colorbar:
                for scale in panel.scales():
                    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.05)
                    ticks, labels = _colorbar_ticks(scale, min(cell.rect[3], 28.0))
                    self._colorbar(ax.figure, cax, scale, False, ticks, labels, 1.0)
            if cell.legend:
                self._legend(ax, cell.legend, cell.legend_corner, 1.0)

    # ------------------------------------------------------------ marks
    def _draw(self, ax, cell: Cell, scale: float) -> None:
        theme = get_theme()
        units_per_mm = abs(cell.limits[0][1] - cell.limits[0][0]) / cell.rect[2]
        diameter = lambda p: max(p.diameter / units_per_mm / MM_PER_POINT, 0.2) if p.diameter else p.size
        for z, mark in enumerate(list(cell.panel.marks) + list(cell.extra), start=2):
            if isinstance(mark, MixedPoints):
                order = np.random.default_rng(mark.seed).permutation(sum(len(p.x) for p in mark.layers))
                x, y = (np.concatenate([np.asarray(getattr(p, k), float) for p in mark.layers])[order] for k in "xy")
                sizes = np.concatenate([np.full(len(p.x), (diameter(p) * scale) ** 2) for p in mark.layers])[order]
                ax.scatter(x, y, s=sizes, c=np.concatenate([_colors(p) for p in mark.layers])[order], linewidths=0,
                           rasterized=any(p.dense for p in mark.layers), zorder=z)
            elif isinstance(mark, Points):
                if not len(np.atleast_1d(mark.x)):
                    continue
                line_marker = mark.marker in ("x", "+")
                edges = dict(linewidths=0.8 * scale) if line_marker else \
                    dict(linewidths=mark.edge_width * scale if mark.edge else 0, edgecolors=mark.edge or "none")
                ax.scatter(mark.x, mark.y, s=(diameter(mark) * scale) ** 2, c=_colors(mark), marker=mark.marker,
                           rasterized=mark.dense, zorder=z, **edges)
            elif isinstance(mark, Line):
                fill = {} if mark.marker_fill is None else dict(markerfacecolor=mark.marker_fill)
                ax.plot(mark.x, mark.y, color=mark.color or theme.primary, lw=(theme.line_width if mark.width is None else mark.width) * scale,
                        ls=DASHES[mark.dash], marker=mark.marker, ms=(mark.marker_size or theme.marker_size) * scale, mew=0.7 * scale if fill else 0,
                        alpha=mark.alpha, drawstyle="steps-mid" if mark.step else "default", solid_capstyle="butt", zorder=z, **fill)
            elif isinstance(mark, Band):
                ax.fill_between(np.asarray(mark.x, float), np.asarray(mark.low, float), np.asarray(mark.high, float), color=mark.color,
                                alpha=mark.alpha, lw=0, zorder=z)
            elif isinstance(mark, Raster):
                # opaque white instead of transparency: PDF viewers outline the edge of a transparency mask
                colors = plt.get_cmap(mark.scale.cmap).with_extremes(bad="white")
                ax.imshow(np.ma.masked_invalid(np.asarray(mark.values, float)), origin="lower", extent=mark.extent, cmap=colors,
                          norm=_norm(mark.scale), interpolation="nearest", aspect="auto", zorder=z)
            elif isinstance(mark, RGB):
                ax.imshow(np.clip(np.asarray(mark.colors, float), 0, 1), origin="lower", extent=mark.extent, interpolation="nearest",
                          aspect="auto", zorder=z)
            elif isinstance(mark, Arrows):
                ax.add_collection(PolyCollection(arrow_polygons(mark, units_per_mm), facecolors=mark.color, edgecolors="none", zorder=z),
                                  autolim=False)
            elif isinstance(mark, Bars):
                draw = ax.barh if mark.horizontal else ax.bar
                extent = dict(left=mark.base) if mark.horizontal else dict(bottom=mark.base)
                draw(np.asarray(mark.position, float), np.asarray(mark.length, float), mark.width, color=mark.color, lw=0, zorder=z, **extent)
            elif isinstance(mark, Text):
                transform = ax.transData if mark.coords == "data" else ax.transAxes
                effects = [withStroke(linewidth=1.6 * scale, foreground="white")] if mark.halo else None
                ax.text(mark.x, mark.y, to_mathtext(mark.text), color=mark.color or theme.ink, fontsize=(mark.size or theme.small_size) * scale,
                        ha=mark.ha, va=mark.va, transform=transform, path_effects=effects, zorder=z,
                        fontweight="bold" if mark.bold else "normal")
            elif isinstance(mark, Rule):
                draw = ax.axhline if mark.axis == "y" else ax.axvline
                draw(mark.value, color=mark.color or theme.context, lw=(mark.width or 0.7) * scale, ls=DASHES[mark.dash], zorder=z)
            elif isinstance(mark, Span):
                draw = ax.axhspan if mark.axis == "y" else ax.axvspan
                draw(mark.low, mark.high, color=mark.color, alpha=mark.alpha, lw=0, zorder=1)
            else:
                raise TypeError(f"{type(mark).__name__} cannot be drawn in a {cell.panel.kind!r} panel")

    def _draw_3d(self, ax, cell: Cell, scale: float) -> None:
        panel, theme = cell.panel, get_theme()
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for mark in panel.marks:
            if not isinstance(mark, Points3D):
                raise TypeError(f"{type(mark).__name__} cannot be drawn in a '3d' panel")
            xyz = np.c_[np.asarray(mark.x, float), np.asarray(mark.y, float), np.asarray(mark.z, float)]
            if not len(xyz):
                continue
            low, high = np.minimum(low, xyz.min(0)), np.maximum(high, xyz.max(0))
            ax.scatter(*xyz.T, c=mark.color, s=(mark.size * scale) ** 2, alpha=mark.alpha, linewidths=0, depthshade=False, rasterized=True)
        ax.view_init(*panel.view)
        if np.isfinite(low).all():
            ax.set_box_aspect(panel.box or tuple(np.maximum(high - low, 1e-9)), zoom=1.0)
        for name, axis in zip("xyz", (panel.x, panel.y, panel.z)):
            handle = getattr(ax, f"{name}axis")
            handle.set_pane_color((1, 1, 1, 0))
            handle._axinfo["grid"].update(color="#E6E6E6", linewidth=0.4 * scale)
            handle.line.set_linewidth(theme.axis_width * scale)
            handle.set_tick_params(pad=-3 * scale, width=theme.axis_width * scale)
            if axis.ticks is not None:
                handle.set_ticks(list(axis.ticks), None if axis.ticktext is None else list(axis.ticktext))
            else:
                handle.set_major_locator(mpl.ticker.MaxNLocator(3))
            getattr(ax, f"set_{name}label")(to_mathtext(axis.label), labelpad=(-7 if axis.ticks is None or len(axis.ticks) else -13) * scale)

    # ------------------------------------------------------------ axes, bars and labels
    def _axes(self, ax, cell: Cell, scale: float, layout: Layout | None) -> None:
        panel, theme = cell.panel, get_theme()
        if panel.kind == "xy":
            ax.set_xscale("log" if panel.x.log else "linear"), ax.set_yscale("log" if panel.y.log else "linear")
        for axis, description, limits in ((ax.set_xlim, panel.x, cell.limits[0]), (ax.set_ylim, panel.y, cell.limits[1])):
            axis(*(limits[::-1] if description.reverse else limits))
        if panel.kind != "xy":
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.patch.set_visible(False)
            return
        ax.spines[["top", "right"]].set_visible(False)
        for handle, description, (ticks, labels) in ((ax.xaxis, panel.x, cell.xticks), (ax.yaxis, panel.y, cell.yticks)):
            handle.set_minor_locator(mpl.ticker.NullLocator())
            if not description.visible:
                handle.set_ticks([])
                continue
            handle.set_ticks(list(ticks), [to_mathtext(label) for label in labels])
            handle.set_tick_params(pad=GAP / MM_PER_POINT * scale)
        for label in ax.get_yticklabels():
            label.set_va("center_baseline" if "$" in label.get_text() else "center")
        if not panel.x.visible:
            ax.spines["bottom"].set_visible(False)
        if not panel.y.visible:
            ax.spines["left"].set_visible(False)
        if cell.rotate:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        if panel.x.visible and panel.x.label:
            ax.set_xlabel(to_mathtext(panel.x.label), labelpad=GAP / 2 / MM_PER_POINT * scale)
        if panel.y.visible and panel.y.label:
            ax.set_ylabel(to_mathtext(panel.y.label), labelpad=GAP / MM_PER_POINT * scale)
            if layout is not None:                                                     # aligned over the panels of a column
                lines = panel.y.label.count("\n") + 1
                centre = cell.outer_left + lines * 1.2 * theme.text_size * MM_PER_POINT / 2
                ax.yaxis.set_label_coords((centre - cell.rect[0]) / cell.rect[2], 0.5)
                ax.yaxis.label.set(va="center", rotation_mode="default")

    def _colorbar(self, fig, cax, scale_: ColorScale, horizontal: bool, ticks, labels, scale: float) -> None:
        theme = get_theme()
        bar = fig.colorbar(ScalarMappable(_norm(scale_), plt.get_cmap(scale_.cmap)), cax=cax, orientation="horizontal" if horizontal else "vertical",
                           extend=scale_.extend, extendfrac=0.06, ticks=list(ticks))
        bar.minorticks_off()
        bar.outline.set_linewidth(0.4 * scale)
        axis = bar.ax.xaxis if horizontal else bar.ax.yaxis
        axis.set_ticklabels([to_mathtext(label) for label in labels])
        axis.set_tick_params(length=theme.tick_length / 2 * scale, width=0.4 * scale, pad=GAP / MM_PER_POINT * scale)
        if not horizontal:
            plt.setp(bar.ax.get_yticklabels(), va="center")
        if scale_.label:
            bar.set_label(to_mathtext(scale_.label), labelpad=GAP / MM_PER_POINT * scale)

    def _header(self, fig, cell: Cell, layout: Layout, scale: float) -> None:
        """Bold letter and title above a panel, and the label of its row."""
        theme = get_theme()
        x, y = cell.outer_left, cell.rect[1] + cell.rect[3] + 1.5                       # baseline of the last title line
        lines = cell.title.split("\n") if cell.title else [""]
        step = 1.4 * theme.text_size * MM_PER_POINT
        if cell.letter:
            fig.text(x / layout.width, (y + (len(lines) - 1) * step) / layout.height, cell.letter, fontsize=theme.letter_size * scale, fontweight="bold",
                     va="baseline", ha="left")
        offset = text_size(cell.letter, theme.letter_size, bold=True)[0] + 1.2 if cell.letter else 0.0
        for i, line in enumerate(reversed(lines)):
            if line:
                fig.text((x + offset) / layout.width, (y + i * step) / layout.height, to_mathtext(line), va="baseline", ha="left")
        if cell.panel.row_label:
            left, bottom, _, height = cell.rect
            fig.text((left - GAP) / layout.width, (bottom + height / 2) / layout.height, to_mathtext(cell.panel.row_label), rotation=90,
                     ha="right", va="center")

    # ------------------------------------------------------------ legends
    @staticmethod
    def _handle(entry: LegendEntry, scale: float):
        theme = get_theme()
        if entry.kind == "patch":
            return Patch(facecolor=entry.color, alpha=entry.alpha if entry.alpha < 1 else None, lw=0, label=to_mathtext(entry.label))
        edge = dict(mec=entry.edge, mew=0.3 * scale) if entry.edge else {}
        if entry.fill is not None:
            edge.update(mfc=entry.fill, mew=0.7 * scale)
        return Line2D([], [], color=entry.color, ls=DASHES[entry.dash] if entry.kind == "line" else "none", marker=entry.marker,
                      ms=theme.marker_size * scale, lw=theme.line_width * scale, label=to_mathtext(entry.label), **edge)

    @staticmethod
    def _legend_spacing() -> dict:
        em = get_theme().small_size * MM_PER_POINT
        return dict(handlelength=KEY_WIDTH / em, handletextpad=KEY_GAP / em, columnspacing=ENTRY_GAP / em, borderpad=0.2, borderaxespad=0.3,
                    labelspacing=0.3, frameon=False)

    def _legend(self, ax, entries: list[LegendEntry], corner: str, scale: float) -> None:
        legend = ax.legend(handles=[self._handle(e, scale) for e in entries], loc=corner, **self._legend_spacing())
        legend.set_zorder(1000)

    def _figure_legend(self, fig, layout: Layout, scale: float) -> None:
        rows = legend_rows(layout.legend, layout.width - 1.6)
        height = 1.2 * get_theme().small_size * MM_PER_POINT + 0.5
        for i, row in enumerate(rows):
            y = layout.legend_y + (len(rows) - 1 - i) * height
            fig.legend(handles=[self._handle(e, scale) for e in row], loc="lower center", bbox_to_anchor=(0.5, y / layout.height),
                       ncol=len(row), **{**self._legend_spacing(), "borderpad": 0.0, "borderaxespad": 0.0})
