"""Plotly renderer: interactive figures (HTML), and print files if Kaleido and Chrome are available."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from matplotlib import colormaps
from matplotlib.colors import to_hex, to_rgba, to_rgba_array

from .._layout import GAP, Cell, Layout
from .._marks import (RGB, Arrows, Band, Bars, ColorScale, Line, MixedPoints, Points, Points3D, Raster, Rule, Span, Text)
from .._text import text_size
from .._theme import get_theme
from ._base import Renderer, arrow_polygons


PX_PER_MM = 96 / 25.4
PX_PER_POINT = 96 / 72
MARKERS = {"o": "circle", "s": "square", "^": "triangle-up", "D": "diamond", "x": "x-thin", "+": "cross-thin"}
CHUNKS = 8                                                  # blocks in which mixed point sets alternate
VA = {"bottom": "bottom", "center": "middle", "top": "top"}


def _html(label: str) -> str:
    return label.replace("\n", "<br>")


def _rgba(color, alpha: float) -> str:
    r, g, b, a = to_rgba(color)
    return f"rgba({round(255 * r)},{round(255 * g)},{round(255 * b)},{a * alpha:.3g})"


def _colorscale(name: str) -> list:
    stops = np.linspace(0, 1, 65)
    return [[float(s), to_hex(c)] for s, c in zip(stops, colormaps[name](stops))]


def _small(values) -> np.ndarray:
    """Single precision is ample on screen and halves the size of the file."""
    return np.asarray(values, np.float32)


class PlotlyRenderer(Renderer):
    """Draws layouts with Plotly."""

    name = "plotly"
    formats = ("html", "json", "pdf", "svg", "png")

    def render(self, layout: Layout, scale: float = 1.7):
        return _Drawing(layout, scale).run()

    def save(self, figure, path: Path, dpi: int = 600, include_plotlyjs: bool | str = True) -> None:
        suffix = path.suffix.lower()
        if suffix == ".html":
            figure.write_html(path, include_plotlyjs=include_plotlyjs, config=dict(
                displaylogo=False, scrollZoom=True, toImageButtonOptions=dict(format="svg", filename=path.stem)))
        elif suffix == ".json":
            figure.write_json(path)
        else:
            figure.write_image(path, **(dict(scale=dpi / 96) if suffix == ".png" else {}))


class _Drawing:
    """State of one figure while it is built."""

    def __init__(self, layout: Layout, scale: float):
        self.layout, self.scale, self.theme = layout, scale, get_theme()
        self.px = PX_PER_MM * scale                          # pixels per mm of the layout
        self.pt = PX_PER_POINT * scale                       # pixels per point
        self.fig = go.Figure()
        self.axes: dict[int, str] = {}                       # id(ColorScale) -> name of its colour axis
        self.updates: dict = {}
        self.shapes: list = []
        self.annotations: list = []
        self.shown: set = set()                              # (legend, label) pairs that already have a key
        self.webgl = False                                   # the current panel holds WebGL traces

    # ------------------------------------------------------------ helpers
    def fx(self, mm: float) -> float:
        return mm / self.layout.width

    def fy(self, mm: float) -> float:
        return mm / self.layout.height

    def font(self, size: float, color: str | None = None) -> dict:
        return dict(size=size * self.pt, color=color or self.theme.ink)

    def color_axis(self, scale: ColorScale) -> str:
        if id(scale) not in self.axes:
            name = f"coloraxis{len(self.axes) + 1}"
            self.axes[id(scale)] = name
            low, high = (np.log10(scale.vmin), np.log10(scale.vmax)) if scale.log else (scale.vmin, scale.vmax)
            self.updates[name] = dict(colorscale=_colorscale(scale.cmap), cmin=low, cmax=high, showscale=False)
        return self.axes[id(scale)]

    @staticmethod
    def scaled(values, scale: ColorScale) -> np.ndarray:
        values = np.asarray(np.ma.filled(np.ma.asarray(values, float), np.nan), float)
        if scale.log:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.log10(values)
        return _small(values)

    def key(self, label: str | None, legend: str | None) -> dict:
        """Legend settings of a trace; every label gets one key per legend."""
        if not label or legend is None:
            return dict(showlegend=False)
        first = (legend, label) not in self.shown
        self.shown.add((legend, label))
        return dict(name=_html(label), legendgroup=f"{legend}:{label}", showlegend=first, legend=legend)

    @staticmethod
    def hover(columns: dict, base: str = "") -> dict:
        """Hover text from named columns; numbers are shown with four significant digits."""
        if not columns and not base:
            return dict(hoverinfo="skip")
        parts, data = [base] if base else [], []
        for i, (name, values) in enumerate(columns.items()):
            values = np.asarray(values)
            numeric = np.issubdtype(values.dtype, np.floating)
            data.append(_small(values) if numeric else values)
            parts.append(f"{name}: %{{customdata[{i}]{':.4g' if numeric else ''}}}")
        out = dict(hovertemplate="<br>".join(parts) + "<extra></extra>")
        if data:
            out["customdata"] = np.stack(data, 1) if len({d.dtype.kind for d in data}) == 1 else \
                np.array(list(zip(*[d.tolist() for d in data])), dtype=object)
        return out

    # ------------------------------------------------------------ figure
    def run(self):
        layout, theme = self.layout, self.theme
        handles, scenes, plane = [], 0, 0
        for i, cell in enumerate(layout.cells):
            legend = None
            if cell.legend:
                legend = f"legend{i + 2}"
                self.inner_legend(cell, legend)
            elif cell.panel.legend == "figure":
                legend = "legend"
            if cell.panel.kind == "3d":
                scenes += 1
                handles.append(f"scene{scenes if scenes > 1 else ''}")
                self.draw_3d(cell, handles[-1], legend)
            else:
                plane += 1
                number = str(plane) if plane > 1 else ""
                handles.append(f"x{number}y{number}")
                self.plane(cell, number)
                self.draw(cell, number, legend)
            self.header(cell)
            for bar in cell.colorbars:
                self.colorbar(bar)
        self.fig.update_layout(
            width=round(layout.width * self.px), height=round(layout.height * self.px), margin=dict(l=0, r=0, t=0, b=0, pad=0),
            paper_bgcolor="white", plot_bgcolor="rgba(0,0,0,0)", barmode="overlay", bargap=0, hovermode="closest",
            font=dict(family=", ".join((*theme.font_family, "sans-serif")), size=theme.text_size * self.pt, color=theme.ink),
            hoverlabel=dict(bgcolor="white", font_size=11), dragmode="pan",
            legend=dict(orientation="h", x=0.5, xanchor="center", y=self.fy(layout.legend_y), yanchor="bottom", itemsizing="constant",
                        font=self.font(theme.small_size), bgcolor="rgba(0,0,0,0)", tracegroupgap=0),
            shapes=self.shapes, annotations=self.annotations, **self.updates)
        return self.fig, handles

    def plane(self, cell: Cell, number: str) -> None:
        """Position, limits and ticks of a pair of axes."""
        panel, theme = cell.panel, self.theme
        x, y, w, h = cell.rect
        for name, other, axis, limits, domain, (ticks, labels) in (
                ("x", "y", panel.x, cell.limits[0], (self.fx(x), self.fx(x + w)), cell.xticks),
                ("y", "x", panel.y, cell.limits[1], (self.fy(y), self.fy(y + h)), cell.yticks)):
            values = [float(np.log10(v)) for v in limits] if axis.log else [float(v) for v in limits]
            settings = dict(domain=list(domain), anchor=f"{other}{number}", range=values[::-1] if axis.reverse else values,
                            type="log" if axis.log else "linear", showgrid=False, zeroline=False)
            if panel.kind != "xy" or not axis.visible:
                settings.update(visible=False)
            else:
                settings.update(showline=True, linecolor=theme.ink, linewidth=theme.axis_width * self.pt, ticks="outside",
                                ticklen=theme.tick_length * self.pt, tickwidth=theme.axis_width * self.pt, tickcolor=theme.ink,
                                tickfont=self.font(theme.small_size), tickmode="array", tickvals=[float(t) for t in ticks],
                                ticktext=[_html(t) for t in labels], ticklabelstandoff=round(GAP * self.px * 0.5))
                if name == "x":
                    settings["tickangle"] = -45 if cell.rotate else 0
                if axis.label:
                    settings["title"] = dict(text=_html(axis.label), font=self.font(theme.text_size), standoff=GAP * self.px)
            if panel.kind == "map" and name == "y":
                settings.update(scaleanchor=f"x{number}", scaleratio=1, constrain="domain")
            elif panel.kind == "map":
                settings.update(constrain="domain")
            self.updates[f"{name}axis{number}"] = settings

    def header(self, cell: Cell) -> None:
        theme = self.theme
        x, y = cell.outer_left, cell.rect[1] + cell.rect[3] + 0.6
        base = dict(xref="paper", yref="paper", showarrow=False, borderpad=0, xanchor="left", yanchor="bottom", align="left")
        if cell.letter:
            lift = cell.title.count("\n") * 1.3 * theme.text_size * 25.4 / 72
            self.annotations.append(dict(base, x=self.fx(x), y=self.fy(y + lift), text=f"<b>{cell.letter}</b>", font=self.font(theme.letter_size)))
        if cell.title:
            offset = text_size(cell.letter, theme.letter_size, bold=True)[0] + 1.2 if cell.letter else 0.0
            self.annotations.append(dict(base, x=self.fx(x + offset), y=self.fy(y), text=_html(cell.title), font=self.font(theme.text_size)))
        if cell.panel.row_label:
            left, bottom, _, height = cell.rect
            self.annotations.append(dict(base, x=self.fx(left - GAP), y=self.fy(bottom + height / 2), xanchor="right", yanchor="middle",
                                         text=_html(cell.panel.row_label), textangle=-90, font=self.font(theme.text_size)))

    def colorbar(self, bar) -> None:
        """Colour bar at a fixed position; small triangles mark clipped ends, as Matplotlib's ``extend`` does."""
        theme, (x, y, w, h) = self.theme, bar.rect
        name = self.color_axis(bar.scale)
        ticks = np.log10(bar.ticks) if bar.scale.log else np.asarray(bar.ticks, float)
        tip = 0.06 * (w if bar.horizontal else h)
        low, high = (bar.scale.extend in (end, "both") for end in ("min", "max"))
        if bar.horizontal:
            x, w = x + tip * low, w - tip * (low + high)
        else:
            y, h = y + tip * low, h - tip * (low + high)
        settings = dict(orientation="h" if bar.horizontal else "v", x=self.fx(x), y=self.fy(y), xanchor="left", yanchor="bottom",
                        xpad=0, ypad=0, lenmode="fraction", len=self.fx(w) if bar.horizontal else self.fy(h),
                        thickness=(h if bar.horizontal else w) * self.px, outlinewidth=0.4 * self.pt, outlinecolor=theme.ink, ticks="outside",
                        ticklen=theme.tick_length / 2 * self.pt, tickwidth=0.4 * self.pt, tickcolor=theme.ink, tickmode="array",
                        tickvals=[float(t) for t in ticks], ticktext=[_html(t) for t in bar.ticktext], tickfont=self.font(theme.small_size))
        if bar.scale.label:
            settings["title"] = dict(text=_html(bar.scale.label), side="bottom" if bar.horizontal else "right", font=self.font(theme.text_size))
        self.updates[name].update(showscale=True, colorbar=settings)
        colors = colormaps[bar.scale.cmap]
        for present, at_top in ((low, False), (high, True)):
            if not present:
                continue
            if bar.horizontal:
                base, end = (x + w, x + w + tip) if at_top else (x, x - tip)
                corners = [(base, y), (base, y + h), (end, y + h / 2)]
            else:
                base, end = (y + h, y + h + tip) if at_top else (y, y - tip)
                corners = [(x, base), (x + w, base), (x + w / 2, end)]
            path = "M" + "L".join(f"{self.fx(a):.6f},{self.fy(b):.6f}" for a, b in corners) + "Z"
            self.shapes.append(dict(type="path", path=path, xref="paper", yref="paper", fillcolor=to_hex(colors(1.0 if at_top else 0.0)),
                                    line=dict(width=0.4 * self.pt, color=theme.ink)))

    def inner_legend(self, cell: Cell, name: str) -> None:
        x, y, w, h = cell.rect
        right, upper = "right" in cell.legend_corner, "upper" in cell.legend_corner
        self.updates[name] = dict(x=self.fx(x + w * right), y=self.fy(y + h * upper), xanchor="right" if right else "left",
                                  yanchor="top" if upper else "bottom", font=self.font(self.theme.small_size), itemsizing="constant",
                                  bgcolor="rgba(255,255,255,0)", tracegroupgap=0)

    # ------------------------------------------------------------ marks
    def points(self, mark: Points, number: str, legend, units_per_mm: float, subset=slice(None)):
        n = len(np.atleast_1d(mark.x))
        size = mark.diameter / units_per_mm * self.px if mark.diameter else mark.size * self.pt
        marker = dict(size=max(size, 1.3), symbol=MARKERS[mark.marker], opacity=mark.alpha, line=dict(width=0))
        hover = {key: np.asarray(values)[subset] for key, values in mark.hover.items()}
        base = ""
        if mark.values is not None:
            marker.update(color=self.scaled(np.asarray(mark.values)[subset], mark.scale), coloraxis=self.color_axis(mark.scale))
            if not hover:
                base = f"{mark.scale.label or 'value'}: %{{marker.color:.4g}}"
        else:
            color = mark.color if mark.color is not None else self.theme.primary
            marker["color"] = color if isinstance(color, str) else [to_hex(c) for c in to_rgba_array(color)[subset]]
        if mark.marker in ("x", "+"):
            marker["line"] = dict(width=0.8 * self.pt, color=marker["color"])
        elif mark.edge:
            marker["line"] = dict(width=mark.edge_width * self.pt, color=mark.edge)
        if not base and mark.label:
            base = _html(mark.label)
        trace = go.Scattergl if self.webgl else go.Scatter
        self.fig.add_trace(trace(x=_small(mark.x)[subset], y=_small(mark.y)[subset], mode="markers", marker=marker, xaxis=f"x{number}",
                                 yaxis=f"y{number}", **self.hover(hover, base), **self.key(mark.label, legend)))

    def draw(self, cell: Cell, number: str, legend: str | None) -> None:
        theme, add = self.theme, self.fig.add_trace
        axes = dict(xaxis=f"x{number}", yaxis=f"y{number}")
        units_per_mm = abs(cell.limits[0][1] - cell.limits[0][0]) / cell.rect[2]
        # WebGL traces always cover SVG traces, so a panel uses one of the two for all its marks to keep their order
        parts = [p for m in cell.panel.marks for p in (m.layers if isinstance(m, MixedPoints) else [m])]
        self.webgl = any(isinstance(p, Points) and (p.dense or len(np.atleast_1d(p.x)) > 3000) for p in parts)
        scatter = go.Scattergl if self.webgl else go.Scatter
        for mark in list(cell.panel.marks) + list(cell.extra):
            if isinstance(mark, MixedPoints):
                rng = np.random.default_rng(mark.seed)
                blocks = [np.array_split(rng.permutation(len(layer.x)), CHUNKS) for layer in mark.layers]
                for c in range(CHUNKS):
                    for layer, block in zip(mark.layers, blocks):
                        self.points(layer, number, legend, units_per_mm, block[c])
            elif isinstance(mark, Points):
                self.points(mark, number, legend, units_per_mm)
            elif isinstance(mark, Line):
                width = (theme.line_width if mark.width is None else mark.width) * self.pt
                color = mark.color or theme.primary
                marker = {}
                if mark.marker:
                    marker = dict(marker=dict(symbol=MARKERS[mark.marker], size=(mark.marker_size or theme.marker_size) * self.pt * 1.15,
                                              color=mark.marker_fill or color, line=dict(width=0.7 * self.pt if mark.marker_fill else 0, color=color)))
                mode = ("lines+markers" if mark.marker else "lines") if width > 0 else "markers"
                add(scatter(x=np.asarray(mark.x, float), y=np.asarray(mark.y, float), mode=mode, opacity=mark.alpha, connectgaps=False,
                            line=dict(color=color, width=width, dash=mark.dash, shape="hvh" if mark.step else "linear"), **marker, **axes,
                               **(self.hover(mark.hover) if mark.hover or not mark.marker else
                                  dict(hovertemplate=f"{_html(mark.label or '')}<br>%{{x:.4g}}, %{{y:.4g}}<extra></extra>")),
                               **self.key(mark.label, legend)))
            elif isinstance(mark, Band):
                x, low, high = (np.asarray(v, float) for v in (mark.x, mark.low, mark.high))
                add(scatter(x=np.r_[x, x[::-1]], y=np.r_[high, low[::-1]], mode="lines", line=dict(width=0), fill="toself",
                               fillcolor=_rgba(mark.color, mark.alpha), hoverinfo="skip", **axes, **self.key(mark.label, legend)))
            elif isinstance(mark, Raster):
                values = self.scaled(mark.values, mark.scale)
                (x0, x1, y0, y1), (ny, nx) = mark.extent, values.shape
                dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
                add(go.Heatmap(z=values, x0=x0 + dx / 2, dx=dx, y0=y0 + dy / 2, dy=dy, coloraxis=self.color_axis(mark.scale), hoverongaps=False,
                               zsmooth=False, hovertemplate=f"{_html(mark.hover)}: %{{z:.4g}}<extra></extra>", **axes))
            elif isinstance(mark, RGB):
                colors = np.round(255 * np.clip(np.asarray(mark.colors, float), 0, 1)).astype(np.uint8)
                (x0, x1, y0, y1), (ny, nx) = mark.extent, colors.shape[:2]
                dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
                add(go.Image(z=colors, x0=x0 + dx / 2, dx=dx, y0=y0 + dy / 2, dy=dy, hoverinfo="skip", **axes))
            elif isinstance(mark, Arrows):
                outline = arrow_polygons(mark, units_per_mm)
                closed = np.concatenate([outline, np.full((len(outline), 1, 2), np.nan)], 1).reshape(-1, 2)
                add(scatter(x=closed[:, 0], y=closed[:, 1], mode="lines", line=dict(width=0), fill="toself", fillcolor=mark.color,
                               hoverinfo="skip", **axes, **self.key(mark.label, legend)))
                u, v = np.asarray(mark.u, float).ravel(), np.asarray(mark.v, float).ravel()
                add(scatter(x=np.asarray(mark.x, float).ravel(), y=np.asarray(mark.y, float).ravel(), mode="markers", showlegend=False,
                               marker=dict(size=8, color="rgba(0,0,0,0)"), **axes, **self.hover(mark.hover or {"u": u, "v": v, "length": np.hypot(u, v)})))
            elif isinstance(mark, Bars):
                position, length = np.asarray(mark.position, float), np.asarray(mark.length, float)
                along, across = ("x", "y") if mark.horizontal else ("y", "x")
                color = mark.color if isinstance(mark.color, str) else [to_hex(c) for c in to_rgba_array(mark.color)]
                add(go.Bar({across: position, along: length}, base=np.broadcast_to(np.asarray(mark.base, float), length.shape).copy(), width=mark.width,
                           orientation="h" if mark.horizontal else "v", marker=dict(color=color, line=dict(width=0)), **axes,
                           **self.hover(mark.hover or {mark.label or "value": length}), **self.key(mark.label, legend)))
            elif isinstance(mark, Text):
                refs = dict(xref=f"x{number}", yref=f"y{number}") if mark.coords == "data" else dict(xref=f"x{number} domain", yref=f"y{number} domain")
                x, y = mark.x, mark.y
                if mark.coords == "data":
                    x = float(np.log10(x)) if cell.panel.x.log else x
                    y = float(np.log10(y)) if cell.panel.y.log else y
                self.annotations.append(dict(x=x, y=y, text=f"<b>{_html(mark.text)}</b>" if mark.bold else _html(mark.text), showarrow=False,
                                             xanchor=mark.ha, yanchor=VA[mark.va], align=mark.ha, borderpad=0,
                                             font=self.font(mark.size or theme.small_size, mark.color),
                                             bgcolor="rgba(255,255,255,0.7)" if mark.halo else None, **refs))
            elif isinstance(mark, (Rule, Span)):
                low, high = (mark.value, mark.value) if isinstance(mark, Rule) else (mark.low, mark.high)
                position = dict(x0=0, x1=1, y0=low, y1=high, xref=f"x{number} domain", yref=f"y{number}") if mark.axis == "y" else \
                    dict(x0=low, x1=high, y0=0, y1=1, xref=f"x{number}", yref=f"y{number} domain")
                if isinstance(mark, Rule):
                    style = dict(type="line", line=dict(color=mark.color or theme.context, width=(mark.width or 0.7) * self.pt, dash=mark.dash))
                else:
                    style = dict(type="rect", fillcolor=_rgba(mark.color, mark.alpha), line=dict(width=0), layer="below")
                self.shapes.append({**position, **style, **self.key(mark.label, legend)})
            else:
                raise TypeError(f"{type(mark).__name__} cannot be drawn in a {cell.panel.kind!r} panel")

    def draw_3d(self, cell: Cell, scene: str, legend: str | None) -> None:
        panel, theme = cell.panel, self.theme
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for mark in panel.marks:
            if not isinstance(mark, Points3D):
                raise TypeError(f"{type(mark).__name__} cannot be drawn in a '3d' panel")
            xyz = np.c_[np.asarray(mark.x, float), np.asarray(mark.y, float), np.asarray(mark.z, float)]
            if not len(xyz):
                continue
            low, high = np.minimum(low, xyz.min(0)), np.maximum(high, xyz.max(0))
            color = mark.color if isinstance(mark.color, str) else [to_hex(c) for c in to_rgba_array(mark.color)]
            self.fig.add_trace(go.Scatter3d(x=_small(xyz[:, 0]), y=_small(xyz[:, 1]), z=_small(xyz[:, 2]), mode="markers", scene=scene,
                                            marker=dict(size=max(mark.size * self.pt, 1.2), color=color, opacity=mark.alpha, line=dict(width=0)),
                                            hovertemplate="%{x:.0f}, %{y:.0f}, %{z:.0f}<extra></extra>", **self.key(mark.label, legend)))
        box = np.asarray(panel.box if panel.box is not None else np.maximum(high - low, 1e-9), float)
        box = box / np.cbrt(box.prod())
        elevation, azimuth = np.deg2rad(panel.view)
        eye = 1.9 * np.array([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
        x, y, w, h = cell.rect
        settings = dict(domain=dict(x=[self.fx(x), self.fx(x + w)], y=[self.fy(y), self.fy(y + h)]), aspectmode="manual",
                        aspectratio=dict(zip("xyz", box.tolist())), camera=dict(eye=dict(zip("xyz", eye.tolist())), projection=dict(type="orthographic")))
        for name, axis in zip("xyz", (panel.x, panel.y, panel.z)):
            entry = dict(title=dict(text=_html(axis.label), font=self.font(theme.text_size)), tickfont=self.font(theme.small_size), nticks=4,
                         backgroundcolor="rgba(0,0,0,0)", gridcolor="#E6E6E6", linecolor=theme.ink, zeroline=False)
            if axis.ticks is not None:
                entry.update(tickmode="array", tickvals=[float(t) for t in axis.ticks],
                             ticktext=None if axis.ticktext is None else [_html(t) for t in axis.ticktext])
            settings[f"{name}axis"] = entry
        self.updates[scene] = settings
