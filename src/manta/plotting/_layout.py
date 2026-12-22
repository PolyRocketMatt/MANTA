"""Layout of a figure in millimetres, solved once and used by every backend.

All panels of a column get the same width. Labels, ticks and colour bars are placed in gutters between the panels whose
size is measured from the text, so nothing overlaps and no panel is shrunk by its own colour bar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._marks import (RGB, Arrows, Axis, Band, Bars, ColorScale, Line, MixedPoints, Panel, Points, Points3D, Raster, Rule,
                     Text)
from ._text import format_ticks, nice_ticks, text_size
from ._theme import get_theme


Rect = tuple[float, float, float, float]                    # left, bottom, width, height in mm

MARGIN = 0.8                                                # outer margin
GAP = 0.7                                                   # between ticks, labels and titles
BAR_WIDTH, BAR_GAP = 1.6, 1.3                               # colour bar
SQRT_HALF = np.sqrt(0.5)


@dataclass
class LegendEntry:
    """Legend key of one mark."""
    label: str
    color: str
    kind: str                                               # "point", "line" or "patch"
    marker: str | None = None
    dash: str = "solid"
    alpha: float = 1.0
    edge: str | None = None
    fill: str | None = None


@dataclass
class ColorBar:
    """Colour bar with its position and ticks."""
    scale: ColorScale
    rect: Rect
    horizontal: bool
    ticks: np.ndarray
    ticktext: list[str]


@dataclass
class Cell:
    """A panel with its position, limits, ticks and extra marks (scale bar)."""
    panel: Panel
    row: int
    column: int
    limits: tuple[tuple[float, float], tuple[float, float]]
    rect: Rect = (0.0, 0.0, 1.0, 1.0)
    outer_left: float = 0.0
    letter: str = ""
    title: str = ""
    xticks: tuple = ((), ())
    yticks: tuple = ((), ())
    rotate: bool = False
    extra: list = field(default_factory=list)
    colorbars: list[ColorBar] = field(default_factory=list)
    legend: list[LegendEntry] = field(default_factory=list)
    legend_corner: str = "upper right"


@dataclass
class Layout:
    """Solved figure: size in mm, panels with their positions, and the entries of the figure legend."""
    width: float
    height: float
    cells: list[Cell]
    legend: list[LegendEntry]
    legend_y: float = 0.0


# ---------------------------------------------------------------- limits
def _extent_of(mark, axis: int):
    """Smallest and largest coordinate of a mark along x (0) or y (1)."""
    if isinstance(mark, MixedPoints):
        parts = [_extent_of(layer, axis) for layer in mark.layers]
        parts = [p for p in parts if p is not None]
        return (min(p[0] for p in parts), max(p[1] for p in parts)) if parts else None
    if isinstance(mark, (Raster, RGB)):
        return mark.extent[2 * axis], mark.extent[2 * axis + 1]
    if isinstance(mark, Bars):
        if (axis == 0) == mark.horizontal:
            base = np.broadcast_to(np.asarray(mark.base, float), np.shape(mark.length))
            values = np.r_[base, base + np.asarray(mark.length, float)]
        else:
            position = np.asarray(mark.position, float)
            values = np.r_[position - 0.5, position + 0.5]
    elif isinstance(mark, Band):
        values = np.asarray(mark.x, float) if axis == 0 else np.r_[np.asarray(mark.low, float), np.asarray(mark.high, float)]
    elif isinstance(mark, Arrows):
        start, step = (mark.x, mark.u) if axis == 0 else (mark.y, mark.v)
        values = np.r_[np.asarray(start, float), np.asarray(start, float) + np.asarray(step, float)]
    elif isinstance(mark, (Points, Line)):
        values = np.asarray(mark.x if axis == 0 else mark.y, float)
    elif isinstance(mark, Rule) and mark.axis == "xy"[axis]:
        values = np.array([mark.value], float)
    else:
        return None
    values = values[np.isfinite(values)]
    return (float(values.min()), float(values.max())) if values.size else None


def _axis_limits(panel: Panel, axis: int) -> tuple[float, float]:
    """Limits of the x (0) or y (1) axis: the given ones, or the range of the marks with some padding."""
    description: Axis = (panel.x, panel.y)[axis]
    if description.limits is not None:
        low, high = description.limits
        return float(low), float(high)
    extents = [e for e in (_extent_of(mark, axis) for mark in panel.marks) if e is not None]
    if description.log:
        extents = [e for e in extents if e[0] > 0]
    if not extents:
        return (0.1, 1.0) if description.log else (0.0, 1.0)
    low, high = min(e[0] for e in extents), max(e[1] for e in extents)
    if description.log:
        pad = 0.06 * max(np.log10(high / low), 0.3)
        return low / 10 ** pad, high * 10 ** pad
    span = high - low or max(abs(high), 1.0)
    pad = (0.02 if panel.kind == "map" else 0.05) * span
    # bars start exactly at their base
    bases = [float(np.min(mark.base)) for mark in panel.marks if isinstance(mark, Bars) and (axis == 0) == mark.horizontal]
    padded_low = low if bases and np.isclose(low, min(bases)) else low - pad
    categorical = any(isinstance(mark, Bars) and (axis == 0) != mark.horizontal for mark in panel.marks)
    return (low, high) if categorical else (padded_low, high + pad)


def panel_limits(panel: Panel):
    """((x0, x1), (y0, y1)) of a panel."""
    return _axis_limits(panel, 0), _axis_limits(panel, 1)


# ---------------------------------------------------------------- free space
def _fraction(values, low: float, high: float, log: bool) -> np.ndarray:
    """Position of values between two limits, as a fraction."""
    values = np.asarray(values, float)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            values, low, high = np.log10(values), np.log10(low), np.log10(high)
    return (values - low) / (high - low)


def _occupancy(panel: Panel, limits, box) -> float:
    """How much of the marks lies in ``box`` (x0, x1, y0, y1 as fractions of the panel)."""
    (xlim, ylim), (x0, x1, y0, y1) = limits, box
    x_fraction = lambda values: _fraction(values, *xlim, panel.x.log)
    y_fraction = lambda values: _fraction(values, *ylim, panel.y.log)
    total = 0.0
    for mark in panel.marks:
        for part in (mark.layers if isinstance(mark, MixedPoints) else [mark]):
            if isinstance(part, (Points, Line)):
                px, py = x_fraction(part.x), y_fraction(part.y)
                if isinstance(part, Line) and len(px) > 1:                           # sample the segments, not only the nodes
                    steps = np.linspace(0, 1, 24)[:, None]
                    px, py = (px[:-1] + steps * np.diff(px)).ravel(), (py[:-1] + steps * np.diff(py)).ravel()
                total += float(np.sum((px > x0) & (px < x1) & (py > y0) & (py < y1)))
            elif isinstance(part, Band):
                px, low, high = x_fraction(part.x), y_fraction(part.low), y_fraction(part.high)
                total += float(np.sum((px > x0) & (px < x1) & (high > y0) & (low < y1)))
            elif isinstance(part, Bars):
                along, across = (x_fraction, y_fraction) if part.horizontal else (y_fraction, x_fraction)
                a0, a1 = (x0, x1) if part.horizontal else (y0, y1)
                c0, c1 = (y0, y1) if part.horizontal else (x0, x1)
                position, base = np.asarray(part.position, float), np.broadcast_to(np.asarray(part.base, float), np.shape(part.length))
                ends = np.sort(np.stack([along(base), along(base + np.asarray(part.length, float))]), axis=0)
                sides = np.sort(np.stack([across(position - part.width / 2), across(position + part.width / 2)]), axis=0)
                total += float(np.sum((ends[1] > a0) & (ends[0] < a1) & (sides[1] > c0) & (sides[0] < c1)))
            elif isinstance(part, Raster):
                values = np.asarray(part.values, float)
                xs = x_fraction(np.linspace(part.extent[0], part.extent[1], values.shape[1]))
                ys = y_fraction(np.linspace(part.extent[2], part.extent[3], values.shape[0]))
                total += float(np.isfinite(values[np.ix_((ys > y0) & (ys < y1), (xs > x0) & (xs < x1))]).sum())
            elif isinstance(part, RGB):
                colors = np.asarray(part.colors, float)
                xs = x_fraction(np.linspace(part.extent[0], part.extent[1], colors.shape[1]))
                ys = y_fraction(np.linspace(part.extent[2], part.extent[3], colors.shape[0]))
                total += float((colors[np.ix_((ys > y0) & (ys < y1), (xs > x0) & (xs < x1))].min(-1) < 0.97).sum())
            elif isinstance(part, Text) and part.coords == "panel":
                total += float(x0 - 0.05 < part.x < x1 + 0.05 and y0 - 0.05 < part.y < y1 + 0.05)
    return total


CORNERS = ("upper right", "upper left", "lower right", "lower left")


def _corner_box(corner: str, width: float, height: float):
    """Box (x0, x1, y0, y1) in a corner, in fractions of the panel."""
    x0 = 0.0 if "left" in corner else 1.0 - width
    y0 = 0.0 if "lower" in corner else 1.0 - height
    return x0, x0 + width, y0, y0 + height


# ---------------------------------------------------------------- legends and scale bars
def legend_entries(panel: Panel) -> list[LegendEntry]:
    """One entry per labelled mark; equal labels are merged."""
    entries: dict[str, LegendEntry] = {}
    theme = get_theme()
    for mark in panel.marks:
        for part in (mark.layers if isinstance(mark, MixedPoints) else [mark]):
            label = getattr(part, "label", None)
            if not label or label in entries:
                continue
            color = part.color if isinstance(part.color, str) else theme.ink
            if isinstance(part, (Points, Points3D)):
                entry = LegendEntry(label, color, "point", getattr(part, "marker", "o"), edge=getattr(part, "edge", None))
            elif isinstance(part, Line):
                entry = LegendEntry(label, color, "line", part.marker, part.dash, fill=part.marker_fill)
            elif isinstance(part, (Rule, Arrows)):
                entry = LegendEntry(label, color, "line", dash=getattr(part, "dash", "solid"))
            else:
                entry = LegendEntry(label, color, "patch", alpha=getattr(part, "alpha", 1.0))
            entries[label] = entry
    return list(entries.values())


KEY_WIDTH, KEY_GAP, ENTRY_GAP = 3.4, 0.9, 3.2                # legend key, key to text, entry to entry


def legend_width(entries: list[LegendEntry]) -> float:
    """Width in mm of a legend with all entries in one row."""
    size = get_theme().small_size
    return sum(KEY_WIDTH + KEY_GAP + text_size(e.label, size)[0] for e in entries) + ENTRY_GAP * max(len(entries) - 1, 0)


def legend_rows(entries: list[LegendEntry], width: float) -> list[list[LegendEntry]]:
    """Break the entries of a figure legend into rows that fit the width."""
    rows: list[list[LegendEntry]] = [[]]
    for entry in entries:
        if rows[-1] and legend_width(rows[-1] + [entry]) > width:
            rows.append([])
        rows[-1].append(entry)
    return rows if entries else []


def _scalebar(cell: Cell) -> None:
    """Scale bar in the emptier lower corner; if both are occupied, below the tissue."""
    panel, theme = cell.panel, get_theme()
    if panel.kind != "map" or panel.scalebar == 0:
        return
    (x0, x1), (y0, y1) = cell.limits
    width = x1 - x0
    if panel.scalebar:
        length = panel.scalebar
    else:
        target = 0.22 * width
        base = 10.0 ** np.floor(np.log10(target))
        length = max(m * base for m in (1, 2, 5) if m * base <= target)
    label = f"{length / 1000:g} mm" if panel.unit == "µm" and length >= 1000 else f"{length:g} {panel.unit}"
    per_mm = width / cell.rect[2]                                                     # data units per mm on paper
    text_width, text_height = text_size(label, theme.small_size)
    needed = (max(length / per_mm, text_width) + 2.0) / cell.rect[2], (text_height + 1.8) / cell.rect[3]
    corner = min(("lower left", "lower right"), key=lambda name: _occupancy(panel, cell.limits, _corner_box(name, *needed)))
    start = x0 + 1.0 * per_mm if corner == "lower left" else x1 - 1.0 * per_mm - max(length, text_width * per_mm)
    start += max(0.0, (text_width * per_mm - length) / 2)
    y = y0 + 0.9 * per_mm
    cell.extra = [Line([start, start + length], [y, y], color=theme.ink, width=1.4),
                  Text(start + length / 2, y + 0.5 * per_mm, label, size=theme.small_size, ha="center", va="bottom", halo=True)]


def _room_for_scalebar(panel: Panel, limits, width: float):
    """Extend the lower limit of a map if both lower corners are covered by tissue."""
    if panel.kind != "map" or panel.scalebar == 0 or panel.y.limits is not None:
        return limits
    (x0, x1), (y0, y1) = limits
    per_mm = (x1 - x0) / width
    need = (1.2 * get_theme().small_size * 25.4 / 72 + 2.0) * per_mm
    box = (0.30, need / (y1 - y0))
    if min(_occupancy(panel, limits, _corner_box(c, *box)) for c in ("lower left", "lower right")) > 0:
        return (x0, x1), (y0 - need, y1)
    return limits


# ---------------------------------------------------------------- ticks
def _ticks(axis: Axis, limits, length: float, horizontal: bool):
    """Tick positions, labels and whether they must be rotated, for an axis of ``length`` mm."""
    theme = get_theme()
    if axis.ticks is not None:
        ticks = np.asarray(axis.ticks, float)
        labels = list(axis.ticktext) if axis.ticktext is not None else format_ticks(ticks, axis.log)
        if not horizontal or len(ticks) < 2:
            return (ticks, labels), axis.rotate
        spacing = np.min(np.abs(np.diff(_fraction(np.sort(ticks), *sorted(limits), axis.log)))) * length
        widest = max(text_size(label, theme.small_size)[0] for label in labels)
        return (ticks, labels), axis.rotate or widest + 0.6 > spacing
    per_tick = 3.6 if not horizontal else 0.0
    for n in range(min(axis.n_ticks, max(2, int(length / per_tick)) if per_tick else axis.n_ticks), 1, -1):
        ticks = nice_ticks(*sorted(limits), n, axis.log)
        labels = format_ticks(ticks, axis.log)
        if not horizontal or len(ticks) < 2:
            break
        spacing = np.min(np.diff(_fraction(ticks, *sorted(limits), axis.log))) * length
        if max(text_size(label, theme.small_size)[0] for label in labels) + 1.2 <= spacing:
            break
    return (ticks, labels), axis.rotate


def _colorbar_ticks(scale: ColorScale, length: float):
    """Tick positions and labels for a colour bar of ``length`` mm."""
    if scale.ticks is not None:
        ticks = np.asarray(scale.ticks, float)
        return ticks, list(scale.ticktext) if scale.ticktext is not None else format_ticks(ticks, scale.log)
    ticks = nice_ticks(scale.vmin, scale.vmax, int(np.clip(length / 5.5, 2, 5)), scale.log)
    return ticks, format_ticks(ticks, scale.log)


# ---------------------------------------------------------------- solver
def _wrap(text: str, width: float, size: float) -> str:
    """Break a title at spaces so that it fits the width."""
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            trial = f"{line} {word}".strip()
            if line and trial.count("<") == 2 * trial.count("</") and text_size(trial, size)[0] > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return "\n".join(lines)


def solve(panels: list[list[Panel | None]], width: float, ratios=None, letters=None, colorbars: str = "right",
          gap: float = 2.5, max_height: float | None = None) -> Layout:
    """
    Place the panels of a grid.

    Parameters
    ----------
    panels : rows of panels; None leaves a cell empty.
    width : total width in mm.
    ratios : relative widths of the columns.
    letters : one label per panel in reading order ("" for none).
    colorbars : "right" (beside the last panel of a row that uses a scale) or "bottom" (below the last one of a column).
    gap : space between columns in mm, in addition to the gutters.
    max_height : largest total height of the panels in mm, without the gutters.
    """
    theme = get_theme()
    n_rows, n_columns = len(panels), max(len(row) for row in panels)
    ratios = np.ones(n_columns) if ratios is None else np.asarray(ratios, float)
    letters = list(letters) if letters is not None else []
    cells: list[Cell] = []
    for r, row in enumerate(panels):
        for c, panel in enumerate(row):
            if panel is not None:
                letter = letters[len(cells)] if len(cells) < len(letters) else ""
                cells.append(Cell(panel, r, c, panel_limits(panel), letter=letter))
    if not cells:
        raise ValueError("a figure needs at least one panel")

    # which panel carries the colour bar of a scale
    owners: list[tuple[Cell, ColorScale]] = []
    for cell in cells:
        if not cell.panel.colorbar:
            continue
        for scale in cell.panel.scales():
            line = (lambda other: other.row == cell.row) if colorbars == "right" else (lambda other: other.column == cell.column)
            owners = [(other, owned_scale) for other, owned_scale in owners if not (owned_scale is scale and line(other))]
            owners.append((cell, scale))
    owned = {id(cell): [owned_scale for other, owned_scale in owners if other is cell] for cell in cells}

    label_height = 1.2 * theme.text_size * 25.4 / 72
    tick_height = 1.2 * theme.small_size * 25.4 / 72
    tick = theme.tick_length * 25.4 / 72
    column_width = (width - 2 * MARGIN - gap * (n_columns - 1)) * ratios / ratios.sum() * 0.85
    row_height = np.full(n_rows, 30.0)
    original_limits = [cell.limits for cell in cells]

    figure_entries: dict[str, LegendEntry] = {}
    for cell in cells:
        entries = legend_entries(cell.panel)
        if cell.panel.legend == "figure":
            figure_entries.update({e.label: e for e in entries if e.label not in figure_entries})
        elif cell.panel.legend:
            cell.legend = entries

    for _ in range(4):
        left, right = np.zeros(n_columns), np.zeros(n_columns)
        top, bottom = np.zeros(n_rows), np.zeros(n_rows)
        for cell, limits in zip(cells, original_limits):
            panel, panel_width = cell.panel, float(column_width[cell.column])
            cell.limits = _room_for_scalebar(panel, limits, panel_width)
            (x0, x1), (y0, y1) = cell.limits
            if panel.kind == "map":
                panel_height = panel_width * (y1 - y0) / (x1 - x0)
            else:
                panel_height = panel_width * panel.aspect if panel.aspect else float(row_height[cell.row])
            need_left = need_right = need_bottom = 0.0
            if panel.kind == "xy":
                cell.xticks, cell.rotate = _ticks(panel.x, cell.limits[0], panel_width, True)
                cell.yticks, _ = _ticks(panel.y, cell.limits[1], panel_height, False)
                if panel.y.visible:
                    widest = max([text_size(label, theme.small_size)[0] for label in cell.yticks[1]], default=0.0)
                    lines = panel.y.label.count("\n") + 1 if panel.y.label else 0
                    need_left = tick + GAP + widest + (GAP + lines * label_height if lines else 0.0)
                if panel.x.visible:
                    sizes = [text_size(label, theme.small_size) for label in cell.xticks[1]]
                    depth = max([(a + b) * SQRT_HALF if cell.rotate else b for a, b in sizes], default=0.0)
                    need_bottom = tick + GAP + depth + (GAP / 2 + label_height * (panel.x.label.count("\n") + 1) if panel.x.label else 0.0)
                    if sizes and not cell.rotate:                                      # half of the last label sticks out
                        last = _fraction(cell.xticks[0][-1], *cell.limits[0], panel.x.log)
                        need_right = max(0.0, sizes[-1][0] / 2 - (1 - float(last)) * panel_width)
                    elif sizes:
                        first = _fraction(cell.xticks[0][0], *cell.limits[0], panel.x.log)
                        need_left = max(need_left, (sizes[0][0] + sizes[0][1]) * SQRT_HALF - float(first) * panel_width)
            if panel.row_label:
                need_left = max(need_left, label_height + GAP)
            for scale in owned[id(cell)]:
                ticks, labels = _colorbar_ticks(scale, min(panel_height, 28.0) if colorbars == "right" else panel_width)
                if colorbars == "right":
                    widest = max([text_size(label, theme.small_size)[0] for label in labels], default=0.0)
                    need_right += BAR_GAP + BAR_WIDTH + tick / 2 + GAP + widest + (GAP + label_height if scale.label else 0.0)
                else:
                    need_bottom += BAR_GAP + BAR_WIDTH + tick / 2 + GAP + tick_height + (label_height if scale.label else 0.0)
            left[cell.column], right[cell.column] = max(left[cell.column], need_left), max(right[cell.column], need_right)
            bottom[cell.row] = max(bottom[cell.row], need_bottom)
        column_width = (width - 2 * MARGIN - gap * (n_columns - 1) - left.sum() - right.sum()) * ratios / ratios.sum()
        if column_width.min() < 5.0:
            raise ValueError(f"{n_columns} columns do not fit into {width:.0f} mm; use fewer columns or a wider figure")

        # row heights: maps and panels with a fixed aspect decide, the others follow
        for row in range(n_rows):
            fixed, free = [], []
            for cell in (other for other in cells if other.row == row):
                panel_width = column_width[cell.column]
                (x0, x1), (y0, y1) = cell.limits
                if cell.panel.kind == "map":
                    fixed.append(panel_width * (y1 - y0) / (x1 - x0))
                elif cell.panel.aspect:
                    fixed.append(panel_width * cell.panel.aspect)
                else:
                    free.append(float(np.clip(0.72 * panel_width, 22.0, 55.0)))
            row_height[row] = max(fixed) if fixed else max(free, default=0.0)
        if max_height is not None and row_height.sum() > max_height:
            row_height *= max_height / row_height.sum()

        for cell in cells:
            room = left[cell.column] + column_width[cell.column] + right[cell.column]
            letter_width = text_size(cell.letter, theme.letter_size, bold=True)[0] + 1.2 if cell.letter else 0.0
            cell.title = _wrap(cell.panel.title, room - letter_width, theme.text_size) if cell.panel.title else ""
            lines = cell.title.count("\n") + 1 if cell.title else (1 if cell.letter else 0)
            top[cell.row] = max(top[cell.row], (1.2 * lines - 0.2) * label_height + 1.3 if lines else 0.6)

    rows_of_legend = legend_rows(list(figure_entries.values()), width - 2 * MARGIN)
    legend_height = len(rows_of_legend) * (tick_height + 0.5) + (1.6 if rows_of_legend else 0.0)
    row_gap = 1.6
    height = 2 * MARGIN + top.sum() + row_height.sum() + bottom.sum() + row_gap * (n_rows - 1) + legend_height

    # positions, measured from the lower left corner
    x_start = MARGIN + np.cumsum(np.r_[0, (left + column_width + right + gap)[:-1]])
    y_top = height - MARGIN - np.cumsum(np.r_[0, (top + row_height + bottom + row_gap)[:-1]])
    for cell in cells:
        row, column, panel = cell.row, cell.column, cell.panel
        panel_width = float(column_width[column])
        (x0, x1), (y0, y1) = cell.limits
        panel_height = panel_width * (y1 - y0) / (x1 - x0) if panel.kind == "map" else (panel_width * panel.aspect if panel.aspect else float(row_height[row]))
        panel_height = min(panel_height, float(row_height[row]))
        panel_top = y_top[row] - top[row]
        cell.outer_left = float(x_start[column])
        cell.rect = (float(x_start[column] + left[column]), float(panel_top - panel_height), panel_width, float(panel_height))
        if panel.kind == "map" and panel_height < panel_width * (y1 - y0) / (x1 - x0) - 1e-6:    # limited height: keep equal units
            shrink = panel_height / (panel_width * (y1 - y0) / (x1 - x0))
            cell.rect = (cell.rect[0] + panel_width * (1 - shrink) / 2, cell.rect[1], panel_width * shrink, panel_height)
        _scalebar(cell)

        offset = 0.0
        for scale in owned[id(cell)]:
            px, py, pw, ph = cell.rect
            if colorbars == "right":
                length = min(ph, 28.0)
                ticks, labels = _colorbar_ticks(scale, length)
                rect = (px + pw + BAR_GAP + offset, py + (ph - length) / 2, BAR_WIDTH, length)
                widest = max([text_size(t, theme.small_size)[0] for t in labels], default=0.0)
                offset += BAR_GAP + BAR_WIDTH + tick / 2 + GAP + widest + (GAP + label_height if scale.label else 0.0)
            else:
                length = 0.8 * pw
                ticks, labels = _colorbar_ticks(scale, length)
                axis_depth = tick + GAP + tick_height + (GAP / 2 + label_height if panel.x.label else 0) if panel.kind == "xy" else 0.0
                rect = (px + 0.1 * pw, py - axis_depth - offset - BAR_GAP - BAR_WIDTH, length, BAR_WIDTH)
                offset += BAR_GAP + BAR_WIDTH + tick / 2 + GAP + tick_height + (label_height if scale.label else 0.0)
            cell.colorbars.append(ColorBar(scale, rect, colorbars != "right", ticks, labels))
        if cell.legend:
            _place_legend(cell)
    return Layout(float(width), float(height), cells, list(figure_entries.values()), MARGIN)


def _place_legend(cell: Cell) -> None:
    """Free corner for the legend of a panel; if there is none, room is made above the data."""
    panel, theme = cell.panel, get_theme()
    if panel.legend != "auto":
        cell.legend_corner = panel.legend
        return
    if panel.kind == "3d":
        return
    widest = max(text_size(e.label, theme.small_size)[0] for e in cell.legend)
    line = 1.25 * theme.small_size * 25.4 / 72
    box = min((widest + KEY_WIDTH + KEY_GAP + 2.0) / cell.rect[2], 1.0), min((line * len(cell.legend) + 1.6) / cell.rect[3], 0.9)
    occupied = {corner: _occupancy(panel, cell.limits, _corner_box(corner, *box)) for corner in CORNERS}
    cell.legend_corner = min(CORNERS, key=lambda corner: occupied[corner])
    if occupied[cell.legend_corner] > 0 and panel.kind == "xy" and panel.y.limits is None:
        low, high = cell.limits[1]
        stretch = 1.0 / (1.0 - box[1])
        high = low * (high / low) ** stretch if panel.y.log else low + (high - low) * stretch
        cell.limits = cell.limits[0], (low, high)
        cell.yticks, _ = _ticks(panel.y, cell.limits[1], cell.rect[3], False)
        occupied = {corner: _occupancy(panel, cell.limits, _corner_box(corner, *box)) for corner in CORNERS[:2]}
        cell.legend_corner = min(occupied, key=occupied.get)                          # type: ignore[arg-type]
