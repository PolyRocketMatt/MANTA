"""Parameters: learned values against their start, configuration against its defaults, and parameter sweeps."""
from __future__ import annotations

from dataclasses import fields
from typing import Mapping, Sequence

import numpy as np

from ..config import PairwiseConfig
from ..core.graph import median_spacing
from ..registration._common import _alpha_from_scale
from ._figure import plot_function
from ._marks import Axis, Panel, Points, Rule, Span, Text, segments
from ._theme import get_theme


__all__ = ["plot_learned_parameters", "plot_config", "plot_sweep"]


@plot_function
def plot_learned_parameters(result, config=None) -> Panel:
    """
    Final value of every learned parameter of the point stage relative to its starting value (logarithmic axis).

    The numbers at the right are the start and the final value.
    """
    config, theme = config or PairwiseConfig(), get_theme()
    points = np.r_[result.source_coords, result.target_coords]
    extent, spacing = float((points.max(0) - points.min(0)).max()), median_spacing(result.source_coords)
    rows = [("kernel width σ (µm)", config.point_sigma_start * spacing, float(np.sqrt(result.sigma2))), ("outlier weight <i>w</i>", config.w_init, result.w),
            ("label noise ν", config.nu_init, result.nu), ("smoothness α", _alpha_from_scale(result.lattice.P, extent, config.deformation_scale), result.alpha)]
    y = np.arange(len(rows))[::-1].astype(float)
    ratio = np.array([final / start for _, start, final in rows])
    low, high = min(ratio.min(), 1.0) / 1.6, max(ratio.max(), 1.0) * 1.6
    panel = Panel([Rule(1.0, axis="x"), segments(np.ones(len(y)), y, ratio, y, color=theme.context, width=1.2),
                   Points(np.ones(len(y)), y, color="white", edge=theme.context, edge_width=0.8, size=4.0, label="start"),
                   Points(ratio, y, color=theme.primary, size=4.5, label="learned", hover={"start": np.array([r[1] for r in rows]), "final": np.array([r[2] for r in rows])})],
                  aspect=0.42, legend="figure", x=Axis("value relative to the start", log=True, limits=(low, high)),
                  y=Axis(ticks=y, ticktext=[r[0] for r in rows], limits=(-0.6, len(y) - 0.2)))
    for position, (_, start, final) in zip(y, rows):
        panel.marks.append(Text(high, position + 0.18, f"{start:.3g} → {final:.3g}", ha="right"))
    return panel


def _format(value) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_format(v) for v in value) + ")"
    return "none" if value is None else str(value)


@plot_function
def plot_config(config, ncols: int = 3, title: str = "") -> list[Panel]:
    """All values of a configuration object; values that differ from the default are highlighted, with the default behind them."""
    theme, default = get_theme(), type(config)()
    names = [f.name for f in fields(config)]
    per_column = int(np.ceil(len(names) / ncols))
    panels = []
    for c in range(ncols):
        panel = Panel(kind="blank", title=title if c == 0 else "", aspect=0.062 * per_column, legend=None, x=Axis(limits=(0, 1)), y=Axis(limits=(-per_column, 0)))
        for row, name in enumerate(names[c * per_column:(c + 1) * per_column]):
            value, usual = getattr(config, name), getattr(default, name)
            changed = value != usual
            text = _format(value) + (f"  (default {_format(usual)})" if changed else "")
            if row % 2 == 0:
                panel.marks.append(Span(-row - 1, -row, axis="y", color=theme.context, alpha=0.10))
            panel.marks += [Text(0.01, -row - 0.5, name, va="center", size=5.5, color=theme.accent if changed else theme.ink),
                            Text(0.99, -row - 0.5, text, va="center", ha="right", size=5.5, color=theme.accent if changed else theme.ink, bold=changed)]
        panels.append(panel)
    return panels


@plot_function
def plot_sweep(results: Mapping[str, Mapping[str, Sequence[float]]], baseline: float | None = None, label: str = "error (µm)", band: tuple[float, float] | None = None,
               highlight: Sequence[str] = (), log: bool = False, baseline_label: str = "default", band_label: str = "") -> Panel:
    """
    Effect of changing one parameter at a time.

    Parameters
    ----------
    results : dict {parameter: {setting: repeated measurements}}
        Every repeat is a small dot and their mean a large one.
    baseline : float, optional
        Value of the default configuration (dashed line).
    band : (low, high), optional
        Range that is explained by chance alone, for example by the random seed.
    highlight : parameters to draw in the accent colour
    """
    theme = get_theme()
    ticks, text, marks, y = [], [], [], 0.0
    small_x, small_y, mean_x, mean_y, colors, stripes = [], [], [], [], [], []
    for g, (parameter, settings) in enumerate(results.items()):
        top = y + 0.5
        for setting, values in settings.items():
            values = np.atleast_1d(np.asarray(values, float))
            ticks.append(y), text.append(f"{parameter} = {setting}")
            small_x += values.tolist()
            small_y += [y] * len(values)
            mean_x.append(float(np.nanmean(values))), mean_y.append(y)
            colors.append(theme.accent if parameter in highlight else theme.primary)
            y -= 1.0
        if g % 2 == 0:
            stripes.append(Span(y + 0.5, top, axis="y", color=theme.context, alpha=0.09))
    if band is not None:
        marks.append(Span(band[0], band[1], axis="x", color=theme.secondary, alpha=0.25, label=band_label or None))
    marks += stripes
    if baseline is not None:
        marks.append(Rule(baseline, axis="x", color=theme.ink, label=baseline_label))
    marks += [Points(small_x, small_y, color=theme.context, size=1.9, label="single run"), Points(mean_x, mean_y, color=colors, size=3.8, label="mean", hover={"mean": np.array(mean_x)})]
    return Panel(marks, legend="figure", aspect=0.045 * len(ticks) + 0.12, x=Axis(label, log=log), y=Axis(ticks=ticks, ticktext=text, limits=(y + 0.5, 0.5)))
