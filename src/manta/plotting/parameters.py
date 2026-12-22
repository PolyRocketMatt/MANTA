"""Parameters: learned values against their start, configuration against its defaults, and parameter sweeps."""
from __future__ import annotations

from dataclasses import fields
from typing import Mapping, Sequence

import numpy as np

from ..config import PairwiseConfig
from ..core.graph import median_spacing
from ..registration._common import _smoothness_from_scale
from ._figure import plot_function
from ._marks import Axis, Panel, Points, Rule, Span, Text, segments
from ._theme import get_theme


__all__ = ["plot_learned_parameters", "plot_config", "plot_sweep"]


@plot_function
def plot_learned_parameters(result, config=None) -> Panel:
    """
    Final value of every learned parameter of the point stage relative to its starting value (logarithmic axis).

    The numbers at the right are the start and the final value.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    config : PairwiseConfig, optional
        Configuration of the registration, which holds the starting values.
    """
    config, theme = config or PairwiseConfig(), get_theme()
    points = np.r_[result.source_coords, result.target_coords]
    extent, spacing = float((points.max(0) - points.min(0)).max()), median_spacing(result.source_coords)
    rows = [("kernel width σ (µm)", config.point_sigma_start * spacing, float(np.sqrt(result.kernel_variance))),
            ("outlier weight <i>w</i>", config.outlier_weight_init, result.outlier_weight),
            ("label noise ν", config.label_noise_init, result.label_noise),
            ("smoothness α", _smoothness_from_scale(result.lattice.n_control, extent, config.deformation_scale), result.smoothness)]
    names, starts, finals = zip(*rows)
    y = np.arange(len(rows))[::-1].astype(float)
    ratio = np.array([final / start for start, final in zip(starts, finals)])
    low, high = min(ratio.min(), 1.0) / 1.6, max(ratio.max(), 1.0) * 1.6
    panel = Panel([Rule(1.0, axis="x"), segments(np.ones(len(y)), y, ratio, y, color=theme.context, width=1.2),
                   Points(np.ones(len(y)), y, color="white", edge=theme.context, edge_width=0.8, size=4.0, label="start"),
                   Points(ratio, y, color=theme.primary, size=4.5, label="learned", hover={"start": np.array(starts), "final": np.array(finals)})],
                  aspect=0.42, legend="figure", x=Axis("value relative to the start", log=True, limits=(low, high)),
                  y=Axis(ticks=y, ticktext=list(names), limits=(-0.6, len(y) - 0.2)))
    for position, start, final in zip(y, starts, finals):
        panel.marks.append(Text(high, position + 0.18, f"{start:.3g} → {final:.3g}", ha="right"))
    return panel


def _format(value) -> str:
    """Short text for a configuration value."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_format(v) for v in value) + ")"
    return "none" if value is None else str(value)


@plot_function
def plot_config(config, ncols: int = 3, title: str = "") -> list[Panel]:
    """
    All values of a configuration object; values that differ from the default are highlighted, with the default behind them.

    Parameters
    ----------
    config : PairwiseConfig, StackConfig, DomainConfig or RepresentationConfig
        Configuration to show.
    ncols : int
        Number of columns.
    title : str
        Title above the first column.
    """
    theme, default_config = get_theme(), type(config)()
    names = [field.name for field in fields(config)]
    per_column = int(np.ceil(len(names) / ncols))
    panels = []
    for column in range(ncols):
        panel = Panel(kind="blank", title=title if column == 0 else "", aspect=0.062 * per_column, legend=None, x=Axis(limits=(0, 1)), y=Axis(limits=(-per_column, 0)))
        for row, name in enumerate(names[column * per_column:(column + 1) * per_column]):
            value, default = getattr(config, name), getattr(default_config, name)
            changed = value != default
            text = _format(value) + (f"  (default {_format(default)})" if changed else "")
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
    label : str
        Label of the measured quantity.
    band : (low, high), optional
        Range that is explained by chance alone, for example by the random seed.
    highlight : sequence of str
        Parameters to draw in the accent colour.
    log : bool
        Use a logarithmic axis.
    baseline_label, band_label : str
        Entries of the baseline and the band in the legend.
    """
    theme = get_theme()
    ticks, ticktext, marks, y = [], [], [], 0.0
    run_x, run_y, mean_x, mean_y, colors, stripes = [], [], [], [], [], []
    for i, (parameter, settings) in enumerate(results.items()):
        top = y + 0.5
        for setting, values in settings.items():
            values = np.atleast_1d(np.asarray(values, float))
            ticks.append(y), ticktext.append(f"{parameter} = {setting}")
            run_x += values.tolist()
            run_y += [y] * len(values)
            mean_x.append(float(np.nanmean(values))), mean_y.append(y)
            colors.append(theme.accent if parameter in highlight else theme.primary)
            y -= 1.0
        if i % 2 == 0:
            stripes.append(Span(y + 0.5, top, axis="y", color=theme.context, alpha=0.09))
    if band is not None:
        marks.append(Span(band[0], band[1], axis="x", color=theme.secondary, alpha=0.25, label=band_label or None))
    marks += stripes
    if baseline is not None:
        marks.append(Rule(baseline, axis="x", color=theme.ink, label=baseline_label))
    marks += [Points(run_x, run_y, color=theme.context, size=1.9, label="single run"), Points(mean_x, mean_y, color=colors, size=3.8, label="mean", hover={"mean": np.array(mean_x)})]
    return Panel(marks, legend="figure", aspect=0.045 * len(ticks) + 0.12, x=Axis(label, log=log), y=Axis(ticks=ticks, ticktext=ticktext, limits=(y + 0.5, 0.5)))
