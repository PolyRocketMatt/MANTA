"""Rigid alignment: matched tissue bins, their residuals and the pose after every pass."""
from __future__ import annotations

import numpy as np

from ._cells import cell_points, common_limits, subsample
from ._figure import plot_function
from ._marks import Axis, Bars, Line, Panel, Points, Rule, segments
from ._theme import get_theme
from .alignment import plot_overlay


__all__ = ["plot_rigid_matches", "plot_rigid_poses", "plot_rigid_residuals", "plot_rigid_summary"]


def _bins(size: float) -> str:
    return f"<i>b</i> = {size:g} µm"


@plot_function
def plot_rigid_matches(passes, target, max_points: int | None = 6000) -> list[list[Panel]]:
    """
    Matched bins of every pass: accepted (top) and rejected (bottom).

    Parameters
    ----------
    passes : list
        Output of :func:`rigid_trace`.
    target : (N_B, 2) array
    """
    theme = get_theme()
    axes = common_limits(target, *(p["before"] for p in passes))
    rows = []
    for row, (word, color) in enumerate((("accepted", theme.primary), ("rejected", theme.accent))):
        panels = []
        for column, p in enumerate(passes):
            keep = p["accepted"] if word == "accepted" else ~p["accepted"]
            a, b = p["source"][keep], p["target"][keep]
            panel = Panel(kind="map", title=f"{_bins(p['bin_size'])}: {keep.sum()} of {len(keep)} {word}", legend="figure", scalebar=None if row + column == 0 else 0)
            for coords in (target, p["before"]):
                panel.marks.append(cell_points(coords, subsample(len(coords), max_points), color="#DCDCDC", s=0.16))
            panel.marks += [segments(a[:, 0], a[:, 1], b[:, 0], b[:, 1], color=color, width=0.8, label=f"{word} match"),
                            Points(a[:, 0], a[:, 1], color=theme.source, size=2.6, edge="white", edge_width=0.25, label="source bin",
                                   hover={"similarity": p["similarity"][keep], "residual (µm)": p["residual"][keep]}),
                            Points(b[:, 0], b[:, 1], color=theme.target, size=2.6, edge="white", edge_width=0.25, label="target bin",
                                   hover={"similarity": p["similarity"][keep], "residual (µm)": p["residual"][keep]})]
            panel.x, panel.y = axes
            panels.append(panel)
        rows.append(panels)
    return rows


@plot_function
def plot_rigid_poses(passes, target, max_points: int | None = None) -> list[Panel]:
    """Source on target before the rigid alignment and after each pass."""
    steps = [("input", passes[0]["before"])] + [(f"after {_bins(p['bin_size'])}", p["after"]) for p in passes]
    axes = common_limits(target, *(coords for _, coords in steps))
    panels = []
    for i, (title, coords) in enumerate(steps):
        panel = plot_overlay.panel(coords, target, title=title, max_points=max_points)
        panel.x, panel.y = axes
        panel.scalebar = None if i == 0 else 0
        panels.append(panel)
    return panels


@plot_function
def plot_rigid_residuals(passes, title: str = "", seed: int = 0) -> Panel:
    """
    Distance between the two centroids of every match after the fit of its pass, in bin sizes.

    A gap between accepted and rejected matches shows that the tolerance separates them clearly.
    """
    theme, rng = get_theme(), np.random.default_rng(seed)
    panel = Panel(title=title, aspect=0.62, legend="figure", x=Axis("bin size (µm)", limits=(-0.5, len(passes) - 0.5), ticks=range(len(passes)),
                                                                    ticktext=[f"{p['bin_size']:g}" for p in passes]),
                  y=Axis("residual / bin size", log=True))
    for k, p in enumerate(passes):
        x = k + rng.uniform(-0.24, 0.24, len(p["residual"]))
        y = np.maximum(p["residual"] / p["bin_size"], 1e-3)
        for keep, color, marker, label in ((p["accepted"], theme.primary, "o", "accepted match"), (~p["accepted"], theme.accent, "x", "rejected match")):
            panel.marks.append(Points(x[keep], y[keep], color=color, marker=marker, size=2.4, label=label, hover={"residual (µm)": p["residual"][keep]}))
        limit = p["tolerance"] / p["bin_size"]
        panel.marks.append(Line([k - 0.42, k + 0.42], [limit, limit], color=theme.ink, dash="dash", width=0.8, label="tolerance"))
    return panel


@plot_function
def plot_rigid_summary(rigid) -> list[Panel]:
    """Number of matches, share of accepted matches and their mean similarity for every bin size."""
    theme = get_theme()
    history = [h for h in rigid.history if h.get("status") == "ok"]
    x = np.arange(len(history))
    axis = lambda: Axis("bin size (µm)", limits=(-0.6, len(x) - 0.4), ticks=x, ticktext=[f"{h['scale']:g}" for h in history])
    matches, accepted = (np.array([h[k] for h in history], float) for k in ("n_matches", "n_inliers"))
    similarity = np.array([h["mean_cosine_sim_inliers"] for h in history])
    return [Panel([Bars(x, matches, "#C9CDD4", label="all"), Bars(x, accepted, theme.primary, label="accepted")], x=axis(), y=Axis("matches"), legend="auto"),
            Panel([Bars(x, 100 * accepted / matches, theme.primary)], x=axis(), y=Axis("accepted (%)", limits=(0, 100))),
            Panel([Line(x, similarity, marker="o")], x=axis(), y=Axis("mean cosine similarity", limits=(min(0.0, similarity.min()), 1.0)))]
