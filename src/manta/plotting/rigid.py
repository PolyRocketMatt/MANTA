"""Rigid alignment: matched tissue bins, their residuals and the pose after every pass."""
from __future__ import annotations

import numpy as np

from ._cells import cell_points, common_limits, subsample
from ._figure import plot_function
from ._marks import Arrows, Axis, Bars, Line, Panel, Points, segments
from ._theme import get_theme
from .alignment import plot_overlay


__all__ = ["plot_rigid_matches", "plot_rigid_poses", "plot_rigid_residuals", "plot_rigid_summary"]


def _bin_label(size: float) -> str:
    return f"<i>b</i> = {size:g} µm"


@plot_function
def plot_rigid_matches(passes, target, max_points: int | None = 6000, arrows: bool = False) -> list[list[Panel]]:
    """
    Matched bins of every pass: accepted (top) and rejected (bottom).

    Parameters
    ----------
    passes : list of dict
        Output of :func:`rigid_trace`.
    target : (n_target, 2) array
        Positions of the target cells.
    max_points : int, optional
        Random subset of this size per section in the background.
    arrows : bool
        Draw every match as an arrow from the source bin to the target bin instead of a line.
    """
    theme = get_theme()
    axes = common_limits(target, *(entry["before"] for entry in passes))
    rows = []
    for row, (word, color) in enumerate((("accepted", theme.primary), ("rejected", theme.accent))):
        panels = []
        for column, entry in enumerate(passes):
            keep = entry["accepted"] if word == "accepted" else ~entry["accepted"]
            source_bins, target_bins = entry["source"][keep], entry["target"][keep]
            panel = Panel(kind="map", title=f"{_bin_label(entry['bin_size'])}: {keep.sum()} of {len(keep)} {word}", legend="figure",
                          scalebar=None if row + column == 0 else 0)
            for coords in (target, entry["before"]):
                panel.marks.append(cell_points(coords, subsample(len(coords), max_points), color="#DCDCDC", s=0.16))
            lines = segments(source_bins[:, 0], source_bins[:, 1], target_bins[:, 0], target_bins[:, 1], color=color, width=0.8, label=f"{word} match")
            if arrows:
                lines = Arrows(*source_bins.T, *(target_bins - source_bins).T, color=color, width=1.5, label=f"{word} match" if keep.any() else None)
            panel.marks += [lines,
                            Points(source_bins[:, 0], source_bins[:, 1], color=theme.source, size=2.6, edge="white", edge_width=0.25, label="source bin",
                                   hover={"similarity": entry["similarity"][keep], "residual (µm)": entry["residual"][keep]}),
                            Points(target_bins[:, 0], target_bins[:, 1], color=theme.target, size=2.6, edge="white", edge_width=0.25, label="target bin",
                                   hover={"similarity": entry["similarity"][keep], "residual (µm)": entry["residual"][keep]})]
            panel.x, panel.y = axes
            panels.append(panel)
        rows.append(panels)
    return rows


@plot_function
def plot_rigid_poses(passes, target, max_points: int | None = None) -> list[Panel]:
    """
    Source on target before the rigid alignment and after each pass.

    Parameters
    ----------
    passes : list of dict
        Output of :func:`rigid_trace`.
    target : (n_target, 2) array
        Positions of the target cells.
    max_points : int, optional
        Random subset of this size per section.
    """
    steps = [("input", passes[0]["before"])] + [(f"after {_bin_label(entry['bin_size'])}", entry["after"]) for entry in passes]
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

    Parameters
    ----------
    passes : list of dict
        Output of :func:`rigid_trace`.
    title : str
        Title of the panel.
    seed : int
        Seed of the horizontal scatter that keeps the points apart.
    """
    theme, rng = get_theme(), np.random.default_rng(seed)
    panel = Panel(title=title, aspect=0.62, legend="figure", y=Axis("residual / bin size", log=True),
                  x=Axis("bin size (µm)", limits=(-0.5, len(passes) - 0.5), ticks=range(len(passes)), ticktext=[f"{entry['bin_size']:g}" for entry in passes]))
    for i, entry in enumerate(passes):
        x = i + rng.uniform(-0.24, 0.24, len(entry["residual"]))
        y = np.maximum(entry["residual"] / entry["bin_size"], 1e-3)
        for keep, color, marker, label in ((entry["accepted"], theme.primary, "o", "accepted match"), (~entry["accepted"], theme.accent, "x", "rejected match")):
            panel.marks.append(Points(x[keep], y[keep], color=color, marker=marker, size=2.4, label=label, hover={"residual (µm)": entry["residual"][keep]}))
        limit = entry["tolerance"] / entry["bin_size"]
        panel.marks.append(Line([i - 0.42, i + 0.42], [limit, limit], color=theme.ink, dash="dash", width=0.8, label="tolerance"))
    return panel


@plot_function
def plot_rigid_summary(rigid) -> list[Panel]:
    """
    Number of matches, share of accepted matches and their mean similarity for every bin size.

    Parameters
    ----------
    rigid : RigidAlignment
        Output of :func:`manta.align_rigid`; passes that were skipped or failed are left out.
    """
    theme = get_theme()
    history = [entry for entry in rigid.history if entry.get("status") == "ok"]
    x = np.arange(len(history))
    bin_axis = lambda: Axis("bin size (µm)", limits=(-0.6, len(x) - 0.4), ticks=x, ticktext=[f"{entry['bin_size']:g}" for entry in history])
    matches, accepted = (np.array([entry[key] for entry in history], float) for key in ("n_matches", "n_inliers"))
    similarity = np.array([entry["mean_cosine_sim_inliers"] for entry in history])
    return [Panel([Bars(x, matches, "#C9CDD4", label="all"), Bars(x, accepted, theme.primary, label="accepted")], x=bin_axis(), y=Axis("matches"), legend="auto"),
            Panel([Bars(x, 100 * accepted / matches, theme.primary)], x=bin_axis(), y=Axis("accepted (%)", limits=(0, 100))),
            Panel([Line(x, similarity, marker="o")], x=bin_axis(), y=Axis("mean cosine similarity", limits=(min(0.0, similarity.min()), 1.0)))]
