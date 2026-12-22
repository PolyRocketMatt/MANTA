"""Point stage: learned parameters, correspondences, matched and unmatched tissue."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..config import PairwiseConfig
from ..core.graph import median_spacing
from ._cells import cell_points, value_map
from ._compute import correspondences
from ._figure import plot_function
from ._marks import Axis, Bars, ColorScale, Line, Panel, Points, Rule, Text
from ._theme import get_theme


__all__ = ["plot_outlier_probability", "plot_support", "plot_entropy", "plot_tear_map", "plot_convergence", "plot_acceptance_test",
           "plot_match_residuals", "plot_correspondence", "plot_calibration"]


@plot_function
def plot_outlier_probability(result, title: str = "outlier probability (target)", max_points: int | None = None) -> Panel:
    """Probability that a target cell has no counterpart in the source (missing or damaged tissue)."""
    return value_map(result.target_coords, result.outlier_prob, ColorScale(get_theme().sequential, 0.0, 1.0, "probability"), title, max_points)


@plot_function
def plot_support(result, title: str = "support (source)", max_points: int | None = None) -> Panel:
    """Matched mass of every source cell relative to the mean; values near zero have no counterpart in the target."""
    scale = ColorScale.of(result.support, get_theme().diverging, "relative support", vmin=0.0, vmax=2.0, center=1.0)
    return value_map(result.source_coords, result.support, scale, title, max_points)


@plot_function
def plot_entropy(result, title: str = "match entropy (target)", max_points: int | None = None) -> Panel:
    """Entropy of the correspondence of every target cell: exp(entropy) is the effective number of partners."""
    return value_map(result.target_coords, result.entropy, ColorScale.of(result.entropy, get_theme().uncertainty, "entropy (nat)"), title, max_points)


@plot_function
def plot_tear_map(result, title: str = "relaxed bending") -> Panel:
    """Relaxation 1 - λ of every bending stencil; zero everywhere unless the option ``tears`` is used."""
    centres, relaxation = result.tear_map()
    return Panel([cell_points(result.source_coords, color=get_theme().faint),
                  Points(centres[:, 0], centres[:, 1], values=relaxation, scale=ColorScale(get_theme().sequential, 0.0, 1.0, "1 − λ"), size=2.4)],
                 kind="map", title=title)


_TRACES = {
    "sigma": ("kernel width σ (µm)", False), "w": ("outlier weight <i>w</i>", False), "nu": ("label noise ν", False),
    "alpha": ("smoothness α", True), "change": ("largest step (µm)", True), "loglik": ("log-likelihood", False),
    "gain": ("gain (nat)", False), "k": ("candidates <i>k</i>", False), "min_detJ": ("smallest area ratio", False),
}


@plot_function
def plot_convergence(result, quantities: Sequence[str] = ("sigma", "w", "nu", "alpha", "change", "gain", "k", "min_detJ"), ncols: int = 4,
                     tolerance: float | None = PairwiseConfig.point_tol,
                     fold_threshold: float | None = PairwiseConfig.fold_threshold) -> list[list[Panel]]:
    """
    Parameters and diagnostics of the point stage at every iteration.

    Parameters
    ----------
    quantities : any of "sigma", "w", "nu", "alpha", "change", "loglik", "gain", "k", "min_detJ"
    tolerance : float, optional
        Stopping tolerance in cell spacings (``point_tol``), drawn into the panel of "change".
    fold_threshold : float, optional
        Lower bound of the Jacobian determinant, drawn into the panel of "min_detJ".
    """
    history = [h for h in result.history_point if "iter" in h]
    if not history:
        raise ValueError("the result has no iterations of the point stage")
    unknown = set(quantities) - set(_TRACES)
    if unknown:
        raise ValueError(f"unknown quantities {sorted(unknown)}; possible: {list(_TRACES)}")
    iteration, theme = np.array([h["iter"] + 1 for h in history]), get_theme()
    panels = []
    for name in quantities:
        label, log = _TRACES[name]
        values = np.array([h[name] for h in history], float)
        panel = Panel([Line(iteration, values, marker="o", marker_size=2.0, hover={"iteration": iteration, name: values})], aspect=0.72,
                      x=Axis("iteration", n_ticks=4), y=Axis(label, log=log, n_ticks=4))
        limit = {"change": None if tolerance is None else tolerance * median_spacing(result.source_coords), "min_detJ": fold_threshold}.get(name)
        if limit is not None:
            panel.marks.append(Rule(limit, color=theme.accent))
            panel.marks.append(Text(iteration[-1], limit, "tolerance" if name == "change" else "bound", color=theme.accent, ha="right", va="bottom"))
        panels.append(panel)
    return [panels[i:i + ncols] for i in range(0, len(panels), ncols)]


@plot_function
def plot_acceptance_test(result, tolerance: float = PairwiseConfig.point_gate_tol) -> Panel:
    """Misfit of the finest density images for the field of the image stage and of the point stage, with the acceptance limit."""
    gate = next((h for h in result.history_point if "gate_eA" in h), None)
    if gate is None:
        raise ValueError("no acceptance test was made (point_mode is not 'auto')")
    theme, energies = get_theme(), np.array([gate["gate_eA"], gate["gate_eB"]])
    limit = (1 + tolerance) * energies[0]
    return Panel([Bars([0, 1], energies, [theme.context, theme.primary], width=0.6), Rule(limit, color=theme.accent),
                  Text(-0.45, limit, f"limit (+{100 * tolerance:g} %)", color=theme.accent, va="bottom")], aspect=0.9, legend=None,
                 title="accepted" if gate["accepted"] else "rejected", x=Axis(ticks=[0, 1], ticktext=["image\nstage", "point\nstage"], limits=(-0.5, 1.5)),
                 y=Axis("image energy", limits=(0, 1.18 * max(limit, energies.max()))))


@plot_function
def plot_match_residuals(result, min_support: float = 0.2, bins: int = 60) -> list[Panel]:
    """
    Offset between every warped source cell and the mean position of its partners.

    Left: length of the offset on the tissue (cells with less support than ``min_support`` are grey). Right: distribution of
    the two components, which should be centred at zero.
    """
    theme = get_theme()
    keep = result.support > min_support
    offset = np.full((len(result.n), 2), np.nan)
    offset[keep] = result.m[keep] / result.n[keep, None] - result.transform()[keep]
    length = np.linalg.norm(offset, axis=1)
    reach = float(np.nanpercentile(np.abs(offset), 99.5))
    edges = np.linspace(-reach, reach, bins + 1)
    histogram = Panel(aspect=0.75, legend="auto", x=Axis("offset (µm)", limits=(-reach, reach)), y=Axis("share of cells (%)"))
    for c, (color, name) in enumerate(((theme.primary, "x"), (theme.accent, "y"))):
        share = 100 * np.histogram(offset[keep, c], edges)[0] / keep.sum()
        histogram.marks.append(Line(np.repeat(edges, 2)[1:-1], np.repeat(share, 2), color=color, label=f"{name}: median {np.median(offset[keep, c]):+.1f} µm".replace("-", "−")))
    histogram.marks.append(Rule(0.0, axis="x"))
    histogram.y.limits = (0, 1.3 * max(float(np.max(m.y)) for m in histogram.marks if isinstance(m, Line)))
    return [value_map(result.source_coords, length, ColorScale.of(length, theme.sequential, "offset (µm)", vmin=0.0)), histogram]


@plot_function
def plot_correspondence(result, model, sections: tuple[int, int] = (0, 1), cells: Sequence[int] | None = None, config=None, matches: dict | None = None,
                        seed: int = 0) -> list[Panel]:
    """
    Candidate partners of single target cells; the area of a source cell is its responsibility.

    Parameters
    ----------
    cells : sequence of int, optional
        Target cells (default: three cells with low, median and high entropy).
    matches : dict, optional
        Output of :func:`correspondences`, to avoid computing it again.
    """
    theme, sigma = get_theme(), float(np.sqrt(result.sigma2))
    matches = matches or correspondences(result, model, sections, config)
    if cells is None:
        inliers = np.flatnonzero(matches["outlier"] < 0.5)
        order = inliers[np.argsort(matches["entropy"][inliers])]
        cells = [int(order[int(q * (len(order) - 1))]) for q in (0.02, 0.5, 0.98)]
    warped, target = result.transform(), result.target_coords
    angle, panels = np.linspace(0, 2 * np.pi, 121), []
    scale = ColorScale(theme.sequential, 0.0, float(max(matches["responsibility"][j].max() for j in cells)), "responsibility")
    for i, j in enumerate(cells):
        index, share, centre = matches["index"][j], matches["responsibility"][j], target[j]
        reach = 3.4 * sigma
        others = np.setdiff1d(np.flatnonzero((np.abs(warped - centre) < 0.97 * reach).all(1)), index)
        order = np.argsort(share)
        order = order[(np.abs(warped[index[order]] - centre) < 0.97 * reach).all(1)]
        panels.append(Panel([Line(centre[0] + 3 * sigma * np.cos(angle), centre[1] + 3 * sigma * np.sin(angle), color=theme.context, width=0.6, dash="dash", label="3σ"),
                             Points(warped[others, 0], warped[others, 1], color=theme.faint, size=2.2),
                             Points(warped[index[order], 0], warped[index[order], 1], values=share[order], scale=scale, size=3.6, edge="white", edge_width=0.2,
                                    hover={"source cell": index[order], "responsibility": share[order]}),
                             Points(centre[:1], centre[1:], color=theme.highlight, marker="D", size=3.8, label="target cell", hover={"cell": np.array([j])})],
                            kind="map", legend="figure", scalebar=None if i == 0 else 0, x=Axis(limits=(centre[0] - reach, centre[0] + reach)),
                            y=Axis(limits=(centre[1] - reach, centre[1] + reach)),
                            title=f"{np.exp(matches['entropy'][j]):.0f} effective partners,\noutlier {100 * matches['outlier'][j]:.0f} %"))
    return panels


@plot_function
def plot_calibration(mapped, truth, sd, bins: int = 50, title: str | None = None) -> Panel:
    """
    Errors in units of their posterior standard deviation against the standard normal density (needs the true positions).

    Errors beyond five standard deviations are outside the range shown; their share is given in the legend.
    """
    theme = get_theme()
    z = ((np.asarray(mapped) - np.asarray(truth)) / np.maximum(np.asarray(sd)[:, None], 1e-12)).ravel()
    edges, grid = np.linspace(-5, 5, bins + 1), np.linspace(-5, 5, 201)
    density = np.histogram(z, edges)[0] / len(z) / np.diff(edges)
    outside = 100 * float((np.abs(z) > 5).mean())
    return Panel([Bars((edges[:-1] + edges[1:]) / 2, density, theme.secondary, width=float(edges[1] - edges[0]),
                       label=f"observed: {100 * float((np.abs(z) < 2).mean()):.0f} % within 2 sd, {outside:.1f} % beyond 5"),
                  Line(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color=theme.accent, label="calibrated: 95 % within 2 sd")],
                 title=title or "", aspect=0.65, legend="figure", x=Axis("error / posterior sd", limits=(-5, 5)), y=Axis("density"))
