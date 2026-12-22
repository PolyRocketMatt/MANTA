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
    """
    Probability that a target cell has no counterpart in the source; high values mark missing or damaged tissue.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    title : str
        Title of the panel.
    max_points : int, optional
        Random subset of this size.
    """
    return value_map(result.target_coords, result.outlier_probability, ColorScale(get_theme().sequential, 0.0, 1.0, "probability"), title, max_points)


@plot_function
def plot_support(result, title: str = "support (source)", max_points: int | None = None) -> Panel:
    """
    Matched mass of every source cell relative to the mean; values near zero mark cells without a counterpart in the target.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    title : str
        Title of the panel.
    max_points : int, optional
        Random subset of this size.
    """
    scale = ColorScale.of(result.support, get_theme().diverging, "relative support", vmin=0.0, vmax=2.0, center=1.0)
    return value_map(result.source_coords, result.support, scale, title, max_points)


@plot_function
def plot_entropy(result, title: str = "match entropy (target)", max_points: int | None = None) -> Panel:
    """
    Entropy of the correspondence of every target cell: exp(entropy) is the effective number of partners.

    Low values mark cells with one clear partner (or clear outliers), high values ambiguous matches.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    title : str
        Title of the panel.
    max_points : int, optional
        Random subset of this size.
    """
    return value_map(result.target_coords, result.entropy, ColorScale.of(result.entropy, get_theme().uncertainty, "entropy (nat)"), title, max_points)


@plot_function
def plot_tear_map(result, title: str = "relaxed bending") -> Panel:
    """
    Relaxation 1 - λ of every bending stencil (λ: ``result.tear_weights``).

    High values mark places where the field may bend sharply, such as tears. Zero everywhere unless the option ``tears``
    is used.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    title : str
        Title of the panel.
    """
    centres, relaxation = result.tear_map()
    return Panel([cell_points(result.source_coords, color=get_theme().faint),
                  Points(centres[:, 0], centres[:, 1], values=relaxation, scale=ColorScale(get_theme().sequential, 0.0, 1.0, "1 − λ"), size=2.4)],
                 kind="map", title=title)


# axis label and use of a logarithmic axis for every quantity of ``result.point_history``
_QUANTITIES = {
    "sigma": ("kernel width σ (µm)", False), "outlier_weight": ("outlier weight <i>w</i>", False), "label_noise": ("label noise ν", False),
    "smoothness": ("smoothness α", True), "max_change": ("largest step (µm)", True), "log_likelihood": ("log-likelihood", False),
    "gain": ("gain (nat)", False), "n_neighbours": ("candidates <i>k</i>", False), "min_jacobian": ("smallest area ratio", False),
}


@plot_function
def plot_convergence(result, quantities: Sequence[str] = ("sigma", "outlier_weight", "label_noise", "smoothness", "max_change", "gain", "n_neighbours",
                                                          "min_jacobian"),
                     ncols: int = 4, tolerance: float | None = PairwiseConfig.point_tolerance,
                     fold_threshold: float | None = PairwiseConfig.fold_threshold) -> list[list[Panel]]:
    """
    Parameters and diagnostics of the point stage at every iteration.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    quantities : sequence of str
        Keys of ``result.point_history``, one panel each: "sigma", "outlier_weight", "label_noise", "smoothness",
        "max_change", "log_likelihood", "gain", "n_neighbours" or "min_jacobian".
    ncols : int
        Number of columns.
    tolerance : float, optional
        Stopping tolerance in cell spacings (``PairwiseConfig.point_tolerance``), drawn into the panel of "max_change".
    fold_threshold : float, optional
        Lower bound of the Jacobian determinant, drawn into the panel of "min_jacobian".

    Raises
    ------
    ValueError
        If the point stage was not run or a quantity is unknown.
    """
    history = [entry for entry in result.point_history if "iteration" in entry]
    if not history:
        raise ValueError("the result has no iterations of the point stage")
    unknown = set(quantities) - set(_QUANTITIES)
    if unknown:
        raise ValueError(f"unknown quantities {sorted(unknown)}; possible: {list(_QUANTITIES)}")
    iteration, theme = np.array([entry["iteration"] + 1 for entry in history]), get_theme()
    limits = {"max_change": None if tolerance is None else tolerance * median_spacing(result.source_coords), "min_jacobian": fold_threshold}
    panels = []
    for name in quantities:
        label, log = _QUANTITIES[name]
        values = np.array([entry[name] for entry in history], float)
        panel = Panel([Line(iteration, values, marker="o", marker_size=2.0, hover={"iteration": iteration, name: values})], aspect=0.72,
                      x=Axis("iteration", n_ticks=4), y=Axis(label, log=log, n_ticks=4))
        limit = limits.get(name)
        if limit is not None:
            panel.marks.append(Rule(limit, color=theme.accent))
            panel.marks.append(Text(iteration[-1], limit, "tolerance" if name == "max_change" else "bound", color=theme.accent, ha="right", va="bottom"))
        panels.append(panel)
    return [panels[i:i + ncols] for i in range(0, len(panels), ncols)]


@plot_function
def plot_acceptance_test(result, tolerance: float = PairwiseConfig.point_gate_tolerance) -> Panel:
    """
    Misfit of the finest density images for the field of the image stage and of the point stage, with the acceptance limit.

    The field of the point stage is kept if its misfit is below the limit.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    tolerance : float
        Tolerated relative increase of the misfit (``PairwiseConfig.point_gate_tolerance``).

    Raises
    ------
    ValueError
        If the registration made no acceptance test.
    """
    test = next((entry for entry in result.point_history if "energy_image_stage" in entry), None)
    if test is None:
        raise ValueError("no acceptance test was made (point_mode is not 'auto')")
    theme, energies = get_theme(), np.array([test["energy_image_stage"], test["energy_point_stage"]])
    limit = (1 + tolerance) * energies[0]
    return Panel([Bars([0, 1], energies, [theme.context, theme.primary], width=0.6), Rule(limit, color=theme.accent),
                  Text(-0.45, limit, f"limit (+{100 * tolerance:g} %)", color=theme.accent, va="bottom")], aspect=0.9, legend=None,
                 title="accepted" if test["accepted"] else "rejected", x=Axis(ticks=[0, 1], ticktext=["image\nstage", "point\nstage"], limits=(-0.5, 1.5)),
                 y=Axis("image energy", limits=(0, 1.18 * max(limit, energies.max()))))


@plot_function
def plot_match_residuals(result, min_support: float = 0.2, bins: int = 60) -> list[Panel]:
    """
    Offset between every warped source cell and the mean position of its partners.

    Left: length of the offset on the tissue. Right: distribution of the two components, which should be centred at zero.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    min_support : float
        Cells with less support are grey and left out of the distribution.
    bins : int
        Number of histogram bins.
    """
    theme = get_theme()
    keep = result.support > min_support
    offset = np.full((len(result.matched_mass), 2), np.nan)
    offset[keep] = result.matched_sum[keep] / result.matched_mass[keep, None] - result.transform()[keep]
    length = np.linalg.norm(offset, axis=1)
    reach = float(np.nanpercentile(np.abs(offset), 99.5))
    edges = np.linspace(-reach, reach, bins + 1)
    histogram = Panel(aspect=0.75, legend="auto", x=Axis("offset (µm)", limits=(-reach, reach)), y=Axis("share of cells (%)"))
    for component, (color, name) in enumerate(((theme.primary, "x"), (theme.accent, "y"))):
        values = offset[keep, component]
        share = 100 * np.histogram(values, edges)[0] / keep.sum()
        histogram.marks.append(Line(np.repeat(edges, 2)[1:-1], np.repeat(share, 2), color=color, label=f"{name}: median {np.median(values):+.1f} µm".replace("-", "−")))
    histogram.marks.append(Rule(0.0, axis="x"))
    histogram.y.limits = (0, 1.3 * max(float(np.max(mark.y)) for mark in histogram.marks if isinstance(mark, Line)))
    return [value_map(result.source_coords, length, ColorScale.of(length, theme.sequential, "offset (µm)", vmin=0.0)), histogram]


@plot_function
def plot_correspondence(result, domain_model, sections: tuple[int, int] = (0, 1), cells: Sequence[int] | None = None, config=None,
                        matches: dict | None = None, seed: int = 0) -> list[Panel]:
    """
    Candidate partners of single target cells, coloured by their responsibility: the probability of being the partner.

    Other source cells are grey; the dashed circle has a radius of three kernel widths.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    domain_model : DomainModel
        Domains used by the registration.
    sections : (int, int)
        Index of the source and the target section in ``domain_model``.
    cells : sequence of int, optional
        Target cells, one panel each (default: three cells with low, median and high entropy).
    config : PairwiseConfig, optional
        Configuration of the registration.
    matches : dict, optional
        Output of :func:`correspondences`, to avoid computing it again.
    seed : int
        Not used; the default cells are not random.
    """
    theme, sigma = get_theme(), float(np.sqrt(result.kernel_variance))
    matches = matches or correspondences(result, domain_model, sections, config)
    if cells is None:
        inliers = np.flatnonzero(matches["outlier"] < 0.5)
        by_entropy = inliers[np.argsort(matches["entropy"][inliers])]
        cells = [int(by_entropy[int(quantile * (len(by_entropy) - 1))]) for quantile in (0.02, 0.5, 0.98)]
    warped, target = result.transform(), result.target_coords
    angle, panels = np.linspace(0, 2 * np.pi, 121), []
    scale = ColorScale(theme.sequential, 0.0, float(max(matches["responsibility"][cell].max() for cell in cells)), "responsibility")
    reach = 3.4 * sigma
    for i, cell in enumerate(cells):
        candidates, responsibility, centre = matches["index"][cell], matches["responsibility"][cell], target[cell]
        others = np.setdiff1d(np.flatnonzero((np.abs(warped - centre) < 0.97 * reach).all(1)), candidates)
        order = np.argsort(responsibility)                                              # the most probable partner on top
        order = order[(np.abs(warped[candidates[order]] - centre) < 0.97 * reach).all(1)]
        candidates, responsibility = candidates[order], responsibility[order]
        panels.append(Panel([Line(centre[0] + 3 * sigma * np.cos(angle), centre[1] + 3 * sigma * np.sin(angle), color=theme.context, width=0.6, dash="dash", label="3σ"),
                             Points(warped[others, 0], warped[others, 1], color=theme.faint, size=2.2),
                             Points(warped[candidates, 0], warped[candidates, 1], values=responsibility, scale=scale, size=3.6, edge="white", edge_width=0.2,
                                    hover={"source cell": candidates, "responsibility": responsibility}),
                             Points(centre[:1], centre[1:], color=theme.highlight, marker="D", size=3.8, label="target cell", hover={"cell": np.array([cell])})],
                            kind="map", legend="figure", scalebar=None if i == 0 else 0, x=Axis(limits=(centre[0] - reach, centre[0] + reach)),
                            y=Axis(limits=(centre[1] - reach, centre[1] + reach)),
                            title=f"{np.exp(matches['entropy'][cell]):.0f} effective partners,\noutlier {100 * matches['outlier'][cell]:.0f} %"))
    return panels


@plot_function
def plot_calibration(mapped, truth, sd, bins: int = 50, title: str | None = None) -> Panel:
    """
    Errors in units of their posterior standard deviation against the standard normal density (needs the true positions).

    A histogram wider than the curve means that the standard deviations are too small, a narrower one that they are too
    large. Errors beyond five standard deviations are outside the range shown; their share is given in the legend.

    Parameters
    ----------
    mapped : (n_cells, 2) array
        Estimated positions.
    truth : (n_cells, 2) array
        True positions.
    sd : (n_cells,) array
        Posterior standard deviation of every cell, per component.
    bins : int
        Number of histogram bins.
    title : str, optional
        Title of the panel.
    """
    theme = get_theme()
    standardised = ((np.asarray(mapped) - np.asarray(truth)) / np.maximum(np.asarray(sd)[:, None], 1e-12)).ravel()
    edges, x = np.linspace(-5, 5, bins + 1), np.linspace(-5, 5, 201)
    density = np.histogram(standardised, edges)[0] / len(standardised) / np.diff(edges)
    within, outside = 100 * float((np.abs(standardised) < 2).mean()), 100 * float((np.abs(standardised) > 5).mean())
    return Panel([Bars((edges[:-1] + edges[1:]) / 2, density, theme.secondary, width=float(edges[1] - edges[0]),
                       label=f"observed: {within:.0f} % within 2 sd, {outside:.1f} % beyond 5"),
                  Line(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=theme.accent, label="calibrated: 95 % within 2 sd")],
                 title=title or "", aspect=0.65, legend="figure", x=Axis("error / posterior sd", limits=(-5, 5)), y=Axis("density"))
