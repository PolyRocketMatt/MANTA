"""Spatial domains: maps, hierarchy, shares, molecular profiles and the effect of the spatial coupling."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram, leaves_list

from ._cells import cell_points, subsample, value_map
from ._figure import plot_function
from ._marks import Axis, Bars, ColorScale, Line, Panel, Points, Raster, Rule, Text
from ._theme import domain_colors, get_theme


__all__ = ["plot_domains", "plot_domain_posterior", "plot_domain_hierarchy", "domain_legend", "plot_domain_tree", "plot_domain_shares",
           "plot_domain_profiles", "plot_domain_confidence", "plot_potts_effect"]


@plot_function
def plot_domains(coords, labels, n_domains: int | None = None, title: str | None = None, legend: bool = False,
                 domain_names: Sequence[str] | None = None, s: float | None = None, max_points: int | None = None, domain_model=None) -> Panel:
    """
    Cells coloured by their most probable domain.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells.
    labels : (n_cells,) int array or (n_cells, n_domains) array
        Domain of every cell, or the probabilities of all domains.
    n_domains : int, optional
        Number of domains; fix it to keep the colours equal between panels.
    title : str, optional
        Title of the panel.
    legend : bool
        Add a legend with one entry per domain.
    domain_names : sequence of str, optional
        Names of the domains (default: domain 1, domain 2, ...).
    s : float, optional
        Marker area in points^2 (default: from the cell density).
    max_points : int, optional
        Random subset of this size.
    domain_model : DomainModel, optional
        Keeps the colours comparable between hierarchy levels: a merged domain has the colour of its largest part.
    """
    labels = np.asarray(labels)
    labels = labels.argmax(1) if labels.ndim == 2 else labels.astype(int)
    count = int(n_domains or labels.max() + 1)
    if labels.max() >= count:
        raise ValueError(f"label {labels.max()} does not fit {count} domains")
    colors = np.array(domain_colors(count, domain_model, count if domain_model is not None else None))
    names = list(domain_names) if domain_names is not None else [f"domain {k + 1}" for k in range(count)]
    index = subsample(len(coords), max_points)
    panel = Panel(kind="map", title=title or "", legend="figure" if legend else None)
    panel.marks.append(cell_points(coords, index, s, sampled=len(index) < len(coords), color=colors[labels[index]],
                                   hover={"cell": index, "domain": np.array(names)[labels[index]]}))
    if legend:
        panel.marks += [Points([], [], color=colors[k], marker="s", size=3.5, label=names[k]) for k in range(count)]
    return panel


def domain_legend(ax, n_domains: int, domain_names: Sequence[str] | None = None, loc: str = "center left", bbox: tuple[float, float] = (1.01, 0.5),
                  domain_model=None, **kwargs):
    """
    Add a legend of the domain colours to Matplotlib axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes that get the legend.
    n_domains : int
        Number of domains.
    domain_names : sequence of str, optional
        Names of the domains (default: domain 1, domain 2, ...).
    loc, bbox : str, (float, float)
        Corner of the legend and its position in fractions of the axes (``loc`` and ``bbox_to_anchor`` of Matplotlib).
    domain_model : DomainModel, optional
        Keeps the colours comparable between hierarchy levels, as in :func:`plot_domains`.
    **kwargs
        Passed to ``ax.legend``.

    Returns
    -------
    matplotlib.axes.Axes
        ``ax``.
    """
    colors = domain_colors(n_domains, domain_model, n_domains if domain_model is not None else None)
    handles = [Line2D([], [], marker="s", ls="", color=color, label=domain_names[k] if domain_names else f"domain {k + 1}") for k, color in enumerate(colors)]
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=bbox, frameon=False, **kwargs)
    return ax


@plot_function
def plot_domain_posterior(coords, posteriors, domain: int, title: str | None = None, max_points: int | None = None, cmap: str | None = None,
                          scale: ColorScale | None = None) -> Panel:
    """
    Probability of one domain for every cell.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells.
    posteriors : (n_cells, n_domains) array
        Domain probabilities, e.g. ``domain_model.posteriors(section)``.
    domain : int
        Index of the domain.
    title : str, optional
        Title of the panel (default: number of the domain).
    max_points : int, optional
        Random subset of this size.
    cmap : str, optional
        Matplotlib colour map.
    scale : ColorScale, optional
        Scale shared with other panels (replaces ``cmap``).
    """
    scale = scale or ColorScale(cmap or get_theme().sequential, 0.0, 1.0, "probability")
    return value_map(coords, np.asarray(posteriors)[:, domain], scale, title or f"domain {domain + 1}", max_points)


@plot_function
def plot_domain_hierarchy(domain_model, section: int, coords, max_points: int | None = None) -> list[Panel]:
    """
    Most probable domain of one section at every level of the hierarchy; a merged domain has the colour of its largest part.

    Parameters
    ----------
    domain_model : DomainModel
        Fitted domains.
    section : int
        Index of the section.
    coords : (n_cells, 2) array
        Positions of the cells of this section.
    max_points : int, optional
        Random subset of this size.
    """
    return [plot_domains.panel(coords, domain_model.labels(section, level), n_domains=level, title=f"{level} domains", max_points=max_points,
                               domain_model=domain_model) for level in domain_model.levels]


def _tree_order(domain_model, level: int) -> list[int]:
    """Domains of a hierarchy level in the order of the merge tree."""
    return list(dict.fromkeys(domain_model.membership(level).argmax(1)[leaves_list(domain_model.linkage_)]))


@plot_function
def plot_domain_tree(domain_model) -> Panel:
    """
    Merge tree of the domains (Ward's method), with the cuts that define the coarser levels.

    The height of a branch is the distance at which two groups of component means are merged. The cuts are left out if the
    model uses the balanced hierarchy, whose levels are not cuts of this tree.

    Parameters
    ----------
    domain_model : DomainModel
        Fitted domains.
    """
    theme, n_domains = get_theme(), domain_model.n_domains
    tree = dendrogram(domain_model.linkage_, no_plot=True)
    colors, leaves = domain_colors(n_domains, domain_model), tree["leaves"]
    x, y = [], []
    for branch_x, branch_y in zip(tree["icoord"], tree["dcoord"]):
        x += [(position - 5) / 10 for position in branch_x] + [np.nan]                  # SciPy puts leaf i at 10 i + 5
        y += [*branch_y, np.nan]
    top = max(domain_model.linkage_[:, 2])
    panel = Panel([Line(x, y, color=theme.context, width=0.8)], aspect=0.45, legend=None,
                  x=Axis("domain", ticks=np.arange(n_domains), ticktext=[str(k + 1) for k in leaves], limits=(-0.7, n_domains + 1.7)),
                  y=Axis("merge distance", limits=(-0.07 * top, 1.05 * top)))
    if not domain_model.balanced:
        heights = np.sort(domain_model.linkage_[:, 2])
        for level in domain_model.levels[:-1]:
            cut = (heights[n_domains - level - 1] + heights[n_domains - level]) / 2
            panel.marks += [Rule(cut, color=theme.accent), Text(n_domains + 1.6, cut, f"{level} domains", color=theme.accent, ha="right", va="bottom")]
    panel.marks.append(Points(np.arange(n_domains), np.zeros(n_domains), color=[colors[k] for k in leaves], marker="s", size=5.0,
                              hover={"domain": np.array(leaves) + 1}))
    return panel


@plot_function
def plot_domain_shares(domain_model, level: int | None = None, section_names: Sequence[str] | None = None) -> Panel:
    """
    Share of every domain in each section, ordered as in the merge tree.

    Equal shares in neighbouring sections show that a domain is found reliably in all of them. Two sections are drawn as
    pairs of bars, more sections as points on a bar of their mean.

    Parameters
    ----------
    domain_model : DomainModel
        Fitted domains.
    level : int, optional
        Hierarchy level, given as its number of domains (default: the finest).
    section_names : sequence of str, optional
        Name of every section (default: section 1, section 2, ...).
    """
    theme, level = get_theme(), level or domain_model.n_domains
    n_sections = len(domain_model.posteriors_)
    order = _tree_order(domain_model, level)
    shares = np.array([100 * domain_model.posteriors(section, level).mean(0) for section in range(n_sections)])[:, order]
    names = section_names or [f"section {i + 1}" for i in range(n_sections)]
    position = np.arange(len(order))
    colors = domain_colors(level, domain_model, level)
    panel = Panel(aspect=0.45, legend="auto", x=Axis("domain", ticks=position, ticktext=[str(k + 1) for k in order], limits=(-0.7, len(order) - 0.3)),
                  y=Axis("share of cells (%)", limits=(0, 1.12 * shares.max())))
    if n_sections == 2:
        for section, offset, color in ((0, -0.2, theme.source), (1, 0.2, theme.target)):
            panel.marks.append(Bars(position + offset, shares[section], color, width=0.36, label=names[section],
                                    hover={"domain": np.array(order) + 1, "share (%)": shares[section]}))
        return panel
    panel.marks.append(Bars(position, shares.mean(0), [colors[k] for k in order], width=0.7, hover={"domain": np.array(order) + 1, "mean share (%)": shares.mean(0)}))
    x = np.repeat(position, n_sections) + np.tile(np.linspace(-0.22, 0.22, n_sections), len(order))
    panel.marks.append(Points(x, shares.T.ravel(), color=theme.ink, size=1.8, hover={"section": np.tile(np.array(names), len(order)), "share (%)": shares.T.ravel()}))
    return panel


@plot_function
def plot_domain_profiles(domain_model, embeddings, kind: str = "nmf", level: int | None = None) -> Panel:
    """
    Mean NMF loading (or PC score) of every domain, relative to the mean over all cells.

    Values are in standard deviations of the factor over all cells: positive values mark factors that are enriched in the
    domain. Rows follow the merge tree.

    Parameters
    ----------
    domain_model : DomainModel
        Fitted domains.
    embeddings : list of (pca, nmf)
        Embedding of every section, as returned by :func:`manta.fit_joint_representation`.
    kind : {"nmf", "pca"}
        Embedding to show.
    level : int, optional
        Hierarchy level, given as its number of domains (default: the finest).
    """
    theme, level = get_theme(), level or domain_model.n_domains
    values = np.concatenate([embedding[0 if kind == "pca" else 1] for embedding in embeddings])
    weights = np.concatenate([domain_model.posteriors(section, level) for section in range(len(embeddings))])
    values = (values - values.mean(0)) / (values.std(0) + 1e-12)
    order = _tree_order(domain_model, level)
    means = (weights.T @ values / weights.sum(0)[:, None])[order]
    scale = ColorScale.of(means, theme.diverging, "mean (sd over all cells)", center=0.0, percentile=100)
    n_rows, n_columns = means.shape
    step = max(1, n_columns // 15)
    return Panel([Raster(means, (-0.5, n_columns - 0.5, -0.5, n_rows - 0.5), scale, "mean")], aspect=min(1.4, 0.95 * n_rows / n_columns),
                 x=Axis("NMF factor" if kind == "nmf" else "principal component", limits=(-0.5, n_columns - 0.5), ticks=np.arange(0, n_columns, step),
                        ticktext=[str(i + 1) for i in range(0, n_columns, step)]),
                 y=Axis("domain", limits=(-0.5, n_rows - 0.5), ticks=np.arange(n_rows), ticktext=[str(k + 1) for k in order]))


@plot_function
def plot_domain_confidence(coords, posteriors, title: str | None = None, max_points: int | None = None) -> Panel:
    """
    Probability of the most probable domain of every cell; low values mark borders between domains.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells.
    posteriors : (n_cells, n_domains) array
        Domain probabilities, e.g. ``domain_model.posteriors(section)``.
    title : str, optional
        Title of the panel.
    max_points : int, optional
        Random subset of this size.
    """
    posteriors = np.asarray(posteriors)
    return value_map(coords, posteriors.max(1), ColorScale(get_theme().uncertainty, 1 / posteriors.shape[1], 1.0, "largest probability"), title or "", max_points)


@plot_function
def plot_potts_effect(domain_model, section: int, coords) -> Panel:
    """
    Cells whose most probable domain was changed by the coupling to their neighbours.

    Parameters
    ----------
    domain_model : DomainModel
        Fitted domains.
    section : int
        Index of the section.
    coords : (n_cells, 2) array
        Positions of the cells of this section.
    """
    theme, coords = get_theme(), np.asarray(coords, float)
    before = (domain_model.log_likelihoods_[section] + np.log(domain_model.mixture_.weights_ + 1e-12)).argmax(1)
    after = domain_model.labels(section)
    changed = np.flatnonzero(before != after)
    changed_cells = cell_points(coords, changed, color=theme.accent, label=f"changed ({100 * len(changed) / len(coords):.1f} %)",
                                hover={"cell": changed, "before": before[changed] + 1, "after": after[changed] + 1})
    background = cell_points(coords, color=theme.faint, label="unchanged")
    changed_cells.diameter = 2.0 * background.diameter
    return Panel([background, changed_cells], kind="map", legend="figure")
