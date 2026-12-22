"""Spatial domains: maps, hierarchy, shares, molecular profiles and the effect of the spatial coupling."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from matplotlib.lines import Line2D

from ._cells import cell_points, subsample, value_map
from ._figure import plot_function
from ._marks import Axis, Bars, ColorScale, Line, Panel, Points, Raster, Rule
from ._theme import domain_colors, get_theme


__all__ = ["plot_domains", "plot_domain_posterior", "plot_domain_hierarchy", "domain_legend", "plot_domain_tree", "plot_domain_shares",
           "plot_domain_profiles", "plot_domain_confidence", "plot_potts_effect"]


@plot_function
def plot_domains(coords, labels, n_domains: int | None = None, title: str | None = None, legend: bool = False,
                 names: Sequence[str] | None = None, s: float | None = None, max_points: int | None = None, model=None) -> Panel:
    """
    Cells coloured by their most probable domain.

    Parameters
    ----------
    labels : (N,) int array or (N, K) probabilities
    n_domains : int, optional
        Number of domains; fix it to keep the colours equal between panels.
    model : DomainModel, optional
        Colours from the merge tree: related domains get related colours, also between hierarchy levels.
    legend, names : legend with one entry per domain, and its labels.
    """
    labels = np.asarray(labels)
    labels = labels.argmax(1) if labels.ndim == 2 else labels.astype(int)
    count = int(n_domains or labels.max() + 1)
    if labels.max() >= count:
        raise ValueError(f"label {labels.max()} does not fit {count} domains")
    colors = np.array(domain_colors(count, model, count if model is not None else None))
    names = list(names) if names is not None else [f"domain {k + 1}" for k in range(count)]
    index = subsample(len(coords), max_points)
    panel = Panel(kind="map", title=title or "", legend="figure" if legend else None)
    panel.marks.append(cell_points(coords, index, s, sampled=len(index) < len(coords), color=colors[labels[index]], hover={"cell": index, "domain": np.array(names)[labels[index]]}))
    if legend:
        panel.marks += [Points([], [], color=colors[k], marker="s", size=3.5, label=names[k]) for k in range(count)]
    return panel


def domain_legend(ax, n_domains: int, names: Sequence[str] | None = None, loc: str = "center left", bbox: tuple[float, float] = (1.01, 0.5),
                  model=None, **kwargs):
    """Add a legend of the domain colours to Matplotlib axes."""
    colors = domain_colors(n_domains, model, n_domains if model is not None else None)
    handles = [Line2D([], [], marker="s", ls="", color=c, label=names[k] if names else f"domain {k + 1}") for k, c in enumerate(colors)]
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=bbox, frameon=False, **kwargs)
    return ax


@plot_function
def plot_domain_posterior(coords, posteriors, domain: int, title: str | None = None, max_points: int | None = None, cmap: str | None = None,
                          scale: ColorScale | None = None) -> Panel:
    """Probability of one domain for every cell."""
    scale = scale or ColorScale(cmap or get_theme().sequential, 0.0, 1.0, "probability")
    return value_map(coords, np.asarray(posteriors)[:, domain], scale, title or f"domain {domain + 1}", max_points)


@plot_function
def plot_domain_hierarchy(domain_model, section: int, coords, max_points: int | None = None) -> list[Panel]:
    """Most probable domain of one section at every level of the hierarchy; a domain keeps its colour family."""
    return [plot_domains.panel(coords, domain_model.labels(section, level), n_domains=level, title=f"{level} domains", max_points=max_points,
                               model=domain_model) for level in domain_model.levels]


@plot_function
def plot_domain_tree(domain_model) -> Panel:
    """
    Merge tree of the domains (Ward's method), with the cuts that define the coarser levels.

    The height of a branch is the distance at which two groups of component means are merged.
    """
    from scipy.cluster.hierarchy import dendrogram
    theme, K = get_theme(), domain_model.K
    tree = dendrogram(domain_model.linkage_, no_plot=True)
    colors, leaves = domain_colors(K, domain_model), tree["leaves"]
    x, y = [], []
    for a, b in zip(tree["icoord"], tree["dcoord"]):
        x += [(v - 5) / 10 for v in a] + [np.nan]
        y += [*b, np.nan]
    top = max(domain_model.linkage_[:, 2])
    panel = Panel([Line(x, y, color=theme.context, width=0.8)], aspect=0.45, legend=None,
                  x=Axis("domain", ticks=np.arange(K), ticktext=[str(k + 1) for k in leaves], limits=(-0.7, K + 1.7)),
                  y=Axis("merge distance", limits=(-0.07 * top, 1.05 * top)))
    if not domain_model.balanced:
        heights = np.sort(domain_model.linkage_[:, 2])
        for level in domain_model.levels[:-1]:
            cut = (heights[K - level - 1] + heights[K - level]) / 2
            panel.marks += [Rule(cut, color=theme.accent), _text_right(K + 1.6, cut, f"{level} domains")]
    panel.marks.append(Points(np.arange(K), np.zeros(K), color=[colors[k] for k in leaves], marker="s", size=5.0, hover={"domain": np.array(leaves) + 1}))
    return panel


def _text_right(x, y, text):
    from ._marks import Text
    return Text(x, y, text, color=get_theme().accent, ha="right", va="bottom")


@plot_function
def plot_domain_shares(domain_model, level: int | None = None, names: Sequence[str] | None = None) -> Panel:
    """
    Share of every domain in each section, ordered as in the merge tree.

    Equal shares in neighbouring sections show that a domain is found reliably in all of them.
    """
    from scipy.cluster.hierarchy import leaves_list
    theme, level = get_theme(), level or domain_model.K
    n_sections = len(domain_model.post_)
    membership = domain_model.membership(level)
    order = list(dict.fromkeys(membership.argmax(1)[leaves_list(domain_model.linkage_)]))
    shares = np.array([100 * domain_model.posteriors(k, level).mean(0) for k in range(n_sections)])[:, order]
    names = names or [f"section {k + 1}" for k in range(n_sections)]
    position = np.arange(len(order))
    colors = domain_colors(level, domain_model, level)
    panel = Panel(aspect=0.45, legend="auto", x=Axis("domain", ticks=position, ticktext=[str(k + 1) for k in order], limits=(-0.7, len(order) - 0.3)),
                  y=Axis("share of cells (%)", limits=(0, 1.12 * shares.max())))
    if n_sections == 2:
        for k, offset in ((0, -0.2), (1, 0.2)):
            panel.marks.append(Bars(position + offset, shares[k], [theme.source, theme.target][k], width=0.36, label=names[k],
                                    hover={"domain": np.array(order) + 1, "share (%)": shares[k]}))
        return panel
    panel.marks.append(Bars(position, shares.mean(0), [colors[k] for k in order], width=0.7, hover={"domain": np.array(order) + 1, "mean share (%)": shares.mean(0)}))
    x = np.repeat(position, n_sections) + np.tile(np.linspace(-0.22, 0.22, n_sections), len(order))
    panel.marks.append(Points(x, shares.T.ravel(), color=theme.ink, size=1.8, hover={"section": np.tile(np.array(names), len(order)), "share (%)": shares.T.ravel()}))
    return panel


@plot_function
def plot_domain_profiles(domain_model, embeddings, kind: str = "nmf", level: int | None = None) -> Panel:
    """
    Mean NMF loading (or PC score) of every domain, relative to the mean over all cells.

    Values are in standard deviations of the factor over all cells. Rows follow the merge tree.
    """
    from scipy.cluster.hierarchy import leaves_list
    theme, level = get_theme(), level or domain_model.K
    values = np.concatenate([e[0 if kind == "pca" else 1] for e in embeddings])
    weights = np.concatenate([domain_model.posteriors(k, level) for k in range(len(embeddings))])
    values = (values - values.mean(0)) / (values.std(0) + 1e-12)
    means = weights.T @ values / weights.sum(0)[:, None]
    order = list(dict.fromkeys(domain_model.membership(level).argmax(1)[leaves_list(domain_model.linkage_)]))
    means = means[order]
    scale = ColorScale.of(means, theme.diverging, "mean (sd over all cells)", center=0.0, percentile=100)
    n_rows, n_columns = means.shape
    step = max(1, n_columns // 15)
    return Panel([Raster(means, (-0.5, n_columns - 0.5, -0.5, n_rows - 0.5), scale, "mean")], aspect=min(1.4, 0.95 * n_rows / n_columns),
                 x=Axis("NMF factor" if kind == "nmf" else "principal component", limits=(-0.5, n_columns - 0.5), ticks=np.arange(0, n_columns, step),
                        ticktext=[str(i + 1) for i in range(0, n_columns, step)]),
                 y=Axis("domain", limits=(-0.5, n_rows - 0.5), ticks=np.arange(n_rows), ticktext=[str(k + 1) for k in order]))


@plot_function
def plot_domain_confidence(coords, posteriors, title: str | None = None, max_points: int | None = None) -> Panel:
    """Probability of the most probable domain of every cell; low values mark borders between domains."""
    posteriors = np.asarray(posteriors)
    return value_map(coords, posteriors.max(1), ColorScale(get_theme().uncertainty, 1 / posteriors.shape[1], 1.0, "largest probability"), title or "", max_points)


@plot_function
def plot_potts_effect(domain_model, section: int, coords) -> Panel:
    """Cells whose most probable domain was changed by the coupling to their neighbours."""
    theme, coords = get_theme(), np.asarray(coords, float)
    before = (domain_model.loglik_[section] + np.log(domain_model.gmm.weights_ + 1e-12)).argmax(1)
    changed = np.flatnonzero(before != domain_model.labels(section))
    moved = cell_points(coords, changed, color=theme.accent, label=f"changed ({100 * len(changed) / len(coords):.1f} %)",
                        hover={"cell": changed, "before": before[changed] + 1, "after": domain_model.labels(section)[changed] + 1})
    background = cell_points(coords, color=theme.faint, label="unchanged")
    moved.diameter = 2.0 * background.diameter
    return Panel([background, moved], kind="map", legend="figure")
