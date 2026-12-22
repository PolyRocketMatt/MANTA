"""The joint molecular representation: values on the tissue, gene loadings and agreement between sections."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ._cells import subsample, value_map
from ._figure import plot_function
from ._marks import Axis, Bars, ColorScale, Line, MixedPoints, Panel, Points
from ._theme import get_theme


__all__ = ["plot_feature", "plot_embedding_components", "plot_explained_variance", "plot_gene_loadings", "plot_section_mixing"]


@plot_function
def plot_feature(coords, values, cmap: str | None = None, title: str | None = None, label: str | None = None, vmin: float | None = None,
                 vmax: float | None = None, symmetric: bool = False, s: float | None = None, alpha: float = 1.0,
                 max_points: int | None = None, colorbar: bool = True, scale: ColorScale | None = None) -> Panel:
    """
    Cells coloured by a number per cell: a gene, a score, a loading, an uncertainty.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells.
    values : (n_cells,) array
        Value of every cell; cells without a value (NaN) are grey.
    cmap : str, optional
        Matplotlib colour map.
    title : str, optional
        Title of the panel.
    label : str, optional
        Label of the colour bar.
    vmin, vmax : float, optional
        Limits of the colours (default: from the data).
    symmetric : bool
        Limits symmetric around zero and a diverging colour map, for signed quantities.
    s : float, optional
        Marker area in points^2 (default: from the cell density).
    alpha : float
        Opacity of the cells.
    max_points : int, optional
        Random subset of this size.
    colorbar : bool
        Draw the colour bar.
    scale : ColorScale, optional
        Scale shared with other panels (replaces ``cmap``, ``label``, ``vmin``, ``vmax`` and ``symmetric``).
    """
    theme = get_theme()
    if scale is None:
        scale = ColorScale.of(values, cmap or (theme.diverging if symmetric else theme.sequential), label or "", vmin=vmin, vmax=vmax,
                              center=0.0 if symmetric else None)
    panel = value_map(coords, values, scale, title or "", max_points, s, alpha=alpha)
    panel.colorbar = colorbar
    return panel


@plot_function
def plot_embedding_components(coords, embedding, kind: str = "pca", components: Sequence[int] = (0, 1, 2), max_points: int | None = None,
                              scales: Sequence[ColorScale] | None = None) -> list[Panel]:
    """
    Joint principal components or NMF factors of one section on the tissue.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells of the section.
    embedding : (pca, nmf) or (n_cells, n_components) array
        Embedding of the section as returned by :func:`manta.fit_joint_representation`, or one of its two parts.
    kind : {"pca", "nmf"}
        Part to show; also selects the colours.
    components : sequence of int
        Indices of the components, one panel each.
    max_points : int, optional
        Random subset of this size.
    scales : sequence of ColorScale, optional
        One scale per component. Pass the same scales for several sections to compare them.
    """
    values = embedding[0 if kind == "pca" else 1] if isinstance(embedding, (tuple, list)) else np.asarray(embedding)
    name = {"pca": "joint PC", "nmf": "joint NMF factor"}.get(kind, "component")
    panels = []
    for i, component in enumerate(components):
        limits = dict(symmetric=True, label="score") if kind == "pca" else dict(vmin=min(0.0, float(values[:, component].min())), label="loading")
        panels.append(plot_feature.panel(coords, values[:, component], title=f"{name} {component + 1}", max_points=max_points,
                                         scale=scales[i] if scales is not None else None, **limits))
    return panels


@plot_function
def plot_explained_variance(representation) -> list[Panel]:
    """
    Share of the variance of the standardised genes that each joint principal component explains, and its running sum.

    The total is the number of genes, which is exact up to the clipping of extreme values.

    Parameters
    ----------
    representation : JointRepresentation
        Fitted representation, see :func:`manta.fit_joint_representation`.
    """
    theme = get_theme()
    share = 100 * np.asarray(representation.pca_scale) ** 2 / representation.pca_components.shape[1]
    number = np.arange(1, len(share) + 1)
    component_axis = lambda: Axis("principal component", limits=(0, len(share) + 1))
    return [Panel([Bars(number, share, theme.primary, hover={"component": number, "share (%)": share})], x=component_axis(), y=Axis("variance explained (%)"), aspect=0.5),
            Panel([Line(number, np.cumsum(share), marker="o", marker_size=2.4)], x=component_axis(), y=Axis("cumulative (%)", limits=(0, 1.08 * share.sum())), aspect=0.5)]


@plot_function
def plot_gene_loadings(representation, kind: str = "nmf", components: Sequence[int] = (0, 1, 2, 3), gene_names: Sequence[str] | None = None,
                       n_top: int = 8) -> list[Panel]:
    """
    Genes with the largest loadings of joint components.

    Loadings of NMF factors are relative to the largest one of the factor. For principal components, the genes with the
    largest absolute loadings are shown with their sign.

    Parameters
    ----------
    representation : JointRepresentation
        Fitted representation, see :func:`manta.fit_joint_representation`.
    kind : {"nmf", "pca"}
        Components to show.
    components : sequence of int
        Indices of the components, one panel each.
    gene_names : sequence of str, optional
        Names in the order of the columns of the expression matrix (default: the column number).
    n_top : int
        Number of genes per component.
    """
    theme = get_theme()
    loadings = representation.nmf_dictionary if kind == "nmf" else representation.pca_components
    names = [f"gene {g}" for g in range(loadings.shape[1])] if gene_names is None else [str(g) for g in gene_names]
    if len(names) != loadings.shape[1]:
        raise ValueError(f"{len(names)} gene names for {loadings.shape[1]} genes")
    panels = []
    for component in components:
        values = loadings[component] / (loadings[component].max() if kind == "nmf" else 1.0)
        top = np.argsort(-np.abs(values))[:n_top]
        position = np.arange(len(top))[::-1]
        colors = theme.primary if kind == "nmf" else [theme.primary if value >= 0 else theme.accent for value in values[top]]
        panels.append(Panel([Bars(position, values[top], colors, width=0.7, horizontal=True, hover={"gene": np.array(names)[top], "loading": values[top]})],
                            title=f"{'NMF factor' if kind == 'nmf' else 'PC'} {component + 1}", aspect=0.055 * n_top + 0.45,
                            x=Axis("loading (relative)" if kind == "nmf" else "loading", n_ticks=3), y=Axis(ticks=position, ticktext=[f"<i>{names[g]}</i>" for g in top])))
    return panels


@plot_function
def plot_section_mixing(embeddings, kind: str = "pca", components: tuple[int, int] = (0, 1), section_names: Sequence[str] | None = None,
                        max_points: int | None = 8000, seed: int = 0) -> Panel:
    """
    Cells of several sections in the joint space, drawn in one random order.

    Sections that cover the same area have comparable values; an offset between them would mislead the matching.

    Parameters
    ----------
    embeddings : list of (pca, nmf)
        Embedding of every section, as returned by :func:`manta.fit_joint_representation`; two to four sections.
    kind : {"pca", "nmf"}
        Embedding to show.
    components : (int, int)
        Indices of the components on the two axes.
    section_names : sequence of str, optional
        Name of every section (default: section 1, section 2, ...).
    max_points : int, optional
        Random subset of this size per section.
    seed : int
        Seed of the drawing order and of the subset.
    """
    theme = get_theme()
    colors = [theme.source, theme.target] if len(embeddings) == 2 else list(theme.categories)
    if len(embeddings) > len(colors):
        raise ValueError(f"at most {len(colors)} sections can be told apart; pass a subset")
    names = section_names or [f"section {i + 1}" for i in range(len(embeddings))]
    layers = []
    for i, embedding in enumerate(embeddings):
        values = embedding[0 if kind == "pca" else 1]
        index = subsample(len(values), max_points, seed + i)
        layers.append(Points(values[index, components[0]], values[index, components[1]], color=colors[i], size=1.1, dense=True, label=names[i],
                             hover={"cell": index}))
    axis_name = "joint PC" if kind == "pca" else "NMF factor"
    return Panel([MixedPoints(layers, seed)], aspect=0.85, x=Axis(f"{axis_name} {components[0] + 1}"), y=Axis(f"{axis_name} {components[1] + 1}"), legend="figure")
