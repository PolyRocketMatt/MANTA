"""Three-dimensional reconstructions: sections in space, artefact and anatomy, pair weights and consistency."""
from __future__ import annotations

import io

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..core.graph import median_spacing
from ._cells import value_map
from ._figure import Figure, plot_function
from ._marks import Axis, Band, Bars, ColorScale, Line, Panel, Points3D, Raster, Rule
from ._theme import domain_colors, get_theme
from .displacement import _field_scale, displacement_grid, plot_displacement_quiver
from .domains import plot_domains


__all__ = ["plot_stack_3d", "animate_stack", "plot_section_errors", "plot_pair_weights", "plot_trajectories", "plot_stack_fields", "plot_stack_traces",
           "plot_anatomy_precision", "plot_stack_sd"]

MARKERS = ("o", "s", "^", "D")


def _random_cells(rng, coords, labels, max_cells, keep) -> np.ndarray:
    """Sorted random indices of at most ``max_cells`` cells, only from the domains in ``keep``."""
    index = np.arange(len(coords))
    if keep is not None and labels is not None:
        index = index[np.isin(labels, keep)]
    if max_cells is not None and len(index) > max_cells:
        index = np.sort(rng.choice(index, max_cells, replace=False))
    return index


@plot_function
def plot_stack_3d(coords_per_section, z, labels=None, n_domains: int | None = None, per_section: int | None = 3000, s: float | None = None,
                  elev: float = 18, azim: float = -62, z_exaggeration: float = 1.0, title: str | None = None, seed: int = 0, keep=None,
                  domain_model=None) -> Panel:
    """
    Stack of sections in three dimensions; the cutting axis z points to the back.

    Parameters
    ----------
    coords_per_section : list of (n_cells, 2) arrays
        Aligned positions, e.g. ``[reconstruction.aligned(k) for k in range(n_sections)]``.
    z : (n_sections,) array
        Positions of the sections along the cutting axis.
    labels : list of (n_cells,) int arrays, optional
        Domain of every cell, shown as its colour.
    n_domains : int, optional
        Number of domains; fix it to keep the colours equal between figures.
    per_section : int, optional
        Random cells drawn per section.
    s : float, optional
        Marker area in points^2.
    elev, azim : float
        Elevation and azimuth of the view in degrees.
    z_exaggeration : float
        Stretch of the cutting axis.
    title : str, optional
        Title of the panel.
    seed : int
        Seed of the drawn cells and of their order.
    keep : list of int, optional
        Only draw these domains, for example an internal structure.
    domain_model : DomainModel, optional
        Keeps the domain colours comparable between hierarchy levels, see :func:`domain_colors`.
    """
    rng, z = np.random.default_rng(seed), np.asarray(z, float)
    points, point_labels = [], []
    for k, coords in enumerate(coords_per_section):
        coords, section_labels = np.asarray(coords, float), None if labels is None else np.asarray(labels[k])
        index = _random_cells(rng, coords, section_labels, per_section, keep)
        points.append(np.c_[coords[index], np.full(len(index), z[k])])
        point_labels.append(np.zeros(len(index), int) if section_labels is None else section_labels[index])
    points, point_labels = np.concatenate(points), np.concatenate(point_labels)
    order = rng.permutation(len(points))
    points, point_labels = points[order], point_labels[order]
    if labels is None:
        color = get_theme().primary
    else:
        count = int(n_domains or point_labels.max() + 1)
        color = np.array(domain_colors(count, domain_model, count if domain_model is not None else None))[point_labels]
    size = np.ptp(points, axis=0) if len(points) else np.ones(3)
    return Panel([Points3D(points[:, 0], points[:, 2], points[:, 1], color, size=float(np.sqrt(s)) if s else 0.7)], kind="3d", title=title or "", aspect=0.8,
                 view=(elev, azim), box=(size[0], max(size[2] * z_exaggeration, 1e-9), size[1]), x=Axis("x", ticks=()), y=Axis("z (µm)"), z=Axis("y", ticks=()),
                 legend=None)


def animate_stack(coords_per_section, z, path: str | Path, labels=None, n_domains: int | None = None, mode: str = "build", window: int = 2,
                  show_section: bool = True, per_section: int | None = 300, section_points: int | None = 5000, s: float = 1.2, s_current: float = 3.0,
                  context_alpha: float = 0.3, elev: float = 18, azim: float = -62, azim_end: float | None = None, z_exaggeration: float = 1.0,
                  frame_duration: float | Sequence[float] = 300, hold_first: float = 0, hold_last: float = 1000, loop: int = 0, reverse: bool = False,
                  bounce: bool = False, dpi: int = 200, figsize: tuple | None = None, title: str | None = None, seed: int = 0, keep=None,
                  domain_model=None) -> str | Path:
    """
    GIF that runs through a stack, one frame per section: the stack in three dimensions and the current section next to it.

    Colours, limits and the drawn cells are the same in all frames.

    Parameters
    ----------
    coords_per_section, z, labels, n_domains : see :func:`plot_stack_3d`
        Positions of the cells and of the sections, and the domains.
    path : str or Path
        Output file (``.gif``).
    mode : {"build", "window", "all"}
        Sections shown around the current one: all before it, the nearest ``window`` on both sides, or the whole stack.
    window : int
        Number of sections on both sides with ``mode="window"``.
    show_section : bool
        Add a panel with the current section.
    per_section, section_points : int, optional
        Random cells per section in the 3D view, and in the panel of the current section.
    s, s_current : float
        Marker area in points^2 of the other sections and of the current section in the 3D view.
    context_alpha : float
        Opacity of the other sections.
    elev, azim : float
        Elevation and azimuth of the view in degrees.
    azim_end : float, optional
        Turn the view from ``azim`` to this angle during the run.
    z_exaggeration : float
        Stretch of the cutting axis.
    frame_duration : float or sequence of float
        Display time per frame in ms (one value, or one per section in cutting order).
    hold_first, hold_last : float
        Additional time of the first and the last frame in ms.
    loop : int
        Number of repetitions (0: forever).
    reverse, bounce : bool
        Run backwards; run forward and back.
    dpi : int
        Resolution of the frames.
    figsize : (float, float), optional
        Size in inches; only the width is used, the height follows from the panels.
    title : str, optional
        Prefix of the frame title.
    seed, keep, domain_model : see :func:`plot_stack_3d`
        Seed of the drawn cells, domains to draw and source of the domain colours.

    Returns
    -------
    str or Path
        ``path``.
    """
    from PIL import Image
    if mode not in ("build", "window", "all"):
        raise ValueError("mode must be 'build', 'window' or 'all'")
    n_sections, z, rng = len(coords_per_section), np.asarray(z, float), np.random.default_rng(seed)
    durations = np.broadcast_to(np.asarray(frame_duration, float), (n_sections,))
    coords = [np.asarray(section_coords, float) for section_coords in coords_per_section]
    cell_labels = [np.zeros(len(section_coords), int) if labels is None else np.asarray(labels[k]) for k, section_coords in enumerate(coords)]
    space_cells, plane_cells = ([_random_cells(rng, coords[k], cell_labels[k] if labels is not None else None, max_cells, keep) for k in range(n_sections)]
                                for max_cells in (per_section, section_points))
    count = int(n_domains or max(int(section_labels.max()) for section_labels in cell_labels) + 1)
    if labels is None:
        colors = np.array([get_theme().primary])
    else:
        colors = np.array(domain_colors(count, domain_model, count if domain_model is not None else None))
    shown_coords = np.concatenate([coords[k][space_cells[k]] for k in range(n_sections)])
    low, high = shown_coords.min(0), shown_coords.max(0)
    size = high - low

    order = list(range(n_sections))[::-1] if reverse else list(range(n_sections))
    if bounce and n_sections > 2:
        order += order[-2:0:-1]
    times = [float(durations[k]) for k in order]
    times[0] += hold_first
    times[n_sections - 1 if bounce else -1] += hold_last
    angles = np.linspace(azim, azim if azim_end is None else azim_end, len(order))

    def section_points_3d(sections, area, alpha):
        xyz = np.concatenate([np.c_[coords[k][space_cells[k]], np.full(len(space_cells[k]), z[k])] for k in sections])
        point_colors = colors[np.concatenate([cell_labels[k][space_cells[k]] for k in sections])]
        return Points3D(xyz[:, 0], xyz[:, 2], xyz[:, 1], point_colors, size=float(np.sqrt(area)), alpha=alpha)

    frames = []
    for angle, current in zip(angles, order):
        shown = {"build": [k for k in range(n_sections) if (k >= current if reverse else k <= current)],
                 "window": [k for k in range(n_sections) if abs(k - current) <= window], "all": list(range(n_sections))}[mode]
        context = [k for k in shown if k != current]
        heading = f"z = {z[current]:g} µm, section {current + 1} of {n_sections}"
        marks = ([section_points_3d(context, s, context_alpha)] if context else []) + [section_points_3d([current], s_current, 1.0)]
        space_panel = Panel(marks, kind="3d", title=f"{title}: {heading}" if title else heading, aspect=0.85, view=(elev, float(angle)), legend=None,
                            box=(size[0], max((z.max() - z.min()) * z_exaggeration, 1e-9), size[1]), x=Axis("x", limits=(low[0], high[0]), ticks=()),
                            y=Axis("z (µm)", limits=(z.min(), z.max())), z=Axis("y", limits=(low[1], high[1]), ticks=()))
        panels = [space_panel]
        if show_section:
            index = plane_cells[current]
            plane_panel = plot_domains.panel(coords[current][index], cell_labels[current][index], n_domains=count, domain_model=domain_model)
            pad = 0.03 * size
            plane_panel.x.limits, plane_panel.y.limits = (low[0] - pad[0], high[0] + pad[0]), (low[1] - pad[1] - 0.08 * size[1], high[1] + pad[1])
            panels.append(plane_panel)
        width = 150.0 if show_section else 89.0
        fig, axes = Figure(panels, width=width, letters=False, scale=figsize[0] * 25.4 / width if figsize else 1.0).render("matplotlib")
        axes[0].set_xlim(low[0], high[0]), axes[0].set_ylim(z.min(), z.max()), axes[0].set_zlim(low[1], high[1])
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("RGB"))
    palette = frames[-1 if mode == "build" and not bounce else 0].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[int(round(time)) for time in times], loop=loop, optimize=False, disposal=2)
    return path


@plot_function
def plot_section_errors(errors: Mapping[str, np.ndarray], xlabel: str = "section", ylabel: str = "mean error (µm)", band=None, title: str | None = None,
                        sections: Sequence[int] | None = None) -> Panel:
    """
    Curves over the sections for up to four methods.

    Parameters
    ----------
    errors : dict {name: (n_sections,) array}
        One value per section and method; NaN for missing sections.
    xlabel, ylabel : str
        Labels of the axes.
    band : (n_sections,) array, optional
        Posterior standard deviation, drawn as a shaded area from zero.
    title : str, optional
        Title of the panel.
    sections : sequence of int, optional
        Position of every value on the x axis (default: 1, 2, ...).

    Raises
    ------
    ValueError
        If there are more than four curves.
    """
    theme = get_theme()
    if len(errors) > 4:
        raise ValueError("more than four curves cannot be told apart; split them into several plots")
    n_sections = len(next(iter(errors.values())))
    x = np.arange(1, n_sections + 1) if sections is None else np.asarray(sections)
    panel = Panel(title=title or "", aspect=0.55, legend="auto", x=Axis(xlabel), y=Axis(ylabel))
    if band is not None:
        panel.marks.append(Band(x, np.zeros(n_sections), np.asarray(band, float), theme.primary, label="posterior sd"))
    colors = [theme.context, theme.accent, theme.primary] if len(errors) == 3 else theme.categories
    for i, (name, values) in enumerate(errors.items()):
        values = np.asarray(values, float)
        panel.marks.append(Line(x, values, color=colors[i], marker=MARKERS[i], label=f"{name} (mean {np.nanmean(values):.3g})"))
    top = max(float(np.nanmax(np.asarray(values, float))) for values in errors.values())
    panel.y.limits = (0, (1.12 + 0.13 * len(errors)) * top)
    return panel


@plot_function
def plot_pair_weights(reconstruction_or_stack, threshold: float = 0.5, title: str = "", section_names: Sequence | None = None) -> Panel:
    """
    Robust weight of every registered pair; pairs with a low weight contradict the others.

    Parameters
    ----------
    reconstruction_or_stack : Reconstruction, StackResult or dict {(k, l): weight}
        Source of the weights.
    threshold : float
        Pairs below this weight are highlighted.
    title : str
        Title of the panel.
    section_names : sequence, optional
        Name of every section of the stack (default: 1, 2, ...).
    """
    theme = get_theme()
    stack = getattr(reconstruction_or_stack, "stack", reconstruction_or_stack)
    items = sorted((stack if isinstance(stack, Mapping) else stack.pair_weights).items())
    name = (lambda k: str(k + 1)) if section_names is None else (lambda k: str(section_names[k]))
    x, weights = np.arange(len(items)), np.array([weight for _, weight in items], float)
    low = weights < threshold
    tick_step = max(1, len(x) // 24)
    panel = Panel(title=title, aspect=0.42, legend="figure", y=Axis("pair weight τ", limits=(0, 1.04)),
                  x=Axis("pair", ticks=x[::tick_step], ticktext=[f"{name(first)}–{name(second)}" for (first, second), _ in items][::tick_step], rotate=True,
                         limits=(-0.7, len(x) - 0.3)))
    for keep, color, label in ((~low, theme.primary, "consistent"), (low, theme.accent, f"weight below {threshold:g}")):
        if keep.any():
            panel.marks.append(Bars(x[keep], weights[keep], color, width=0.7, label=label, hover={"weight": weights[keep]}))
    panel.marks.append(Rule(threshold))
    return panel


@plot_function
def plot_trajectories(z, trajectories: Mapping[str, np.ndarray], component: int = 0, title: str | None = None, ylabel: str | None = None) -> Panel:
    """
    Position of a structure along z in several reconstructions.

    Parameters
    ----------
    z : (n_sections,) array
        Positions of the sections along the cutting axis.
    trajectories : dict {name: (n_sections, 2) array}
        Centroid of the structure in every section; the entry "truth" is drawn in black. At most four others.
    component : int
        Coordinate to show: 0 for x, 1 for y.
    title : str, optional
        Title of the panel.
    ylabel : str, optional
        Label of the y axis.

    Raises
    ------
    ValueError
        If there are more than four curves besides "truth".
    """
    theme = get_theme()
    others = [name for name in trajectories if name != "truth"]
    if len(others) > 4:
        raise ValueError("more than four curves cannot be told apart; split them into several plots")
    panel = Panel(title=title or "", aspect=0.6, legend="auto", x=Axis("z (µm)"), y=Axis(ylabel or f"centroid {'xy'[component]} (µm)"))
    for name, centroids in trajectories.items():
        style = dict(color=theme.ink, width=1.6) if name == "truth" else dict(color=theme.categories[others.index(name)], marker=MARKERS[others.index(name)])
        panel.marks.append(Line(np.asarray(z, float), np.asarray(centroids, float)[:, component], label=name, **style))
    return panel


@plot_function
def plot_stack_fields(lattice, artefact_fields, anatomy_fields, coords_per_section, sections: Sequence[int], section_names: Sequence | None = None,
                      resolution: int = 180, arrow_scale: float = 4.0) -> list[list[Panel]]:
    """
    Artefact fields (top, removed) and anatomical fields (bottom, kept) of several sections.

    Parameters
    ----------
    lattice, artefact_fields, anatomy_fields : see :class:`StackResult`
        Lattice of the fields and their coefficients, each of shape (n_sections, n_control, 2).
    coords_per_section : list of (n_cells, 2) arrays
        Cells that define the tissue of every section of the stack.
    sections : sequence of int
        Indices of the sections to show.
    section_names : sequence, optional
        Name of every section of the stack (default: 1, 2, ...).
    resolution : int
        Number of grid points along the longer side.
    arrow_scale : float
        Length of the arrows relative to the true displacement.
    """
    rows = []
    for fields, label, row_label in ((artefact_fields, "|<b>u</b>| (µm)", "artefact"), (anatomy_fields, "|<b>M</b>| (µm)", "anatomy")):
        grids = [displacement_grid(coords=coords_per_section[k], lattice=lattice, coefficients=fields[k], resolution=resolution) for k in sections]
        scale = _field_scale(np.concatenate([np.linalg.norm(grid["displacement"], axis=2)[~grid["mask"]] for grid in grids]), "magnitude", label=label)
        row = [plot_displacement_quiver.panel(grid=grid, scale=scale, arrow_scale=arrow_scale, every=resolution // 10) for grid in grids]
        row[0].row_label = row_label
        for i, (panel, k) in enumerate(zip(row, sections)):
            panel.title = "" if rows else f"section {section_names[k] if section_names is not None else k + 1}"
            panel.scalebar = None if i == 0 and not rows else 0
        rows.append(row)
    return rows


@plot_function
def plot_stack_traces(history: Sequence[Mapping]) -> list[Panel]:
    """
    Precisions and pair weights after every iteration of the assembly.

    A high artefact precision means small artefact fields, a high anatomy precision little change between sections.

    Parameters
    ----------
    history : list of dict
        ``stack.history`` of a :class:`StackResult`.
    """
    iteration, theme = np.array([entry["iteration"] + 1 for entry in history]), get_theme()
    values = lambda key: np.array([entry[key] for entry in history], float)
    iteration_axis = lambda: Axis("iteration", ticks=iteration, limits=(iteration[0] - 0.3, iteration[-1] + 0.3))
    return [Panel([Line(iteration, values("artefact_precision"), marker="o")], x=iteration_axis(), y=Axis("artefact β", log=True)),
            Panel([Line(iteration, values("anatomy_precision_mean"), marker="o")], x=iteration_axis(), y=Axis("anatomy η (mean)", log=True)),
            Panel([Line(iteration, values("pair_weight_mean"), marker="o", label="mean"),
                   Line(iteration, values("pair_weight_min"), marker="s", color=theme.accent, label="smallest")], x=iteration_axis(),
                  y=Axis("pair weight τ", limits=(0, 1.35)), legend="upper right")]


@plot_function
def plot_anatomy_precision(lattice, anatomy_precision, coords=None, title: str | None = None) -> Panel:
    """
    Learned precision of the anatomical change along z for every control point (logarithm).

    Small values mark regions in which the anatomy bends strongly between sections.

    Parameters
    ----------
    lattice : Lattice
        Lattice of the stack fields, ``stack.lattice``.
    anatomy_precision : (n_control,) array
        ``stack.anatomy_precision``.
    coords : (n_cells, 2) array, optional
        Cells that define the tissue; control points outside of it are left blank.
    title : str, optional
        Title of the panel.
    """
    values = np.log10(np.asarray(anatomy_precision, float)).reshape(lattice.shape).T
    x0, y0 = lattice.origin - lattice.spacing / 2
    extent = (x0, x0 + lattice.shape[0] * lattice.spacing, y0, y0 + lattice.shape[1] * lattice.spacing)
    panel = Panel([Raster(values, extent, ColorScale.of(values, get_theme().sequential, "log<sub>10</sub> η"), "log10 η")], kind="map", title=title or "")
    if coords is not None:
        distance = cKDTree(coords).query(lattice.nodes)[0].reshape(lattice.shape).T
        panel.marks[0].values = np.where(distance > max(lattice.spacing, 6 * median_spacing(coords)), np.nan, values)
        low, high = np.asarray(coords).min(0), np.asarray(coords).max(0)
        pad = 0.06 * (high - low)
        panel.x.limits, panel.y.limits = (low[0] - pad[0], high[0] + pad[0]), (low[1] - 2.8 * pad[1], high[1] + pad[1])
    return panel


@plot_function
def plot_stack_sd(coords, sd, title: str | None = None, scale: ColorScale | None = None) -> Panel:
    """
    Posterior standard deviation of the aligned positions of one section; high values mark uncertain positions.

    Parameters
    ----------
    coords : (n_cells, 2) array
        Positions of the cells.
    sd : (n_cells,) array
        Standard deviation in µm, e.g. ``reconstruction.aligned_sd(k)``.
    title : str, optional
        Title of the panel.
    scale : ColorScale, optional
        Scale shared with other panels.
    """
    return value_map(coords, sd, scale or ColorScale.of(sd, get_theme().uncertainty, "posterior sd (µm)", vmin=0.0), title or "")
