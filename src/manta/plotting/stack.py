"""Three-dimensional reconstructions: sections in space, artefact and anatomy, pair weights and consistency."""
from __future__ import annotations

import io

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from ._cells import value_map
from ._figure import Figure, plot_function
from ._marks import Axis, Band, Bars, ColorScale, Line, Panel, Points3D, Raster, Rule
from ._theme import domain_colors, get_theme
from .displacement import _field_scale, displacement_grid, plot_displacement_quiver
from .domains import plot_domains


__all__ = ["plot_stack_3d", "animate_stack", "plot_section_errors", "plot_pair_weights", "plot_trajectories", "plot_stack_fields", "plot_stack_traces",
           "plot_anatomy_precision", "plot_stack_sd"]

MARKERS = ("o", "s", "^", "D")


def _pick(rng, coords, labels, per_section, keep):
    index = np.arange(len(coords))
    if keep is not None and labels is not None:
        index = index[np.isin(labels, keep)]
    if per_section is not None and len(index) > per_section:
        index = np.sort(rng.choice(index, per_section, replace=False))
    return index


@plot_function
def plot_stack_3d(coords_per_section, z, labels=None, n_domains: int | None = None, per_section: int | None = 3000, s: float | None = None,
                  elev: float = 18, azim: float = -62, z_exaggeration: float = 1.0, title: str | None = None, seed: int = 0, keep=None, model=None) -> Panel:
    """
    Stack of sections in three dimensions; the cutting axis z points to the back.

    Parameters
    ----------
    coords_per_section : list of (N_k, 2) arrays, e.g. ``[rec.aligned(k) for k in range(K)]``
    z : (K,) section positions
    labels : list of (N_k,) int arrays, optional
        Colour by domain.
    per_section : int, optional
        Random cells drawn per section.
    s : float, optional
        Marker area in points^2.
    z_exaggeration : float
        Stretch of the cutting axis.
    keep : list of int, optional
        Only draw these domains, for example an internal structure.
    model : DomainModel, optional
        Domain colours from the merge tree.
    """
    rng, z = np.random.default_rng(seed), np.asarray(z, float)
    points, groups = [], []
    for k, xy in enumerate(coords_per_section):
        xy, own = np.asarray(xy, float), None if labels is None else np.asarray(labels[k])
        index = _pick(rng, xy, own, per_section, keep)
        points.append(np.c_[xy[index], np.full(len(index), z[k])])
        groups.append(np.zeros(len(index), int) if own is None else own[index])
    P, G = np.concatenate(points), np.concatenate(groups)
    order = rng.permutation(len(P))
    P, G = P[order], G[order]
    if labels is None:
        color = get_theme().primary
    else:
        count = int(n_domains or G.max() + 1)
        color = np.array(domain_colors(count, model, count if model is not None else None))[G]
    size = np.ptp(P, axis=0) if len(P) else np.ones(3)
    return Panel([Points3D(P[:, 0], P[:, 2], P[:, 1], color, size=float(np.sqrt(s)) if s else 0.7)], kind="3d", title=title or "", aspect=0.8, view=(elev, azim),
                 box=(size[0], max(size[2] * z_exaggeration, 1e-9), size[1]), x=Axis("x", ticks=()), y=Axis("z (µm)"), z=Axis("y", ticks=()), legend=None)


def animate_stack(coords_per_section, z, path: str | Path, labels=None, n_domains: int | None = None, mode: str = "build", window: int = 2,
                  show_section: bool = True, per_section: int | None = 300, section_points: int | None = 5000, s: float = 1.2, s_current: float = 3.0,
                  context_alpha: float = 0.3, elev: float = 18, azim: float = -62, azim_end: float | None = None, z_exaggeration: float = 1.0,
                  frame_duration: float | Sequence[float] = 300, hold_first: float = 0, hold_last: float = 1000, loop: int = 0, reverse: bool = False,
                  bounce: bool = False, dpi: int = 200, figsize: tuple | None = None, title: str | None = None, seed: int = 0, keep=None, model=None) -> str | Path:
    """
    GIF that runs through a stack, one frame per section: the stack in three dimensions and the current section next to it.

    Colours, limits and the drawn cells are the same in all frames.

    Parameters
    ----------
    coords_per_section, z, labels, n_domains, z_exaggeration, elev, azim, seed, keep, model : see :func:`plot_stack_3d`
    path : output file (``.gif``)
    mode : {"build", "window", "all"}
        Sections shown around the current one: all before it, the nearest ``window`` on both sides, or the whole stack.
    show_section : add a panel with the current section.
    per_section, section_points : random cells per section in the 3D view and in the panel of the current section.
    s, s_current : marker area in points^2 of the context and of the current section.
    context_alpha : opacity of the other sections.
    azim_end : turn the view from ``azim`` to this angle during the run.
    frame_duration : display time per frame in ms (one value, or one per section in cutting order).
    hold_first, hold_last : additional time of the first and the last frame in ms.
    loop : number of repetitions (0: forever).
    reverse, bounce : run backwards; run forward and back.
    dpi, figsize : resolution, and size in inches (its width sets the size of the frame).
    title : prefix of the frame title.
    """
    from PIL import Image
    if mode not in ("build", "window", "all"):
        raise ValueError("mode must be 'build', 'window' or 'all'")
    n, z, rng = len(coords_per_section), np.asarray(z, float), np.random.default_rng(seed)
    durations = np.broadcast_to(np.asarray(frame_duration, float), (n,))
    coords = [np.asarray(c, float) for c in coords_per_section]
    groups = [np.zeros(len(c), int) if labels is None else np.asarray(labels[k]) for k, c in enumerate(coords)]
    stack_index = [_pick(rng, c, g if labels is not None else None, per_section, keep) for c, g in zip(coords, groups)]
    plane_index = [_pick(rng, c, g if labels is not None else None, section_points, keep) for c, g in zip(coords, groups)]
    count = int(n_domains or max(int(g.max()) for g in groups) + 1)
    colors = np.array(domain_colors(count, model, count if model is not None else None)) if labels is not None else np.array([get_theme().primary])
    everything = np.concatenate([c[i] for c, i in zip(coords, stack_index)])
    low, high = everything.min(0), everything.max(0)
    size = high - low

    order = list(range(n))[::-1] if reverse else list(range(n))
    if bounce and n > 2:
        order += order[-2:0:-1]
    times = [float(durations[k]) for k in order]
    times[0] += hold_first
    times[n - 1 if bounce else -1] += hold_last
    angles = np.linspace(azim, azim if azim_end is None else azim_end, len(order))

    def points(sections, area, alpha):
        xyz = np.concatenate([np.c_[coords[k][stack_index[k]], np.full(len(stack_index[k]), z[k])] for k in sections])
        return Points3D(xyz[:, 0], xyz[:, 2], xyz[:, 1], colors[np.concatenate([groups[k][stack_index[k]] for k in sections])], size=float(np.sqrt(area)), alpha=alpha)

    frames = []
    for angle, current in zip(angles, order):
        shown = {"build": [k for k in range(n) if (k >= current if reverse else k <= current)],
                 "window": [k for k in range(n) if abs(k - current) <= window], "all": list(range(n))}[mode]
        context = [k for k in shown if k != current]
        heading = f"z = {z[current]:g} µm, section {current + 1} of {n}"
        marks = ([points(context, s, context_alpha)] if context else []) + [points([current], s_current, 1.0)]
        space = Panel(marks, kind="3d", title=f"{title}: {heading}" if title else heading, aspect=0.85, view=(elev, float(angle)), legend=None,
                      box=(size[0], max((z.max() - z.min()) * z_exaggeration, 1e-9), size[1]), x=Axis("x", limits=(low[0], high[0]), ticks=()),
                      y=Axis("z (µm)", limits=(z.min(), z.max())), z=Axis("y", limits=(low[1], high[1]), ticks=()))
        panels = [space]
        if show_section:
            own = plane_index[current]
            flat = plot_domains.panel(coords[current][own], groups[current][own], n_domains=count, model=model)
            pad = 0.03 * size
            flat.x.limits, flat.y.limits = (low[0] - pad[0], high[0] + pad[0]), (low[1] - pad[1] - 0.08 * size[1], high[1] + pad[1])
            panels.append(flat)
        width = 150.0 if show_section else 89.0
        fig, axes = Figure(panels, width=width, letters=False, scale=figsize[0] * 25.4 / width if figsize else 1.0).render("matplotlib")
        axes[0].set_xlim(low[0], high[0]), axes[0].set_ylim(z.min(), z.max()), axes[0].set_zlim(low[1], high[1])
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("RGB"))
    palette = frames[-1 if mode == "build" and not bounce else 0].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[int(round(t)) for t in times], loop=loop, optimize=False, disposal=2)
    return path


@plot_function
def plot_section_errors(errors: Mapping[str, np.ndarray], xlabel: str = "section", ylabel: str = "mean error (µm)", band=None, title: str | None = None,
                        sections: Sequence[int] | None = None) -> Panel:
    """Curves over the sections for up to four methods (``{"name": (K,) array}``, NaN for missing sections); ``band`` adds a shaded sd."""
    theme = get_theme()
    if len(errors) > 4:
        raise ValueError("more than four curves cannot be told apart; split them into several plots")
    n = len(next(iter(errors.values())))
    x = np.arange(1, n + 1) if sections is None else np.asarray(sections)
    panel = Panel(title=title or "", aspect=0.55, legend="auto", x=Axis(xlabel), y=Axis(ylabel))
    if band is not None:
        panel.marks.append(Band(x, np.zeros(n), np.asarray(band, float), theme.primary, label="posterior sd"))
    colors = [theme.context, theme.accent, theme.primary] if len(errors) == 3 else theme.categories
    for i, (name, values) in enumerate(errors.items()):
        values = np.asarray(values, float)
        panel.marks.append(Line(x, values, color=colors[i], marker=MARKERS[i], label=f"{name} (mean {np.nanmean(values):.3g})"))
    top = max(float(np.nanmax(np.asarray(v, float))) for v in errors.values())
    panel.y.limits = (0, (1.12 + 0.13 * len(errors)) * top)
    return panel


@plot_function
def plot_pair_weights(reconstruction_or_stack, threshold: float = 0.5, title: str = "", sections: Sequence | None = None) -> Panel:
    """
    Robust weight of every registered pair; pairs below ``threshold`` contradict the others and are highlighted.

    ``sections`` gives the names of the sections (default: 1, 2, ...).
    """
    theme = get_theme()
    stack = getattr(reconstruction_or_stack, "stack", reconstruction_or_stack)
    items = sorted((stack if isinstance(stack, Mapping) else stack.tau).items())
    name = (lambda k: str(k + 1)) if sections is None else (lambda k: str(sections[k]))
    x, weights = np.arange(len(items)), np.array([t for _, t in items], float)
    low = weights < threshold
    panel = Panel(title=title, aspect=0.42, legend="figure", y=Axis("pair weight τ", limits=(0, 1.04)),
                  x=Axis("pair", ticks=x[::max(1, len(x) // 24)], ticktext=[f"{name(a)}–{name(b)}" for (a, b), _ in items][::max(1, len(x) // 24)], rotate=True,
                         limits=(-0.7, len(x) - 0.3)))
    for keep, color, label in ((~low, theme.primary, "consistent"), (low, theme.accent, f"weight below {threshold:g}")):
        if keep.any():
            panel.marks.append(Bars(x[keep], weights[keep], color, width=0.7, label=label, hover={"weight": weights[keep]}))
    panel.marks.append(Rule(threshold))
    return panel


@plot_function
def plot_trajectories(z, trajectories: Mapping[str, np.ndarray], component: int = 0, title: str | None = None, ylabel: str | None = None) -> Panel:
    """Position of a structure along z in several reconstructions (``{"name": (K, 2) centroids}``); "truth" is drawn in black."""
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
def plot_stack_fields(lattice, u, M, coords_per_section, sections: Sequence[int], names: Sequence | None = None, resolution: int = 180,
                      arrow_scale: float = 4.0) -> list[list[Panel]]:
    """
    Artefact fields (top, removed) and anatomical fields (bottom, kept) of several sections.

    Parameters
    ----------
    lattice, u, M : fields of a :class:`StackResult`
    sections : indices of the sections to show
    names : name of every section of the stack, optional
    """
    rows = []
    for theta, label, row_label in ((u, "|<b>u</b>| (µm)", "artefact"), (M, "|<b>M</b>| (µm)", "anatomy")):
        grids = [displacement_grid(coords=coords_per_section[k], lattice=lattice, theta=theta[k], resolution=resolution) for k in sections]
        scale = _field_scale(np.concatenate([np.linalg.norm(g["disp"], axis=2)[~g["mask"]] for g in grids]), "magnitude", label=label)
        row = [plot_displacement_quiver.panel(grid=g, colorscale=scale, scale=arrow_scale, every=resolution // 10) for g in grids]
        row[0].row_label = row_label
        for i, (panel, k) in enumerate(zip(row, sections)):
            panel.title = "" if rows else f"section {names[k] if names is not None else k + 1}"
            panel.scalebar = None if i == 0 and not rows else 0
        rows.append(row)
    return rows


@plot_function
def plot_stack_traces(history: Sequence[Mapping]) -> list[Panel]:
    """Precisions and pair weights after every iteration of the assembly (``stack.history``)."""
    x, theme = np.array([h["iter"] + 1 for h in history]), get_theme()
    values = lambda key: np.array([h[key] for h in history], float)
    axis = lambda: Axis("iteration", ticks=x, limits=(x[0] - 0.3, x[-1] + 0.3))
    return [Panel([Line(x, values("beta"), marker="o")], x=axis(), y=Axis("artefact precision β", log=True)),
            Panel([Line(x, values("eta_mean"), marker="o")], x=axis(), y=Axis("mean anatomy precision η", log=True)),
            Panel([Line(x, values("tau_mean"), marker="o", label="mean"), Line(x, values("tau_min"), marker="s", color=theme.accent, label="smallest")], x=axis(),
                  y=Axis("pair weight τ", limits=(0, 1.35)), legend="upper right")]


@plot_function
def plot_anatomy_precision(lattice, eta, coords=None, title: str | None = None) -> Panel:
    """
    Learned precision of the anatomical change along z for every control point.

    Small values mark regions in which the anatomy bends strongly between sections.
    """
    values = np.log10(np.asarray(eta, float)).reshape(lattice.shape).T
    x0, y0 = lattice.origin - lattice.h / 2
    extent = (x0, x0 + lattice.shape[0] * lattice.h, y0, y0 + lattice.shape[1] * lattice.h)
    panel = Panel([Raster(values, extent, ColorScale.of(values, get_theme().sequential, "log<sub>10</sub> η"), "log10 η")], kind="map", title=title or "")
    if coords is not None:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]
        from ..core.graph import median_spacing
        outside = cKDTree(coords).query(lattice.nodes)[0].reshape(lattice.shape).T > max(lattice.h, 6 * median_spacing(coords))
        panel.marks[0].values = np.where(outside, np.nan, values)
        low, high = np.asarray(coords).min(0), np.asarray(coords).max(0)
        pad = 0.06 * (high - low)
        panel.x.limits, panel.y.limits = (low[0] - pad[0], high[0] + pad[0]), (low[1] - pad[1], high[1] + pad[1])
    return panel


@plot_function
def plot_stack_sd(coords, sd, title: str | None = None, scale: ColorScale | None = None) -> Panel:
    """Posterior standard deviation of the aligned positions of one section (``reconstruction.uncertainty(k)``)."""
    return value_map(coords, sd, scale or ColorScale.of(sd, get_theme().uncertainty, "posterior sd (µm)", vmin=0.0), title or "")
