"""Visualisation of 3D reconstructions."""
import io

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from PIL import Image

from ._style import _get_ax, domain_palette

__all__ = ["plot_stack_3d", "plot_section_errors", "plot_pair_weights", "plot_trajectories"]


def plot_stack_3d(
    coords_per_section: list[np.ndarray], 
    z: np.ndarray, 
    labels: list[np.ndarray] | None = None, 
    ax: Optional[Axes] = None,
    n_domains: int | None = None,
    per_section: int | None = 300, 
    s: float = 1.2, 
    elev: float = 18, 
    azim: float = -62,
    z_exaggeration: float = 1.0,
    title: str | None = None, 
    seed: int = 0, 
    keep=None
) -> Axes:
    """
    3D scatter of a stack of sections (x, z, y axes, z = cutting axis).

    Parameters
    ----------
    coords_per_section : list of (N_k, 2) arrays
        e.g. ``[rec.aligned(k) for k in range(K)]`` or the raw section coordinates.
    z : array (K,)
    labels : list of (N_k,) int arrays, optional
        Colour by domain.
    per_section : int, optional
        Random cells per section to draw.
    keep : list of int, optional
        Only draw cells whose label is in ``keep`` (e.g. internal structures).
    """
    if ax is None:
        fig = plt.figure(figsize=(6, 5.5))
        ax = fig.add_subplot(111, projection="3d")
    rng = np.random.default_rng(seed)
    P, C = [], []
    for k, xy in enumerate(coords_per_section):
        lab = None if labels is None else np.asarray(labels[k])
        idx = np.arange(len(xy))
        if keep is not None and lab is not None:
            idx = idx[np.isin(lab, keep)]
        elif per_section is not None and len(idx) > per_section:
            idx = np.sort(rng.choice(idx, per_section, replace=False))
        P.append(np.c_[xy[idx], np.full(len(idx), z[k])])
        C.append(lab[idx] if lab is not None else np.zeros(len(idx), int))
    P, C = np.concatenate(P), np.concatenate(C)
    K = int(n_domains or C.max() + 1)
    ax.scatter(P[:, 0], P[:, 2], P[:, 1], c=C, cmap=domain_palette(K), vmin=-0.5, vmax=K - 0.5, s=s, # type: ignore
               depthshade=False)
    ax.view_init(elev, azim) # type: ignore
    ax.set_xlabel("x"); ax.set_ylabel("z (cutting axis)"); ax.set_zlabel("y") # type: ignore
    if title:
        ax.set_title(title)

    ax.set_box_aspect((
        np.ptp(P[:, 0]),
        np.ptp(P[:, 2]) * z_exaggeration,
        np.ptp(P[:, 1]),
    )) # type: ignore
    return ax


def animate_stack(
    coords_per_section: list[np.ndarray],
    z: np.ndarray,
    path: str,
    labels: list[np.ndarray] | None = None,
    n_domains: int | None = None,
    mode: str = "build",
    window: int = 2,
    show_section: bool = True,
    per_section: int | None = 300,
    section_points: int | None = 5000,
    s: float = 1.2,
    s_current: float = 3.0,
    context_alpha: float = 0.3,
    elev: float = 18,
    azim: float = -62,
    azim_end: float | None = None,
    z_exaggeration: float = 1.0,
    frame_duration: float | Sequence[float] = 300,
    hold_first: float = 0,
    hold_last: float = 1000,
    loop: int = 0,
    reverse: bool = False,
    bounce: bool = False,
    dpi: int = 100,
    figsize: tuple | None = None,
    title: str | None = None,
    seed: int = 0,
    keep=None,
) -> str:
    """
    GIF that runs through a stack of sections, one frame per section.

    Every frame shows the stack in 3D (styled like :func:`plot_stack_3d`) with the current section highlighted
    and, optionally, the current section in 2D next to it. Colours, axis limits and the view are fixed over all
    frames so that the frames are comparable.

    Parameters
    ----------
    coords_per_section : list of (N_k, 2) arrays
        Sections in cutting order, e.g. ``[rec.aligned(k) for k in range(K)]``.
    z : array (K,)
        Section positions.
    path : str
        Output file (``.gif``).
    labels : list of (N_k,) int arrays, optional
        Colour by domain (one shared palette for all frames).
    n_domains : int, optional
        Number of colours (default: largest label + 1 over all sections).
    mode : {"build", "window", "all"}
        Context shown in 3D: the sections up to the current one ("build"), the current one +- ``window``
        ("window") or the whole stack ("all"). Context sections are drawn faded (``context_alpha``; 1 draws them
        in full).
    window : int
        Half-width of the context in "window" mode.
    show_section : bool
        Add a 2D panel of the current section.
    per_section : int, optional
        Random cells per section in the 3D view.
    section_points : int, optional
        Random cells of the current section in the 2D panel (None: all).
    s, s_current : float
        Marker sizes of context cells and of the current section.
    context_alpha : float
        Opacity of the faded context sections.
    elev, azim : float
        View angles; with ``azim_end`` the azimuth turns linearly from ``azim`` to ``azim_end`` over the run.
    z_exaggeration : float
        Stretch of the cutting axis in the 3D box.
    frame_duration : float or sequence of float
        Display time per frame in ms; a sequence gives one value per section (in cutting order).
    hold_first, hold_last : float
        Extra display time (ms) of the first and last frame.
    loop : int
        Number of loops (0: forever).
    reverse : bool
        Run from the last section to the first.
    bounce : bool
        Run forward and back again (the turning frames are not repeated).
    dpi, figsize : rendering resolution and figure size (default: (11, 5) with the 2D panel, else (6, 5.5)).
    title : str, optional
        Title prefix; the frame title adds the section index and z.
    seed : int
        Seed of the cell sub-sampling (the same cells are drawn in every frame).
    keep : list of int, optional
        Only draw cells whose label is in ``keep``.

    Returns
    -------
    str
        The output path.
    """
    n_sections = len(coords_per_section)
    z = np.asarray(z, float)
    durations = np.broadcast_to(np.asarray(frame_duration, float), (n_sections,)).copy()
    rng = np.random.default_rng(seed)

    # Fixed cell subsets and colours for every section
    context_points, context_labels, section_xy, section_labels = [], [], [], []
    for k, xy in enumerate(coords_per_section):
        xy = np.asarray(xy, float)
        lab = np.zeros(len(xy), int) if labels is None else np.asarray(labels[k])
        idx = np.arange(len(xy))
        if keep is not None and labels is not None:
            idx = idx[np.isin(lab, keep)]
        sub = idx if per_section is None or len(idx) <= per_section else np.sort(rng.choice(idx, per_section, False))
        context_points.append(np.c_[xy[sub], np.full(len(sub), z[k])])
        context_labels.append(lab[sub])
        full = idx if section_points is None or len(idx) <= section_points else \
            np.sort(rng.choice(idx, section_points, False))
        section_xy.append(xy[full])
        section_labels.append(lab[full])
    all_points = np.concatenate(context_points)
    n_colours = int(n_domains or max(int(np.concatenate(context_labels).max()) + 1, 1))
    colour_kwargs = dict(cmap=domain_palette(n_colours), vmin=-0.5, vmax=n_colours - 0.5)
    lower, upper = all_points.min(0), all_points.max(0)

    # Frame order (and the matching durations)
    order = list(range(n_sections))[::-1] if reverse else list(range(n_sections))
    if bounce and n_sections > 2:
        order = order + order[-2:0:-1]
    frame_durations = [float(durations[k]) for k in order]
    frame_durations[0] += hold_first
    if not bounce:
        frame_durations[-1] += hold_last
    else:
        frame_durations[n_sections - 1] += hold_last          # hold at the turning point
    azimuths = np.linspace(azim, azim if azim_end is None else azim_end, len(order))

    # Render every frame to an image
    figsize = figsize or ((11, 5) if show_section else (6, 5.5))
    frames = []
    for frame, current in enumerate(order):
        fig = plt.figure(figsize=figsize)
        ax3d = fig.add_subplot(1, 2 if show_section else 1, 1, projection="3d")

        if mode == "build":
            shown = [k for k in range(n_sections) if (k >= current if reverse else k <= current)]
        elif mode == "window":
            shown = [k for k in range(n_sections) if abs(k - current) <= window]
        elif mode == "all":
            shown = list(range(n_sections))
        else:
            raise ValueError("mode must be 'build', 'window' or 'all'")

        context = [k for k in shown if k != current]
        if context:
            points = np.concatenate([context_points[k] for k in context])
            colours = np.concatenate([context_labels[k] for k in context])
            ax3d.scatter(points[:, 0], points[:, 2], points[:, 1], c=colours, s=s, depthshade=False,  # type: ignore
                         alpha=context_alpha, **colour_kwargs) # type: ignore
        points = context_points[current]
        ax3d.scatter(points[:, 0], points[:, 2], points[:, 1], c=context_labels[current], s=s_current,  # type: ignore
                     depthshade=False, **colour_kwargs) # type: ignore

        ax3d.set_xlim(lower[0], upper[0]); ax3d.set_ylim(lower[2], upper[2]); ax3d.set_zlim(lower[1], upper[1])  # type: ignore
        ax3d.set_box_aspect((np.ptp(all_points[:, 0]), np.ptp(all_points[:, 2]) * z_exaggeration,  # type: ignore
                             np.ptp(all_points[:, 1])))
        ax3d.view_init(elev, azimuths[frame])  # type: ignore
        ax3d.set_xlabel("x"); ax3d.set_ylabel("z (cutting axis)"); ax3d.set_zlabel("y")  # type: ignore

        if show_section:
            ax2d = fig.add_subplot(1, 2, 2)
            xy = section_xy[current]
            ax2d.scatter(xy[:, 0], xy[:, 1], c=section_labels[current], s=max(s_current, 2.0), linewidths=0,
                         **colour_kwargs) # type: ignore
            ax2d.set_xlim(lower[0], upper[0]); ax2d.set_ylim(lower[1], upper[1])
            ax2d.set_aspect("equal"); ax2d.set_xticks([]); ax2d.set_yticks([])
            ax2d.set_title(f"section {current + 1}/{n_sections}")

        heading = f"z = {z[current]:.0f}  ({current + 1}/{n_sections})"
        fig.suptitle(f"{title}: {heading}" if title else heading)

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("RGB"))

    # Same palette for all frames (adaptive palette from the first frame keeps the domain colours stable)
    palette_frame = frames[0].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette_frame, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[int(round(d)) for d in frame_durations],
                   loop=loop, optimize=False, disposal=2)
    return path


def plot_section_errors(
    errors: dict, 
    ax: Optional[Axes] =None, 
    xlabel: str = "Section",
    ylabel: str = "Mean error (µm)",
    band=None, 
    title: str | None = None
) -> Axes:
    """Per-section error curves of several methods (``{"name": (K,) array}``); ``band`` adds a shaded sd band."""
    ax = _get_ax(ax, figsize=(6.5, 3.8))
    styles = ["o-", "s-", "^-", "d-"]
    for i, (name, e) in enumerate(errors.items()):
        e = np.asarray(e)
        ax.plot(np.arange(1, len(e) + 1), e, styles[i % 4], ms=3.5, label=f"{name} (mean {e.mean():.1f})")
    if band is not None:
        ax.fill_between(np.arange(1, len(band) + 1), 0, band, color="#1f77b4", alpha=0.15, label="posterior sd")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend(frameon=False, fontsize=9)
    if title:
        ax.set_title(title)
    return ax


def plot_pair_weights(
    reconstruction_or_stack,
    ax=None, 
    threshold: float = 0.5, 
    title: str = "Robust pair weights"
) -> Axes:
    """Bar chart of the robust weights τ_e of all pairs (red: down-weighted below ``threshold``)."""
    ax = _get_ax(ax, figsize=(7, 3.2))
    st = getattr(reconstruction_or_stack, "stack", reconstruction_or_stack)
    items = sorted(st.tau.items())
    v = [t for _, t in items]
    ax.bar(np.arange(len(v)), v, color=["#d62728" if t < threshold else "#1f77b4" for t in v])
    step = max(1, len(v) // 12)
    ax.set_xticks(np.arange(len(v))[::step])
    ax.set_xticklabels([f"{k + 1}→{l + 1}" for (k, l), _ in items][::step], rotation=60, fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("τ"); ax.set_title(title)
    return ax


def plot_trajectories(
    z: np.ndarray, 
    trajectories: dict, 
    component: int = 0, 
    ax=None, 
    title: str | None = None,
    ylabel: str | None = None
) -> Axes:
    """Trajectories along z of a structure's centroid for several reconstructions (``{"name": (K, 2)}``)."""
    ax = _get_ax(ax, figsize=(6, 3.8))
    for name, c in trajectories.items():
        style = dict(color="k", lw=2) if name == "truth" else dict(lw=1.3, marker="o", ms=3)
        ax.plot(z, np.asarray(c)[:, component], label=name, **style) # type: ignore
    ax.set_xlabel("z (µm)"); ax.set_ylabel(ylabel or f"centroid {'xy'[component]} (µm)")
    ax.legend(frameon=False, fontsize=9)
    if title:
        ax.set_title(title)
    return ax
