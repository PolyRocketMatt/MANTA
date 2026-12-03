"""Visualisation of 3D reconstructions."""
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes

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
        np.ptp(P[:, 2]),
        np.ptp(P[:, 1]),
    )) # type: ignore
    return ax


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
