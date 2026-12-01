"""Displacement fields as 2D heat maps, quiver plots, Jacobian and uncertainty maps."""
from typing import Optional

import numpy as np

from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial import cKDTree # type: ignore[reportAttributeAccessIssue]

from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ..registration.result import NonRigidAlignment
from ._style import _get_ax, _tissue_axes, add_colorbar

__all__ = ["displacement_grid", "plot_displacement_heatmap", "plot_displacement_quiver", "plot_jacobian",
           "plot_displacement_sd"]


def displacement_grid(
    result: NonRigidAlignment | None, 
    coords: Optional[np.ndarray] = None, 
    resolution: int = 200, 
    mask_factor: float = 3.0, 
    lattice: Optional[Lattice] = None,
    theta=None
) -> dict:
    """
    Evaluate a displacement field on a regular grid covering the tissue.

    Parameters
    ----------
    result : PairResult
        Registration result (its source coordinates define the tissue unless ``coords`` is given).
    coords : (N, 2) array, optional
        Cells defining the tissue mask and the extent.
    resolution : int
        Number of grid points along the longer side.
    mask_factor : float
        Grid points farther than ``mask_factor`` x the cell spacing from any cell are masked.
    lattice, theta : optional
        Evaluate an arbitrary field (e.g. a stack correction ``StackResult.u[k]``) instead of ``result``.

    Returns
    -------
    dict with ``x``, ``y`` (1D grid axes), ``points`` (G, 2), ``disp`` (ny, nx, 2), ``mask`` (ny, nx; True =
    outside tissue), ``extent`` for :func:`matplotlib.pyplot.imshow`.
    """
    coords = np.asarray(result.source_coords if coords is None else coords, float) # type: ignore
    lattice = lattice if lattice is not None else result.lattice # type: ignore
    theta = theta if theta is not None else result.theta # type: ignore
    lo, hi = coords.min(0), coords.max(0)
    span = hi - lo
    step = span.max() / resolution
    x = np.arange(lo[0], hi[0] + step, step)
    y = np.arange(lo[1], hi[1] + step, step)
    gx, gy = np.meshgrid(x, y)
    G = np.c_[gx.ravel(), gy.ravel()]
    d, _ = cKDTree(coords).query(G)
    mask = (d > mask_factor * median_spacing(coords)).reshape(gx.shape)
    disp = lattice.displacement(G, theta).reshape(gx.shape + (2,))
    extent = (x[0] - step / 2, x[-1] + step / 2, y[0] - step / 2, y[-1] + step / 2)
    return dict(x=x, y=y, points=G, disp=disp, mask=mask, extent=extent, step=step)


def plot_displacement_heatmap(
    result: NonRigidAlignment | None = None, 
    component: str = "magnitude", 
    ax: Optional[Axes] = None, 
    resolution: int = 200,
    cmap: str | None = None, 
    vmax: float | None = None, 
    title: str | None = None, 
    grid: dict | None = None,
    coords: Optional[np.ndarray] = None, 
    lattice: Optional[Lattice] = None, 
    theta=None, 
    colorbar: bool = True
) -> Axes:
    """
    2D heat map of a displacement field.

    Parameters
    ----------
    result : PairResult, optional
    component : {"magnitude", "x", "y", "angle"}
        Quantity to show; signed components use a diverging colormap centred at zero.
    grid : dict, optional
        Output of :func:`displacement_grid` (re-used to avoid recomputation).
    lattice, theta, coords : optional
        Show an arbitrary field (e.g. ``stack.lattice, stack.u[k]``) on the tissue ``coords``.

    Returns
    -------
    ax
    """
    ax = _get_ax(ax)
    g = grid or displacement_grid(result, coords=coords, resolution=resolution, lattice=lattice, theta=theta)
    D = g["disp"]
    if component == "magnitude":
        V = np.linalg.norm(D, axis=2); cmap = cmap or "viridis"; norm = None
        vmin, vmax = 0, vmax or np.nanpercentile(V[~g["mask"]], 99)
        lab = "|d| (µm)"
    elif component in ("x", "y"):
        V = D[..., 0 if component == "x" else 1]; cmap = cmap or "RdBu_r"
        m = vmax or np.nanpercentile(np.abs(V[~g["mask"]]), 99)
        vmin, vmax, norm = -m, m, None
        lab = f"d_{component} (µm)"
    elif component == "angle":
        V = np.degrees(np.arctan2(D[..., 1], D[..., 0])); cmap = cmap or "twilight"; norm = None
        vmin, vmax, lab = -180, 180, "direction (°)"
    else:
        raise ValueError("component must be 'magnitude', 'x', 'y' or 'angle'")
    V = np.ma.array(V, mask=g["mask"])
    im = ax.imshow(V, origin="lower", extent=g["extent"], cmap=cmap, vmin=vmin, vmax=vmax, norm=norm)
    _tissue_axes(ax, title or f"displacement ({component})")
    if colorbar:
        add_colorbar(im, ax, lab)
    return ax


def plot_displacement_quiver(
    result: NonRigidAlignment, 
    ax: Optional[Axes] = None, 
    every: int = 12, 
    scale: float = 1.0, 
    reference = None,
    background: str | None = "magnitude",
    resolution: int = 200, 
    title: str | None = None,
    color: str = "#d62728", 
    reference_color: str = "0.35", 
    grid: dict | None = None
) -> Axes:
    """
    Arrows of the displacement field, optionally over a heat map and with a reference field.

    Parameters
    ----------
    every : int
        Draw one arrow every ``every`` grid points.
    scale : float
        Arrow length multiplier (arrows are drawn in data units, ``scale=1`` = true length).
    reference : callable, optional
        ``f(points) -> (G, 2)`` reference displacement (e.g. the true warp minus identity), drawn in grey.
    background : {"magnitude", "x", "y", None}
        Heat map underneath the arrows.
    """
    ax = _get_ax(ax)
    g = grid or displacement_grid(result, resolution=resolution)
    if background:
        plot_displacement_heatmap(component=background, ax=ax, grid=g, title=title) # type: ignore
    sl = (slice(None, None, every), slice(None, None, every))
    X, Y = np.meshgrid(g["x"], g["y"])
    keep = ~g["mask"][sl]
    Xs, Ys = X[sl][keep], Y[sl][keep]
    if reference is not None:
        R = reference(np.c_[Xs, Ys])
        ax.quiver(Xs, Ys, R[:, 0] * scale, R[:, 1] * scale, color=reference_color, angles="xy",
                  scale_units="xy", scale=1, width=0.003, label="reference")
    D = g["disp"][sl][keep]
    ax.quiver(Xs, Ys, D[:, 0] * scale, D[:, 1] * scale, color=color, angles="xy", scale_units="xy", scale=1,
              width=0.003, label="MANTA")
    _tissue_axes(ax, title or f"displacement (arrows ×{scale:g})")
    if reference is not None:
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    return ax


def plot_jacobian(
    result: NonRigidAlignment, 
    ax: Optional[Axes] = None, 
    resolution: int = 200, 
    title: str | None = None, 
    vrange: float = 0.1
) -> Axes:
    """Heat map of det(∇φ): local area change (<1 compression, >1 expansion; diverging around 1)."""
    ax = _get_ax(ax)
    g = displacement_grid(result, resolution=resolution)
    J = result.lattice.jacobian_det(g["points"], result.theta).reshape(g["mask"].shape)
    J = np.ma.array(J, mask=g["mask"])
    im = ax.imshow(J, origin="lower", extent=g["extent"], cmap="PuOr_r",
                   norm=TwoSlopeNorm(vcenter=1.0, vmin=1 - vrange, vmax=1 + vrange))
    _tissue_axes(ax, title or "Jacobian determinant")
    add_colorbar(im, ax, "det ∇φ")
    return ax


def plot_displacement_sd(
    result: NonRigidAlignment, 
    ax: Optional[Axes] = None, 
    resolution: int = 120, 
    title: str | None = None, 
    vmax: float | None = None
) -> Axes:
    """Heat map of the posterior standard deviation of the displacement (rms of both components)."""
    ax = _get_ax(ax)
    g = displacement_grid(result, resolution=resolution)
    sd = result.displacement_sd(g["points"]).reshape(g["mask"].shape)
    sd = np.ma.array(sd, mask=g["mask"])
    im = ax.imshow(sd, origin="lower", extent=g["extent"], cmap="cividis", vmin=0,
                   vmax=vmax or np.percentile(sd.compressed(), 99))
    _tissue_axes(ax, title or "posterior sd of the displacement")
    add_colorbar(im, ax, "sd (µm)")
    return ax
