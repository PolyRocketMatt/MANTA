"""Image stage: density images, robust weights and the schedule from coarse to fine."""
from __future__ import annotations

import numpy as np

from ._compute import density_level
from ._figure import plot_function
from ._marks import Axis, Bars, ColorScale, Line, Panel, Raster
from ._theme import get_theme


__all__ = ["plot_density_levels", "plot_robust_weights", "plot_schedule"]


def _level_images(result, model, sections, snapshots, config, levels):
    fields = [s for s in snapshots or [] if s[0] in ("affine", "image")]
    n = len([h for h in result.history_image if "tau2" in h])
    levels = range(n) if levels is None else [level % n for level in levels]
    if fields and len(fields) != n:
        raise ValueError(f"{len(fields)} snapshots for {n} levels")
    for level in levels:
        field = dict(lattice=fields[level][2], theta=fields[level][3]) if fields else {}
        yield density_level(result, model, sections, level, config=config, **field)


@plot_function
def plot_density_levels(result, model, sections: tuple[int, int] = (0, 1), channel="occupancy", snapshots=None, config=None, levels=None) -> list[list[Panel]]:
    """
    The images compared by the image stage: warped source, target and their difference, one column per level.

    Parameters
    ----------
    model : DomainModel
    sections : index of the source and the target section in ``model``
    channel : "occupancy", or the index of a component at the finest level
        The coarser domain that contains the component is shown at every level.
    snapshots : list, optional
        Fields after every level, collected with ``callback`` of :func:`manta.align_non_rigid` (default: the final field).
    """
    theme = get_theme()
    density = ColorScale(theme.sequential, 0.0, 1.0, "density")
    images, rows = [], [[], [], []]
    for level in _level_images(result, model, sections, snapshots, config, levels):
        c = 0 if channel == "occupancy" else 1 + int(model.membership(level["n_domains"])[channel].argmax())
        images.append((level, level["source"][..., c].T, level["target"][..., c].T))
    top = max(float(np.percentile(np.r_[a[a > 0.02], b[b > 0.02], 0.1], 99)) for _, a, b in images)
    density = ColorScale.of(np.concatenate([np.r_[a.ravel(), b.ravel()] for _, a, b in images]), theme.sequential, "density", vmin=0.0, vmax=top)
    difference = ColorScale.of(np.concatenate([(a - b).ravel() for _, a, b in images]), theme.diverging, "difference", center=0.0, vmax=0.5 * top)
    for column, (level, a, b) in enumerate(images):
        tissue = np.isfinite(level["weights"].T)
        title = f"σ = {level['sigma']:.0f} µm\n{level['n_domains']} domains"
        for row, (values, scale, name) in enumerate(((a, density, "source"), (b, density, "target"), (a - b, difference, "difference"))):
            panel = Panel([Raster(np.where(tissue, values, np.nan), level["extent"], scale, name)], kind="map", title=title if row == 0 else "",
                          row_label=name if column == 0 else "", scalebar=None if row + column == 0 else 0)
            panel.x, panel.y = _tissue_axes(result)
            rows[row].append(panel)
    return rows


def _tissue_axes(result):
    from ._cells import common_limits
    return common_limits(result.target_coords, result.transform())


@plot_function
def plot_robust_weights(result, model, sections: tuple[int, int] = (0, 1), snapshots=None, config=None, levels=None) -> list[Panel]:
    """
    Robust weight of every pixel at each level; small weights mark tissue that the images cannot explain.

    The weights are recomputed from the field and the residual variance at the end of the level.
    """
    theme = get_theme()
    images = list(_level_images(result, model, sections, snapshots, config, levels))
    # the largest possible weight depends on the number of channels, so weights are shown relative to it
    config_dof = 4.0 if config is None else config.image_dof
    scale = ColorScale(theme.uncertainty, 0.0, 1.0, "weight / largest weight")
    panels = []
    for i, level in enumerate(images):
        largest = 1.0 if config_dof is None else (config_dof + level["source"].shape[2]) / config_dof
        panel = Panel([Raster(level["weights"].T / largest, level["extent"], scale, "relative weight")], kind="map", title=f"σ = {level['sigma']:.0f} µm",
                      scalebar=None if i == 0 else 0)
        panel.x, panel.y = _tissue_axes(result)
        panels.append(panel)
    return panels


@plot_function
def plot_schedule(result) -> list[Panel]:
    """Blur width, number of field parameters, residual and number of evaluations of every level of the image stage."""
    theme = get_theme()
    history = [h for h in result.history_image if "tau2" in h]
    x = np.arange(1, len(history) + 1)
    names = ["affine" if h["level"] < 0 else str(i) for i, h in zip(x, history)]
    axis = lambda: Axis("level", limits=(0.5, len(x) + 0.5), ticks=x, ticktext=names)
    parameters = np.array([h["P"] if h["level"] < 0 else 2 * h["P"] for h in history], float)
    return [Panel([Line(x, [h["sigma"] for h in history], marker="o")], x=axis(), y=Axis("blur width σ (µm)", log=True)),
            Panel([Line(x, parameters, marker="o")], x=axis(), y=Axis("field parameters", log=True)),
            Panel([Line(x, [np.sqrt(h["tau2"]) for h in history], marker="o")], x=axis(), y=Axis("residual sd τ")),
            Panel([Bars(x, [h["nfev"] for h in history], theme.primary, width=0.6)], x=axis(), y=Axis("evaluations"))]
