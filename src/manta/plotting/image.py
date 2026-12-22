"""Image stage: density images, robust weights and the schedule from coarse to fine."""
from __future__ import annotations

import numpy as np

from ._cells import common_limits
from ._compute import density_level
from ._figure import plot_function
from ._marks import Axis, Bars, ColorScale, Line, Panel, Raster
from ._theme import get_theme


__all__ = ["plot_density_levels", "plot_robust_weights", "plot_schedule"]


def _level_images(result, domain_model, sections, snapshots, config, levels):
    """Output of :func:`density_level` for every requested level, each with its own field if there are snapshots."""
    fields = [(lattice, coefficients) for stage, _, lattice, coefficients in snapshots or [] if stage in ("affine", "image")]
    n_levels = len([entry for entry in result.image_history if "noise_variance" in entry])
    levels = range(n_levels) if levels is None else [level % n_levels for level in levels]
    if fields and len(fields) != n_levels:
        raise ValueError(f"{len(fields)} snapshots for {n_levels} levels")
    for level in levels:
        field = dict(lattice=fields[level][0], coefficients=fields[level][1]) if fields else {}
        yield density_level(result, domain_model, sections, level, config=config, **field)


@plot_function
def plot_density_levels(result, domain_model, sections: tuple[int, int] = (0, 1), channel="occupancy", snapshots=None, config=None,
                        levels=None) -> list[list[Panel]]:
    """
    The images compared by the image stage: warped source, target and their difference, one column per level.

    In the difference, positive values mark tissue that is denser in the source and negative values tissue that is denser
    in the target.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    domain_model : DomainModel
        Domains used by the registration.
    sections : (int, int)
        Index of the source and the target section in ``domain_model``.
    channel : "occupancy" or int
        Density of all cells, or the index of a domain at the finest level. The coarser domain that contains it is
        shown at every level.
    snapshots : list of (stage, step, lattice, coefficients), optional
        Fields after every level, collected with ``callback`` of :func:`manta.align_non_rigid` (default: the final field).
    config : PairwiseConfig, optional
        Configuration of the registration.
    levels : sequence of int, optional
        Levels to show; negative values count from the finest (default: all).
    """
    theme = get_theme()
    images, rows = [], [[], [], []]
    for level in _level_images(result, domain_model, sections, snapshots, config, levels):
        index = 0 if channel == "occupancy" else 1 + int(domain_model.membership(level["n_domains"])[channel].argmax())
        images.append((level, level["source"][..., index].T, level["target"][..., index].T))
    top = max(float(np.percentile(np.r_[source[source > 0.02], target[target > 0.02], 0.1], 99)) for _, source, target in images)
    density_scale = ColorScale.of(np.concatenate([np.r_[source.ravel(), target.ravel()] for _, source, target in images]), theme.sequential, "density",
                                  vmin=0.0, vmax=top)
    difference_scale = ColorScale.of(np.concatenate([(source - target).ravel() for _, source, target in images]), theme.diverging, "difference",
                                     center=0.0, vmax=0.5 * top)
    for column, (level, source, target) in enumerate(images):
        tissue = np.isfinite(level["weights"].T)
        title = f"σ = {level['sigma']:.0f} µm\n{level['n_domains']} domains"
        for row, (values, scale, name) in enumerate(((source, density_scale, "source"), (target, density_scale, "target"),
                                                     (source - target, difference_scale, "difference"))):
            panel = Panel([Raster(np.where(tissue, values, np.nan), level["extent"], scale, name)], kind="map", title=title if row == 0 else "",
                          row_label=name if column == 0 else "", scalebar=None if row + column == 0 else 0)
            panel.x, panel.y = common_limits(result.target_coords, result.transform())
            rows[row].append(panel)
    return rows


@plot_function
def plot_robust_weights(result, domain_model, sections: tuple[int, int] = (0, 1), snapshots=None, config=None, levels=None) -> list[Panel]:
    """
    Robust weight of every pixel at each level; small weights mark tissue that the images cannot explain.

    The weights are recomputed from the field and the residual variance at the end of the level, and shown relative to
    the largest possible weight.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    domain_model : DomainModel
        Domains used by the registration.
    sections : (int, int)
        Index of the source and the target section in ``domain_model``.
    snapshots : list of (stage, step, lattice, coefficients), optional
        Fields after every level, collected with ``callback`` of :func:`manta.align_non_rigid` (default: the final field).
    config : PairwiseConfig, optional
        Configuration of the registration.
    levels : sequence of int, optional
        Levels to show; negative values count from the finest (default: all).
    """
    theme = get_theme()
    images = list(_level_images(result, domain_model, sections, snapshots, config, levels))
    # the largest possible weight depends on the number of channels, so weights are shown relative to it
    image_dof = 4.0 if config is None else config.image_dof
    scale = ColorScale(theme.uncertainty, 0.0, 1.0, "weight / largest weight")
    panels = []
    for i, level in enumerate(images):
        largest = 1.0 if image_dof is None else (image_dof + level["source"].shape[2]) / image_dof
        panel = Panel([Raster(level["weights"].T / largest, level["extent"], scale, "relative weight")], kind="map", title=f"σ = {level['sigma']:.0f} µm",
                      scalebar=None if i == 0 else 0)
        panel.x, panel.y = common_limits(result.target_coords, result.transform())
        panels.append(panel)
    return panels


@plot_function
def plot_schedule(result) -> list[Panel]:
    """
    Blur width, number of field parameters, residual and number of evaluations of every level of the image stage.

    Parameters
    ----------
    result : NonRigidAlignment
        Registration to show.
    """
    theme = get_theme()
    history = [entry for entry in result.image_history if "noise_variance" in entry]
    x = np.arange(1, len(history) + 1)
    names = ["affine" if entry["level"] < 0 else str(i) for i, entry in zip(x, history)]
    level_axis = lambda: Axis("level", limits=(0.5, len(x) + 0.5), ticks=x, ticktext=names)
    n_parameters = np.array([entry["n_parameters"] if entry["level"] < 0 else 2 * entry["n_parameters"] for entry in history], float)
    return [Panel([Line(x, [entry["sigma"] for entry in history], marker="o")], x=level_axis(), y=Axis("blur width σ (µm)", log=True)),
            Panel([Line(x, n_parameters, marker="o")], x=level_axis(), y=Axis("field parameters", log=True)),
            Panel([Line(x, [np.sqrt(entry["noise_variance"]) for entry in history], marker="o")], x=level_axis(), y=Axis("residual sd τ")),
            Panel([Bars(x, [entry["n_evaluations"] for entry in history], theme.primary, width=0.6)], x=level_axis(), y=Axis("evaluations"))]
