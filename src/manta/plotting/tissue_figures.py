"""Colours, figures and animations of a :class:`~manta.plotting.tissue.Tissue3D`."""
from __future__ import annotations

import itertools
import shutil
import subprocess

from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import matplotlib as mpl
import numpy as np

from matplotlib.colors import to_hex, to_rgb
from PIL import Image

from ._figure import plot_function
from ._marks import RGB, ColorScale, Panel, Points
from ._render3d import Plane, axis_index
from ._theme import domain_colors, get_theme
from .tissue import LATERAL, Tissue3D, as_planes


__all__ = ["cell_style", "plot_tissue_3d", "plot_tissue_sections", "turntable", "sweep", "save_animation"]

CONTEXT = "#b9bcc2"                                         # cells in the background
CONTEXT_OPACITY = 0.016
CATEGORY_OPACITY, SELECTION_OPACITY, VALUE_OPACITY = 0.8, 0.22, 0.36


# ---------------------------------------------------------------- colours of the cells
def _category_colors(names: Sequence, colors) -> dict:
    """One colour per category, without those that a mapping leaves out."""
    if isinstance(colors, Mapping):
        return {name: colors[name] for name in names if name in colors}
    if isinstance(colors, str):
        colors = [to_hex(color) for color in mpl.colormaps[colors](np.linspace(0, 1, len(names)))]
    if colors is None:
        colors = domain_colors(len(names))
    if len(colors) < len(names):
        raise ValueError(f"{len(names)} categories but {len(colors)} colours")
    return dict(zip(names, colors))


def _category_style(labels, colors, highlight, opacity, context_opacity) -> tuple[np.ndarray, np.ndarray]:
    """Colour and opacity of cells with a category."""
    categories, index = np.unique(np.asarray(labels), return_inverse=True)
    names = list(categories)
    palette = _category_colors(names, colors)
    if highlight is not None:
        missing = [name for name in highlight if name not in names]
        if missing:
            raise ValueError(f"unknown categories: {missing}")
        palette = {name: color for name, color in palette.items() if name in highlight}
    if opacity is None:
        opacity = CATEGORY_OPACITY if highlight is None else SELECTION_OPACITY
    color = np.array([to_rgb(palette.get(name, CONTEXT)) for name in names])
    return color[index], np.array([opacity if name in palette else context_opacity for name in names])[index]


def _value_style(values, color, opacity, context_opacity, high) -> tuple[np.ndarray, np.ndarray]:
    """Colour and opacity of cells with a non-negative value; the opacity is highest at the percentile ``high``."""
    values = np.asarray(values, float)
    if (values < 0).any():
        raise ValueError("values must not be negative")
    positive = values[np.isfinite(values) & (values > 0)]
    known = np.isfinite(values)
    strength = np.where(known, np.clip(values / (np.percentile(positive, high) if len(positive) else 1.0), 0, 1), 0.0) ** 1.3
    share = np.minimum(3.5 * strength, 1)[:, None]
    full = np.array(to_rgb(get_theme().primary if color is None else color))
    alpha = context_opacity + (VALUE_OPACITY if opacity is None else opacity) * strength
    return (1 - share) * np.array(to_rgb(CONTEXT)) + share * full, np.where(known, alpha, 0.0)


def _scale_style(values, scale: ColorScale, opacity, context_opacity) -> tuple[np.ndarray, np.ndarray]:
    """Colour and opacity of cells with a value on a colour scale."""
    values = np.asarray(values, float)
    norm = (mpl.colors.LogNorm if scale.log else mpl.colors.Normalize)(scale.vmin, scale.vmax, clip=True)
    known = np.isfinite(values)
    color = mpl.colormaps[scale.cmap](np.asarray(norm(np.where(known, values, scale.vmin))))[:, :3]
    return np.where(known[:, None], color, to_rgb(CONTEXT)), np.where(known, CATEGORY_OPACITY if opacity is None else opacity, context_opacity)


def cell_style(labels=None, values=None, colors=None, highlight: Sequence | None = None, opacity: float | None = None,
               context_opacity: float = CONTEXT_OPACITY, high: float = 97.0, scale: ColorScale | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Colour and opacity of every cell for :meth:`Tissue3D.render`.

    Parameters
    ----------
    labels : (n_cells,) array, optional
        Category of every cell, for example its domain or region.
    values : (n_cells,) array, optional
        Without ``scale``: non-negative values such as the expression of a gene, shown by opacity. Cells with 0 are grey, cells with NaN are not
        drawn. With ``scale``: any values, shown by colour. Cells with NaN are grey.
    colors : mapping, sequence or str, optional
        With ``labels``: colours of the sorted categories, or the name of a Matplotlib colour map (default: the domain palette). With ``values``: one
        colour (default: the primary colour of the theme).
    highlight : list, optional
        Categories to show; the others are grey (default: all).
    opacity : float, optional
        Opacity of the shown categories, or of the largest values (default: lower for a selection and for values).
    context_opacity : float
        Opacity of the grey cells.
    high : float
        Percentile of the positive values that has the full opacity; not used with ``scale``.
    scale : ColorScale, optional
        Colours of ``values``, for example ``ColorScale.of(values, "viridis", "depth (µm)")``.

    Returns
    -------
    colors : (n_cells, 3) array
        sRGB values in 0..1.
    opacity : (n_cells,) array
    """
    if (labels is None) == (values is None):
        raise ValueError("give either labels or values")
    if highlight is not None and labels is None:
        raise ValueError("highlight needs labels")
    if scale is not None:
        if values is None or colors is not None:
            raise ValueError("scale needs values, and replaces colors")
        return _scale_style(values, scale, opacity, context_opacity)
    if values is not None:
        return _value_style(values, colors, opacity, context_opacity, high)
    return _category_style(labels, colors, highlight, opacity, context_opacity)


# ---------------------------------------------------------------- figures
def _picture_panel(image: Image.Image, title: str = "", pixel_size: float | None = None) -> Panel:
    """Panel with a picture, and with a scale bar if ``pixel_size`` is known."""
    width, height = (n * (pixel_size or 1.0) for n in image.size)
    return Panel([RGB(np.asarray(image)[::-1] / 255.0, (0, width, 0, height))], kind="map", title=title, scalebar=None if pixel_size else 0,
                 legend="figure")


def _keys(labels, colors, highlight, scale) -> list[Points]:
    """Marks without points, for the legend or the colour bar."""
    if labels is None:
        return [] if scale is None else [Points([], [], values=[], scale=scale)]
    palette = _category_colors(list(np.unique(np.asarray(labels))), colors)
    order = [name for name in (colors if isinstance(colors, Mapping) else palette) if name in palette]
    return [Points([], [], color=to_hex(palette[name]), label=str(name)) for name in order if highlight is None or name in highlight]


@plot_function
def plot_tissue_3d(tissue: Tissue3D, labels=None, values=None, colors: Any = None, highlight: Sequence | None = None, opacity: float | None = None,
                   view=LATERAL, cut: Plane | Sequence[Plane] | None = None, pixels: int = 1600, title: str | None = None, legend: bool = True,
                   scale: ColorScale | None = None, render: Mapping | None = None) -> Panel:
    """
    Reconstructed tissue as a density of cells inside a glass hull: regions, domains or the expression of a gene.

    Parameters
    ----------
    tissue : Tissue3D
        The cells.
    labels, values, colors, highlight, opacity, scale : see :func:`cell_style`
        What the cells show; give either ``labels`` or ``values``.
    view : (float, float, float)
        Direction from the tissue to the viewer.
    cut : Plane or sequence of Plane, optional
        Remove the tissue in front of the plane, or the corner in front of all planes.
    pixels : int
        Width of the picture in pixels.
    title : str, optional
        Title of the panel.
    legend : bool
        Name the categories, or draw the colour bar of ``scale``.
    render : mapping, optional
        Further arguments of :meth:`Tissue3D.render`.
    """
    color, alpha = cell_style(labels, values, colors, highlight, opacity, scale=scale)
    settings = dict(view=view, width=pixels, cut=cut, background="white") | dict(render or {})
    panel = _picture_panel(tissue.render(color, alpha, **settings), title or "")
    return panel.add(*_keys(labels, colors, highlight, scale)) if legend else panel


@plot_function
def plot_tissue_sections(tissue: Tissue3D, planes: Sequence[Plane], labels=None, values=None, colors: Any = None,
                         highlight: Sequence | None = None, opacity: float | None = None, thickness: float | None = None, view=LATERAL,
                         pixels: int = 800, titles: Sequence[str] | None = None, legend: bool = True,
                         scale: ColorScale | None = None) -> list[list[Panel]]:
    """
    Virtual sections in any direction: the cut tissue in the first row, the sections below it.

    Parameters
    ----------
    tissue : Tissue3D
        The cells.
    planes : sequence of Plane
        The sections, e.g. ``[Plane.tilted(angle, centre) for angle in (0, 45, 90)]``.
    labels, values, colors, highlight, opacity, scale : see :func:`cell_style`
        What the cells show; give either ``labels`` or ``values``.
    thickness : float, optional
        Default: :attr:`Tissue3D.section_thickness`.
    view : (float, float, float)
        Direction from the tissue to the viewer; the normals of the planes should point to the same side.
    pixels : int
        Width of every picture in pixels.
    titles : sequence of str, optional
        Title of every column.
    legend : bool
        Name the categories, or draw the colour bar of ``scale``.
    """
    planes = as_planes(planes)
    if titles is not None and len(titles) != len(planes):
        raise ValueError(f"{len(titles)} titles for {len(planes)} planes")
    color, alpha = cell_style(labels, values, colors, highlight, opacity, scale=scale)
    thickness = tissue.section_thickness if thickness is None else thickness
    camera = tissue.camera(view, pixels, planes=planes)
    rows: list[list[Panel]] = [[], []]
    for k, plane in enumerate(planes):
        rows[0].append(_picture_panel(tissue.render(color, alpha, cut=plane, camera=camera, background="white"), titles[k] if titles else ""))
        flat = tissue.section_camera(plane, pixels, thickness)
        rows[1].append(_picture_panel(tissue.render_section(plane, color, alpha, thickness=thickness, camera=flat, background="white"),
                                      pixel_size=flat.pixel_size))
    if legend:
        rows[1][-1].add(*_keys(labels, colors, highlight, scale))
    return rows


# ---------------------------------------------------------------- series of pictures
def turntable(tissue: Tissue3D, colors, opacity=0.8, n_frames: int = 180, view=LATERAL, width: int = 1280, perspective: float = 0.12,
              **render) -> Iterator[Image.Image]:
    """
    Pictures of one turn about the vertical axis, all with the same scale.

    Parameters
    ----------
    tissue : Tissue3D
        The cells.
    colors, opacity : see :meth:`Tissue3D.render`
        Style of the cells.
    n_frames : int
        Number of pictures.
    view : (float, float, float)
        Direction of the first picture.
    width : int
        In pixels.
    perspective : float
        See :meth:`Tissue3D.camera`.
    **render
        Further arguments of :meth:`Tissue3D.render`.

    Yields
    ------
    PIL.Image.Image

    Examples
    --------
    >>> save_animation(turntable(tissue, colors, opacity, n_frames=600), "turn.mp4", fps=60)
    """
    first = tissue.turntable_camera(view, width, perspective)
    x, y, z = view
    for angle in np.linspace(0, 2 * np.pi, n_frames, endpoint=False):
        turned = (x * np.cos(angle) + z * np.sin(angle), y, z * np.cos(angle) - x * np.sin(angle))
        yield tissue.render(colors, opacity, camera=first.turned(turned), **render)


def sweep(tissue: Tissue3D, colors, opacity=0.8, axis: int | str = "z", n_frames: int = 180, start: float | None = None, stop: float | None = None,
          flat: bool = False, view=LATERAL, width: int = 1280, **render) -> Iterator[Image.Image]:
    """
    Pictures of a plane that moves through the tissue, all with the same scale.

    Parameters
    ----------
    tissue : Tissue3D
        The cells.
    colors, opacity : see :meth:`Tissue3D.render`
        Style of the cells.
    axis : {"x", "y", "z"} or int
        Direction of the movement.
    n_frames : int
        Number of pictures.
    start, stop : float, optional
        First and last position of the plane (default: the whole tissue, away from the viewer).
    flat : bool
        Show only the section.
    view : (float, float, float)
        Direction from the tissue to the viewer.
    width : int
        In pixels.
    **render
        Further arguments of :meth:`Tissue3D.render`, or of :meth:`Tissue3D.render_section` with ``flat``.

    Yields
    ------
    PIL.Image.Image
    """
    axis = axis_index(axis)
    toward = np.sign(view[axis])
    if toward == 0:
        raise ValueError("the view is parallel to the plane")
    position = tissue.points[tissue.in_tissue, axis]
    nearest, farthest = (position.max(), position.min()) if toward > 0 else (position.min(), position.max())
    planes = [Plane.across(axis, p, toward) for p in np.linspace(nearest if start is None else start, farthest if stop is None else stop, n_frames)]
    if flat:
        camera = tissue.section_camera(planes[0], width)
        for plane in planes:
            yield tissue.render_section(plane, colors, opacity, camera=camera, **dict(soft=True, hull=True) | render)
    else:
        camera = tissue.camera(view, width, planes=[planes[0], planes[len(planes) // 2], planes[-1]])
        for plane in planes:
            yield tissue.render(colors, opacity, cut=plane, camera=camera, **render)


def save_animation(frames: Iterable[Image.Image], path: str | Path, fps: float = 30.0) -> Path:
    """
    Write pictures as an animation, one by one. If this fails, no file is left behind.

    Parameters
    ----------
    frames : iterable of PIL.Image.Image
        Pictures of one size. Transparent parts become white.
    path : str or Path
        ``.gif``, or ``.mp4``, which needs the program ``ffmpeg``.
    fps : float
        Pictures per second; at most 50 in a GIF, which stores times in steps of 10 ms.

    Returns
    -------
    Path
        ``path``.
    """
    path = Path(path)
    writers = {".gif": _write_gif, ".mp4": _write_mp4}
    if path.suffix.lower() not in writers:
        raise ValueError(f"an animation cannot be saved as {path.suffix!r}; use .gif or .mp4")
    pictures = _opaque(frames)
    first = next(pictures, None)
    if first is None:
        raise ValueError("an animation needs at least one picture")
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    try:
        writers[path.suffix.lower()](first, pictures, partial, fps)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def _opaque(frames: Iterable[Image.Image]) -> Iterator[Image.Image]:
    """Pictures on white, which must all have the size of the first one."""
    size = None
    for frame in frames:
        size = size or frame.size
        if frame.size != size:
            raise ValueError("all pictures of an animation must have the same size")
        yield Image.alpha_composite(Image.new("RGBA", size, "white"), frame.convert("RGBA")).convert("RGB")


def _write_gif(first: Image.Image, others: Iterable[Image.Image], path: Path, fps: float) -> None:
    first.save(path, save_all=True, append_images=others, duration=max(10 * round(100 / fps), 20), loop=0)


def _write_mp4(first: Image.Image, others: Iterable[Image.Image], path: Path, fps: float) -> None:
    program = shutil.which("ffmpeg")
    if program is None:
        raise RuntimeError("writing .mp4 needs the program ffmpeg, which was not found; use .gif instead")
    source = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{first.width}x{first.height}", "-r", str(fps), "-i", "-"]
    even_size = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white"]                    # required by H.264
    encoding = ["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    process = subprocess.Popen([program, "-y", "-loglevel", "error", *source, *even_size, *encoding, str(path)], stdin=subprocess.PIPE)
    try:
        with process:
            for picture in itertools.chain([first], others):
                process.stdin.write(picture.tobytes())                                  # type: ignore[union-attr]
    except BrokenPipeError:                                                             # ffmpeg stopped early; its exit status tells why
        pass
    if process.returncode:
        raise RuntimeError(f"ffmpeg failed with exit status {process.returncode}")
