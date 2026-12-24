"""Colours, figures and animations of a :class:`~manta.plotting.tissue.Tissue3D`."""
from __future__ import annotations

import shutil
import subprocess

from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import matplotlib as mpl
import numpy as np

from matplotlib.colors import to_hex, to_rgb
from PIL import Image

from ._figure import plot_function
from ._marks import RGB, Axis, ColorScale, Panel, Points
from ._render3d import Camera, Plane, axis_index
from ._theme import domain_colors, get_theme
from .tissue import LATERAL, Tissue3D, as_planes


__all__ = ["cell_style", "plot_tissue_3d", "plot_tissue_sections", "turntable", "sweep", "save_animation"]

CONTEXT = "#b9bcc2"                                         # cells that are not the subject of the picture
CONTEXT_OPACITY = 0.016
CATEGORY_OPACITY, SELECTION_OPACITY, VALUE_OPACITY = 0.8, 0.22, 0.36


# ---------------------------------------------------------------- colours of the cells
def _category_colors(names: Sequence, colors) -> dict:
    """
    One colour per category from a mapping, a sequence, a Matplotlib colour map (evenly spaced), or MANTA's domain palette.

    Categories that a mapping leaves out are missing from the result.
    """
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
    """Colour and opacity of cells with a non-negative value; both reach their full strength at the percentile ``high``."""
    values = np.nan_to_num(np.asarray(values, float), nan=0.0)
    if (values < 0).any():
        raise ValueError("values must not be negative")
    positive = values[values > 0]
    # the exponent keeps low values faint; the colour is reached earlier than the full opacity
    strength = np.clip(values / np.percentile(positive, high), 0, 1) ** 1.3 if len(positive) else np.zeros(len(values))
    share = np.minimum(3.5 * strength, 1)[:, None]
    full = np.array(to_rgb(get_theme().primary if color is None else color))
    return (1 - share) * np.array(to_rgb(CONTEXT)) + share * full, context_opacity + (VALUE_OPACITY if opacity is None else opacity) * strength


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
        Without ``scale``: non-negative values such as the expression of a gene. The opacity of a cell grows with its value; cells without a value
        (0 or NaN) are context. With ``scale``: any values, shown by colour; NaN is context.
    colors : mapping, sequence or str, optional
        With ``labels``: colours by category, in the order of the sorted categories, or the name of a Matplotlib colour map (default: the domain
        palette). With ``values``: one colour (default: the primary colour of the theme).
    highlight : list, optional
        Categories to show; all others become grey context (default: all).
    opacity : float, optional
        Opacity of the highlighted cells, or of the cells with the largest values (default: 0.8 for all categories, 0.22 for a selection, 0.36 for
        values).
    context_opacity : float
        Opacity of the grey cells.
    high : float
        Percentile of the positive values that has the full opacity (without ``scale``).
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
    if scale is not None:
        if values is None:
            raise ValueError("scale needs values")
        return _scale_style(values, scale, opacity, context_opacity)
    if values is not None:
        return _value_style(values, colors, opacity, context_opacity, high)
    return _category_style(labels, colors, highlight, opacity, context_opacity)


# ---------------------------------------------------------------- figures
def _picture_panel(image: Image.Image, title: str = "", pixel_size: float | None = None) -> Panel:
    """Panel with a picture; with ``pixel_size`` its axes have the unit of the positions, and it gets a scale bar."""
    width, height = (n * (pixel_size or 1.0) for n in image.size)
    return Panel([RGB(np.asarray(image)[::-1] / 255.0, (0, width, 0, height))], kind="map", title=title, scalebar=None if pixel_size else 0,
                 x=Axis(limits=(0, width)), y=Axis(limits=(-0.09 * height if pixel_size else 0, height)), legend="figure")


def _keys(labels, colors, highlight, scale) -> list[Points]:
    """Marks without points that name the categories in the legend, or add the colour bar."""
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
        The cells, e.g. ``Tissue3D.from_sections(coords_per_section, z)``.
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
        Further arguments of :meth:`Tissue3D.render`, for example ``dict(hull=False)``.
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
        Thickness of the sections (default: 3 voxels).
    view : (float, float, float)
        Direction from the tissue to the viewer. The cut faces are seen if it lies on the side of the normals of the planes.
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
    camera = tissue.camera(view, pixels, planes=planes)                                 # one scale for all pictures of the tissue
    rows: list[list[Panel]] = [[], []]
    for k, plane in enumerate(planes):
        rows[0].append(_picture_panel(tissue.render(color, alpha, cut=plane, camera=camera, background="white"), titles[k] if titles else ""))
        flat = tissue.section_camera(plane, pixels, 3 * tissue.volume.voxel_size if thickness is None else thickness)
        rows[1].append(_picture_panel(tissue.render_section(plane, color, alpha, thickness=thickness, camera=flat, background="white"),
                                      pixel_size=flat.pixel_size))
    if legend:
        rows[1][-1].add(*_keys(labels, colors, highlight, scale))
    return rows


# ---------------------------------------------------------------- series of pictures
def turntable(tissue: Tissue3D, colors, opacity=0.8, n_frames: int = 180, view=LATERAL, width: int = 1280, perspective: float = 0.12,
              **render) -> Iterator[Image.Image]:
    """
    Pictures of the tissue on its way through one turn about the vertical axis.

    Parameters
    ----------
    tissue : Tissue3D
        The cells.
    colors, opacity : see :meth:`Tissue3D.render`
        Style of the cells.
    n_frames : int
        Number of pictures; the first one would follow the last one without a step.
    view : (float, float, float)
        Direction of the first picture.
    width : int
        Width in pixels. The scale is the same in all pictures.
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
    points = tissue.points[tissue.in_tissue]
    low, high = points.min(0), points.max(0)
    centre = (low + high) / 2
    radius = np.linalg.norm((points - centre)[:, [0, 2]], axis=1).max() + 3 * tissue.volume.voxel_size
    border = [0, 3 * tissue.volume.voxel_size, 0]
    circle = np.array([[np.cos(a), 0.0, np.sin(a)] for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)]) * radius + [centre[0], 0.0, centre[2]]
    first = Camera(np.concatenate([circle + [0, low[1], 0] - border, circle + [0, high[1], 0] + border]), view, width, perspective)
    x, y, z = view
    for angle in np.linspace(0, 2 * np.pi, n_frames, endpoint=False):
        turned = (x * np.cos(angle) + z * np.sin(angle), y, z * np.cos(angle) - x * np.sin(angle))
        yield tissue.render(colors, opacity, camera=first.turned(turned), **render)


def sweep(tissue: Tissue3D, colors, opacity=0.8, axis: int | str = "z", n_frames: int = 180, start: float | None = None, stop: float | None = None,
          flat: bool = False, view=LATERAL, width: int = 1280, **render) -> Iterator[Image.Image]:
    """
    Pictures of the tissue while a plane moves through it along an axis.

    Parameters
    ----------
    tissue : Tissue3D
        The cells.
    colors, opacity : see :meth:`Tissue3D.render`
        Style of the cells.
    axis : {"x", "y", "z"} or int
        Direction of the movement; "z" runs through the stack.
    n_frames : int
        Number of pictures.
    start, stop : float, optional
        First and last position of the plane (default: through the whole tissue, starting on the side of the viewer).
    flat : bool
        Show the section itself (:meth:`Tissue3D.render_section`) instead of the cut tissue.
    view : (float, float, float)
        Direction from the tissue to the viewer; it decides from which side the tissue is removed.
    width : int
        Width in pixels. The scale is the same in all pictures.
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
    Write pictures as an animation. They are written one by one, so a long series does not fill the memory.

    Parameters
    ----------
    frames : iterable of PIL.Image.Image
        Pictures of one size, for example from :func:`turntable` or :func:`sweep`. Transparent parts become white.
    path : str or Path
        ``.gif``, or ``.mp4``, which needs the program ``ffmpeg``.
    fps : float
        Pictures per second. GIF files store the time per picture in steps of 10 ms.

    Returns
    -------
    Path
        ``path``.
    """
    path = Path(path)
    pictures = (_on_white(frame) for frame in frames)
    first = next(pictures, None)
    if first is None:
        raise ValueError("an animation needs at least one picture")
    if path.suffix.lower() == ".gif":
        first.save(path, save_all=True, append_images=pictures, duration=max(10 * round(100 / fps), 20), loop=0)
    elif path.suffix.lower() == ".mp4":
        _write_mp4(first, pictures, path, fps)
    else:
        raise ValueError(f"an animation cannot be saved as {path.suffix!r}; use .gif or .mp4")
    return path


def _on_white(image: Image.Image) -> Image.Image:
    if image.mode != "RGBA":
        return image.convert("RGB")
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def _write_mp4(first: Image.Image, others: Iterable[Image.Image], path: Path, fps: float) -> None:
    """Pass the pictures to ffmpeg. H.264 needs an even width and height, so a white line is added if necessary."""
    program = shutil.which("ffmpeg")
    if program is None:
        raise RuntimeError("writing .mp4 needs the program ffmpeg, which was not found; use .gif instead")
    source = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{first.width}x{first.height}", "-r", str(fps), "-i", "-"]
    encoding = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    command = [program, "-y", "-loglevel", "error", *source, *encoding, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        process.stdin.write(first.tobytes())                                            # type: ignore[union-attr]
        for picture in others:
            if picture.size != first.size:
                raise ValueError("all pictures of an animation must have the same size")
            process.stdin.write(picture.tobytes())                                      # type: ignore[union-attr]
    if process.returncode:
        raise RuntimeError(f"ffmpeg failed with exit status {process.returncode}")
