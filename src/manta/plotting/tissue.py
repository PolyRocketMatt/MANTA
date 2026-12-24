"""Reconstructed tissue in three dimensions: densities of cells inside a glass hull, cut by planes, with surfaces around structures.

>>> tissue = Tissue3D.from_reconstruction(reconstruction)
>>> colors, opacity = cell_style(labels=regions)
>>> tissue.render(colors, opacity, cut=Plane.across("z", 2500.0)).save("cut.png")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from matplotlib.colors import to_rgb
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter, label

from ..core.graph import median_spacing
from ._render3d import (Camera, Hull, Plane, Volume, axis_index, composite_cells, opaque_image, over, plane_layers, removed_depth, to_linear,
                        transparent_image)
from ._theme import get_theme


__all__ = ["Tissue3D", "Plane", "Surface"]

LATERAL = (-1.0, 0.32, -0.42)                               # default view, from the side
LIGHT = (-0.35, 0.9, 0.55)                                  # to the right, up and towards the viewer
ABSORPTION = 11.0
GLASS = "#aab3c0"
FRONT_GLASS = dict(face=0.03, rim=0.55, power=2.6, gloss=0.05)
BACK_GLASS = dict(face=0.07, rim=0.25, power=2.0)

PLANE, PLANE_LINE, MUTED = "#6f8fb5", "#27405f", "#d9dbe0"
BORDER, SECTION, CUT_DEPTH = 3.0, 3.0, 3.5                  # in voxels: around the tissue, thickness of a section, coloured part behind a cut


@dataclass
class _View:
    """What pictures with one camera and one cut share."""
    light: np.ndarray
    glass: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(eq=False)
class Surface:
    """
    Closed surface around a structure, made by :meth:`Tissue3D.surface`.

    Parameters
    ----------
    distance : array
        Distance to the surface on the grid of the tissue, positive inside.
    color : str
        Colour of the surface.
    solid : bool
        Opaque body instead of glass; it hides the cells.
    opacity : float
        Opacity of the glass where it faces the viewer.
    """
    distance: np.ndarray
    color: str
    solid: bool = False
    opacity: float = 0.12

    def layers(self, camera: Camera, volume: Volume, n_jobs: int | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Parts in front of and behind the cells."""
        hull, color = Hull(camera, volume, self.distance, n_jobs=n_jobs), to_linear(to_rgb(self.color))
        if self.solid:
            return hull.solid(color, 0.25 * color + 0.75 * to_linear(to_rgb(MUTED))), None
        return (hull.layer(0, color, self.opacity, rim=0.6, power=1.6, gloss=0.1), hull.layer(1, color, 0.8 * self.opacity, rim=0.3, power=1.8))


class Tissue3D:
    """
    Cells in three dimensions, and pictures of them.

    Labels, values, colours and opacities are given per cell, also for a tissue made by :meth:`mirrored`.

    Parameters
    ----------
    points : (n_cells, 3) array
        Positions; the second column points upwards in the picture.
    cell_radius : float, optional
        Radius of a cell in the picture, in the unit of the positions (default: from the extent).
    voxel_size : float, optional
        Resolution of the hull and of the light (default: from the extent).
    hull_smoothness, hull_margin : float
        Blur of the hull, and its distance from the tissue, in voxels.

    Attributes
    ----------
    points : (n_points, 3) array
        Positions.
    volume : Volume
        Cell density and hull on a grid.
    in_tissue : (n_points,) bool array
        False for debris apart from the tissue, which is not drawn.
    cells : (n_points,) int array
        Cell that every point shows.
    """

    def __init__(self, points, cell_radius: float | None = None, voxel_size: float | None = None, hull_smoothness: float = 3.0,
                 hull_margin: float = 2.0):
        self.points = np.asarray(points, float)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) < 10:
            raise ValueError("points must have shape (n_cells, 3), with at least 10 cells")
        if not np.isfinite(self.points).all():
            raise ValueError("points must be finite")
        self.volume = Volume(self.points, voxel_size, hull_smoothness, hull_margin)
        self.in_tissue = self.volume.in_tissue
        self.cell_radius = float(np.ptp(self.points[self.in_tissue], axis=0).max() / 1500 if cell_radius is None else cell_radius)
        self.cells = np.arange(len(self.points))
        self._n_cells = len(self.points)
        self._last_view: tuple[tuple, _View] | None = None

    @classmethod
    def from_reconstruction(cls, reconstruction, **kwargs) -> "Tissue3D":
        """Tissue from the output of :func:`manta.reconstruct`. ``kwargs`` are passed to :meth:`from_sections`."""
        sections = range(len(reconstruction.slices))
        return cls.from_sections([reconstruction.aligned(k) for k in sections], [reconstruction.slices[k].z for k in sections], **kwargs)

    @classmethod
    def from_sections(cls, coords_per_section: Sequence, z, next_coords: Sequence | None = None, previous_coords: Sequence | None = None,
                      seed: int = 0, **kwargs) -> "Tissue3D":
        """
        Tissue from aligned sections, each of which fills the space halfway to its neighbours.

        The depth of a cell within its section is not measured. It is drawn at random, for the display only.

        Parameters
        ----------
        coords_per_section : list of (n_cells, 2) arrays
            Aligned positions.
        z : (n_sections,) array
            Positions of the sections along the cutting axis, strictly increasing.
        next_coords, previous_coords : list of (n_cells, 2) arrays, optional
            Where the cells of every section lie in the section after and before it. A cell moves towards that place with its depth.
        seed : int
            Seed of the depths.
        **kwargs
            Further arguments of :class:`Tissue3D`.

        Returns
        -------
        Tissue3D
            The cells are in the order of the sections.
        """
        coords, z = [np.asarray(c, float) for c in coords_per_section], np.asarray(z, float)
        if len(coords) != len(z):
            raise ValueError(f"{len(coords)} sections but {len(z)} positions z")
        if len(z) > 1 and not np.all(np.diff(z) > 0):
            raise ValueError("z must increase strictly")
        counts = [len(c) for c in coords]
        section, own = np.repeat(np.arange(len(z)), counts), np.concatenate(coords)
        gaps = np.diff(z) if len(z) > 1 else np.array([median_spacing(own)])
        after, before = np.r_[gaps, gaps[-1]][section], np.r_[gaps[0], gaps][section]
        # share of the way to the next (> 0) or the previous section (< 0)
        share = np.random.default_rng(seed).uniform(-0.5, 0.5, len(own))
        position = own.copy()
        for neighbours, side in ((next_coords, share > 0), (previous_coords, share < 0)):
            if neighbours is not None:
                other = np.concatenate([np.asarray(c, float) for c in neighbours])
                if other.shape != own.shape:
                    raise ValueError("next_coords and previous_coords need one position for every cell")
                position[side] += np.abs(share[side, None]) * (other[side] - own[side])
        return cls(np.c_[position, z[section] + share * np.where(share > 0, after, before)], **kwargs)

    @property
    def section_thickness(self) -> float:
        """Thickness of a virtual section, unless another one is given."""
        return SECTION * self.volume.voxel_size

    @property
    def _border(self) -> float:
        return BORDER * self.volume.voxel_size

    def _per_point(self, values, name: str) -> np.ndarray:
        """Values of the cells for every point."""
        values = np.asarray(values)
        if len(values) != self._n_cells:
            raise ValueError(f"{name} has {len(values)} entries for {self._n_cells} cells")
        return values[self.cells]

    # ---------------------------------------------------------------- derived tissues and quantities
    def mirrored(self, plane: Plane | None = None) -> "Tissue3D":
        """
        Tissue completed by its mirror image, for example a whole brain from one hemisphere.

        Parameters
        ----------
        plane : Plane, optional
            Mirror. Cells on the side of its normal are replaced by the image of the others (default: x = 0, keeping the smaller x).

        Returns
        -------
        Tissue3D
        """
        plane = Plane.across("x", 0.0) if plane is None else plane
        kept = np.flatnonzero(self.in_tissue & (plane.distance(self.points) <= 0))
        original = self.points[kept]
        image = original - 2 * plane.distance(original)[:, None] * np.array(plane.normal)
        tissue = type(self)(np.concatenate([original, image]), self.cell_radius, self.volume.voxel_size, self.volume.smoothness, self.volume.margin)
        tissue.cells, tissue._n_cells = np.tile(self.cells[kept], 2), self._n_cells
        return tissue

    def slab_offsets(self, n_slabs: int, gap: float, axis: int | str = "z") -> np.ndarray:
        """
        Offsets for :meth:`render` that pull the tissue apart into slabs of equal thickness.

        Parameters
        ----------
        n_slabs : int
            Number of slabs.
        gap : float
            Space between two slabs.
        axis : {"x", "y", "z"} or int
            Axis along which the tissue is divided.

        Returns
        -------
        (n_points, 3) array
        """
        axis = axis_index(axis)
        position, offsets = self.points[:, axis], np.zeros_like(self.points)
        edges = np.linspace(position[self.in_tissue].min(), position[self.in_tissue].max(), n_slabs + 1)
        offsets[:, axis] = gap * (np.searchsorted(edges[1:-1], position, side="right") - (n_slabs - 1) / 2)
        return offsets

    def field(self, weights=None, smoothness: float = 2.0) -> np.ndarray:
        """
        Density of the cells on the grid of :attr:`volume`.

        Parameters
        ----------
        weights : (n_cells,) array, optional
            Weight of every cell; a bool array selects cells (default: 1). Cells with NaN are left out.
        smoothness : float
            Standard deviation of the blur in voxels.

        Returns
        -------
        array
            Weight per voxel. Read it at any place with ``tissue.volume.sample(field, points)``.
        """
        return self._density(np.ones(len(self.points)) if weights is None else self._per_point(np.asarray(weights, float), "weights"), smoothness)

    def _density(self, weights: np.ndarray, smoothness: float) -> np.ndarray:
        """Blurred sum of the weights of the points, without those that are NaN."""
        known = np.isfinite(weights)
        return gaussian_filter(self.volume.splat(self.points[known], weights[known]), smoothness)

    def smooth(self, values, smoothness: float = 2.0, where=None) -> np.ndarray:
        """
        Local mean of a value around every cell.

        Parameters
        ----------
        values : (n_cells,) array
            NaN is ignored.
        smoothness : float
            Standard deviation of the neighbourhood in voxels.
        where : (n_cells,) bool array, optional
            Cells that are averaged, for example those of one type (default: all).

        Returns
        -------
        (n_cells,) array
            NaN where no averaged cell is near, and for cells that are not shown.
        """
        values = self._per_point(np.asarray(values, float), "values")
        if where is not None:
            values = np.where(self._per_point(where, "where"), values, np.nan)
        total, count = self._density(values, smoothness), self._density(np.where(np.isfinite(values), 1.0, np.nan), smoothness)
        near = self.volume.sample(count, self.points)
        mean = np.divide(self.volume.sample(total, self.points), near, out=np.full(len(near), np.nan), where=near > 1e-4)
        result = np.full(self._n_cells, np.nan)
        result[self.cells] = mean
        return result

    def surface(self, weights, color: str | None = None, enclose: float = 0.9, smoothness: float = 1.5, closing: int = 0, min_size: int = 50,
                solid: bool = False, opacity: float = 0.12) -> Surface:
        """
        Closed surface around the places where some cells are dense, for :meth:`render`.

        Parameters
        ----------
        weights : (n_cells,) array
            Cells to enclose (bool), or non-negative weights such as the expression of a gene. Cells with NaN are left out.
        color : str, optional
            Colour (default: the accent of the theme).
        enclose : float
            Share of the weight inside the surface; the densest places come first.
        smoothness : float
            Blur of the density in voxels.
        closing : int
            Close gaps of up to twice this many voxels, and fill cavities such as the inside of a ventricle.
        min_size : int
            Smaller parts, in voxels, are left out.
        solid, opacity : see :class:`Surface`

        Returns
        -------
        Surface
            The surface follows the density of the cells; it is not the measured border of an anatomical structure.
        """
        weights = np.where(self.in_tissue, self._per_point(np.asarray(weights, float), "weights"), np.nan)
        if (weights < 0).any() or not (weights > 0).any():
            raise ValueError("weights must not be negative, and some must be positive")
        if not 0 < enclose <= 1:
            raise ValueError("enclose must lie between 0 and 1")
        density = self._density(weights, smoothness)
        used = np.flatnonzero(weights > 0)
        level = self.volume.sample(density, self.points[used])
        order = np.argsort(-level)
        share = np.cumsum(weights[used][order])
        inside = density >= level[order][np.searchsorted(share, enclose * share[-1] * (1 - 1e-9))]
        if closing:
            pad = closing + 1
            inside = binary_fill_holes(binary_closing(np.pad(inside, pad), iterations=closing))[(slice(pad, -pad),) * 3]
        parts, _ = label(inside, np.ones((3, 3, 3)))
        size = np.bincount(parts.ravel())
        size[0] = 0
        inside = size[parts] >= min_size
        if not inside.any():
            raise ValueError(f"no part has {min_size} voxels; use a smaller min_size or a larger enclose")
        distance = gaussian_filter(distance_transform_edt(inside) - distance_transform_edt(~inside), 1.0) * self.volume.voxel_size
        return Surface(distance.astype(np.float32), get_theme().accent if color is None else color, solid, opacity)

    # ---------------------------------------------------------------- pictures
    def camera(self, view=LATERAL, width: int = 1600, perspective: float = 0.12, planes: Sequence[Plane] = (), offsets=None) -> Camera:
        """
        Camera of a picture, for example to find the pixels of a place with :meth:`Camera.project`.

        Parameters
        ----------
        view : (float, float, float)
            Direction from the tissue to the viewer.
        width : int
            Width of the picture in pixels.
        perspective : float
            Size of the tissue relative to the distance of the viewer; 0 is a parallel projection.
        planes : sequence of Plane
            Planes that must fit into the picture as well.
        offsets : (n_points, 3) array, optional
            See :meth:`slab_offsets`.

        Returns
        -------
        Camera
        """
        points = (self.points if offsets is None else self.points + offsets)[self.in_tissue]
        points = points[::max(len(points) // 100_000, 1)]
        corners = []
        for plane in planes:
            across, frame = np.stack(plane.axes), self._plane_frame(plane)
            corners.append(plane.point + np.array([[x, y] for x in frame[:, 0] for y in frame[:, 1]]) @ across)
        return Camera(np.concatenate([points, points + self._border, points - self._border, *corners]), view, width, perspective)

    def turntable_camera(self, view=LATERAL, width: int = 1600, perspective: float = 0.12) -> Camera:
        """Camera that shows the whole tissue from every direction about the vertical axis, see :meth:`Camera.turned`."""
        points = self.points[self.in_tissue]
        low, high = points.min(0), points.max(0)
        centre = (low + high) / 2
        radius = np.linalg.norm((points - centre)[:, [0, 2]], axis=1).max() + self._border
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        circle = np.c_[centre[0] + radius * np.cos(angles), np.zeros(72), centre[2] + radius * np.sin(angles)]
        lowest, highest = [0, low[1] - self._border, 0], [0, high[1] + self._border, 0]
        return Camera(np.concatenate([circle + lowest, circle + highest]), view, width, perspective)

    def _plane_frame(self, plane: Plane) -> np.ndarray:
        """Lowest and highest coordinates (2, 2) of the drawn part of a plane."""
        points = self.points[self.in_tissue]
        near = np.abs(plane.distance(points)) < 2 * self.volume.voxel_size
        position = plane.coordinates(points[near] if near.any() else points)
        low, high = position.min(0), position.max(0)
        border = 0.08 * (high - low).max() + self._border
        return np.array([low - border, high + border])

    def render(self, colors, opacity=0.8, radius=None, view=LATERAL, width: int = 1600, cut: Plane | Sequence[Plane] | None = None,
               show_planes: bool = True, muted: float = 0.75, surfaces: Sequence[Surface] = (), offsets=None, hull: bool = True, shading: float = 0.5,
               grain: float = 0.13, perspective: float = 0.12, camera: Camera | None = None, background: str | None = None, supersampling: int = 2,
               n_jobs: int | None = None) -> Image.Image:
        """
        Picture of all cells as translucent discs, composited in the order of their depth.

        Parameters
        ----------
        colors : (n_cells, 3) array or colour
            sRGB values in 0..1.
        opacity : (n_cells,) array or float
            Around 0.02 many cells add up to a haze; close to 1 only the surface is seen.
        radius : (n_cells,) array or float, optional
            In the unit of the positions (default: ``cell_radius``).
        view : (float, float, float)
            Direction from the tissue to the viewer.
        width : int
            In pixels; the height follows from the tissue.
        cut : Plane or sequence of Plane, optional
            Remove the tissue in front of the plane, or the corner in front of all planes.
        show_planes : bool
            Draw the planes of ``cut``.
        muted : float
            Paleness of the cells that are not at the cut, 0..1.
        surfaces : sequence of Surface
            See :meth:`surface`. ``cut`` does not change them.
        offsets : (n_points, 3) array, optional
            See :meth:`slab_offsets`. The hull is left out. Cannot be combined with ``cut`` or ``surfaces``.
        hull : bool
            Draw the glass hull of the uncut tissue.
        shading : float
            Darkness of tissue that the light does not reach, 0..1.
        grain : float
            Random difference in brightness between cells.
        perspective : float
            See :meth:`camera`.
        camera : Camera, optional
            Replaces ``view``, ``width`` and ``perspective``.
        background : str, optional
            Colour of the background (default: transparent).
        supersampling : int
            Pixels that are averaged along each axis.
        n_jobs : int, optional
            Threads (default: all available CPUs).

        Returns
        -------
        PIL.Image.Image
            RGBA, or RGB with a ``background``.
        """
        planes = as_planes(cut)
        if offsets is not None:
            if planes or surfaces:
                raise ValueError("offsets cannot be combined with cut or surfaces")
            if np.shape(offsets) != self.points.shape:
                raise ValueError(f"offsets must have shape {self.points.shape}")
            hull = False
        color, alpha, size = self._style(colors, opacity, radius)
        camera = camera or self.camera(view, width, perspective, planes if show_planes else (), offsets)
        shared = self._view(camera, planes, hull, n_jobs)
        at_cut = np.zeros(len(self.points), bool)
        if planes:
            behind = np.linalg.norm([np.maximum(-plane.distance(self.points), 0) for plane in planes], axis=0)
            at_cut = behind <= CUT_DEPTH * self.volume.voxel_size
            alpha = np.where(removed_depth(self.points, planes) > 0, 0.0, alpha)
            color = np.where(at_cut[:, None], color, (1 - muted) * color + muted * to_linear(to_rgb(MUTED)))
        drawn = np.flatnonzero(alpha > 0)
        color = color[drawn] * self._brightness(drawn, at_cut, shared.light, shading, grain)[:, None]
        points = self.points[drawn] if offsets is None else self.points[drawn] + offsets[drawn]
        image = composite_cells(camera, points, color, alpha[drawn], size[drawn], supersampling, n_jobs)
        fronts, backs = [], []
        for surface in surfaces:
            front, back = surface.layers(camera, self.volume, n_jobs)
            fronts.append(front)
            backs += [] if back is None else [back]
        if planes and show_planes:
            tissue = Hull(camera, self.volume, cut=planes, n_jobs=n_jobs)
            front, back = plane_layers(camera, planes, [self._plane_frame(plane) for plane in planes], tissue, self.volume.voxel_size,
                                       to_linear(to_rgb(PLANE)), to_linear(to_rgb(PLANE_LINE)))
            fronts.append(front)
            backs.append(back)
        if hull:
            fronts.append(shared.glass[0])                                              # type: ignore[index]
            backs.append(shared.glass[1])                                               # type: ignore[index]
        for front in fronts:
            image = over(front, image)
        for back in backs:
            image = over(image, back)
        return _finished(image, background)

    def render_section(self, plane: Plane, colors, opacity=0.8, radius=None, thickness: float | None = None, soft: bool = False,
                       width: int = 1600, hull: bool = False, camera: Camera | None = None, background: str | None = None,
                       supersampling: int = 2, n_jobs: int | None = None) -> Image.Image:
        """
        Flat picture of the cells near a plane: a virtual section in any direction.

        Parameters
        ----------
        plane : Plane
            The section, seen from the side of its normal. :attr:`Plane.axes` are the directions to the right and upwards.
        colors, opacity, radius : see :meth:`render`
            Style of the cells.
        thickness : float, optional
            Default: :attr:`section_thickness`.
        soft : bool
            Let the cells fade out with their distance from the plane.
        width : int
            In pixels.
        hull : bool
            Draw the glass hull of the whole tissue around the section.
        camera : Camera, optional
            Replaces ``width`` (default: :meth:`section_camera`).
        background, supersampling, n_jobs : see :meth:`render`

        Returns
        -------
        PIL.Image.Image
            RGBA, or RGB with a ``background``.
        """
        thickness = self.section_thickness if thickness is None else thickness
        color, alpha, size = self._style(colors, opacity, radius)
        distance = np.abs(plane.distance(self.points))
        if soft:
            alpha = alpha * np.where(distance < 1.3 * thickness, np.exp(-2 * (distance / thickness) ** 2), 0.0)
        else:
            alpha = np.where(distance <= thickness / 2, alpha, 0.0)
        drawn = np.flatnonzero(alpha > 0)
        if not len(drawn):
            raise ValueError("the plane does not meet the tissue")
        camera = camera or self.section_camera(plane, width, None if hull else thickness)
        image = composite_cells(camera, self.points[drawn], color[drawn], alpha[drawn], size[drawn], supersampling, n_jobs)
        if hull:
            front, back = self._view(camera, (), True, n_jobs).glass                    # type: ignore[misc]
            image = over(front, over(image, back))
        return _finished(image, background)

    def section_camera(self, plane: Plane, width: int = 1600, thickness: float | None = None) -> Camera:
        """
        Parallel projection along the normal of a plane.

        It fits a section of the given ``thickness``, or the whole tissue. ``pixel_size`` of the camera is in the unit of the positions.
        """
        if thickness is None:
            return self.camera(plane.normal, width, perspective=0.0)
        near = self.in_tissue & (np.abs(plane.distance(self.points)) <= thickness / 2)
        if not near.any():
            raise ValueError("the plane does not meet the tissue")
        return Camera(self.points[near], plane.normal, width, perspective=0.0)

    def _style(self, colors, opacity, radius) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linear colour, opacity and radius of every point; debris is transparent."""
        n = len(self.points)
        color = np.array(to_rgb(colors)) if isinstance(colors, str) else np.asarray(colors, float)
        color = np.broadcast_to(color, (n, 3)) if color.ndim == 1 else self._per_point(color, "colors")
        radius = self.cell_radius if radius is None else radius
        alpha, size = (np.full(n, float(v)) if np.ndim(v) == 0 else self._per_point(np.asarray(v, float), name)
                       for v, name in ((opacity, "opacity"), (radius, "radius")))
        return to_linear(color), alpha * self.in_tissue, size

    def _view(self, camera: Camera, planes: tuple[Plane, ...], hull: bool, n_jobs: int | None) -> _View:
        """Light and glass for a camera and a cut; the last ones are kept."""
        key = camera.key, planes
        if self._last_view is None or self._last_view[0] != key:
            direction = LIGHT[0] * camera.right + LIGHT[1] * camera.up + LIGHT[2] * camera.view
            self._last_view = key, _View(self.volume.brightness(direction, ABSORPTION, darkest=0.0, cut=planes))
        shared = self._last_view[1]
        if hull and shared.glass is None:
            surface, color = Hull(camera, self.volume, n_jobs=n_jobs), to_linear(to_rgb(GLASS))
            shared.glass = surface.layer(0, color, **FRONT_GLASS), surface.layer(1, color, **BACK_GLASS)
        return shared

    def _brightness(self, drawn: np.ndarray, at_cut: np.ndarray, light: np.ndarray, shading: float, grain: float) -> np.ndarray:
        """Light that reaches the points ``drawn``, times their grain. Points at the cut are fully lit."""
        brightness = np.ones(len(drawn))
        if shading > 0:
            shaded = ~at_cut[drawn]
            brightness[shaded] = 1 - shading * (1 - self.volume.sample(light, self.points[drawn[shaded]]))
        # drawn for all points, so that a point has the same grain in every picture
        return brightness * (1 + grain * np.random.default_rng(1).uniform(-1, 1, len(self.points))[drawn])


def as_planes(cut: Plane | Sequence[Plane] | None) -> tuple[Plane, ...]:
    return () if cut is None else (cut,) if isinstance(cut, Plane) else tuple(cut)


def _finished(layer: np.ndarray, background: str | None) -> Image.Image:
    return Image.fromarray(transparent_image(layer) if background is None else opaque_image(layer, to_linear(to_rgb(background))))
