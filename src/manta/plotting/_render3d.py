"""Renderer of cells in three dimensions: translucent discs composited in depth order, light dimmed by the tissue, glass surfaces and planes.

Colours are linear RGB inside the renderer. World axes are x, y (up) and z; all lengths are in the units of the coordinates.
"""
from __future__ import annotations

import copy
import os

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter, label, map_coordinates


MAX_FRAGMENTS = 5_000_000                                   # pixels of cells composited at once by one thread
SMALLEST_RADIUS = 0.9                                       # in pixels; smaller cells keep this size and become more transparent


def to_linear(color) -> np.ndarray:
    """Linear RGB of sRGB values in 0..1."""
    color = np.asarray(color, float)
    return np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)


def to_srgb(color) -> np.ndarray:
    """sRGB values in 0..1 of linear RGB."""
    color = np.clip(color, 0, 1)
    return np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)


def _in_threads(task: Callable, items: Iterable, n_jobs: int | None) -> None:
    """Call ``task`` for every item, with ``n_jobs`` threads (default: all CPUs that this process may use)."""
    with ThreadPoolExecutor(n_jobs or os.process_cpu_count() or 1) as pool:
        list(pool.map(task, items))


def _unit(vector) -> np.ndarray:
    """``vector`` with length 1."""
    vector = np.asarray(vector, float)
    length = np.linalg.norm(vector)
    if not length > 0:
        raise ValueError("a direction must not be zero")
    return vector / length


def _image_axes(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors to the right and upwards for a viewer in the direction ``view``: y points up, or, seen along y, the first section."""
    vertical = np.array([0.0, 1.0, 0.0]) if abs(view[1]) < 0.999 else np.array([0.0, 0.0, -np.sign(view[1])])
    right = _unit(np.cross(vertical, view))
    return right, np.cross(view, right)


# ---------------------------------------------------------------- planes
@dataclass(frozen=True)
class Plane:
    """
    Plane through the tissue. A cut removes the side to which ``normal`` points.

    Parameters
    ----------
    normal : (float, float, float)
        Direction perpendicular to the plane; its length does not matter.
    point : (float, float, float)
        Any point of the plane.

    Examples
    --------
    >>> Plane.across("z", 2500.0)                     # parallel to the sections
    >>> Plane.tilted(45, point=(0, 600, 7000))        # halfway between a horizontal cut and a section
    """
    normal: tuple[float, float, float]
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        for name, vector in (("normal", _unit(self.normal)), ("point", np.asarray(self.point, float))):
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"{name} must be three finite numbers")
            object.__setattr__(self, name, tuple(float(v) for v in vector))

    @classmethod
    def across(cls, axis: int | str, position: float, toward: int = 1) -> "Plane":
        """
        Plane perpendicular to an axis.

        Parameters
        ----------
        axis : {"x", "y", "z"} or int
            Axis that the plane cuts; z is the cutting axis of the stack.
        position : float
            Position on the axis.
        toward : {1, -1}
            Side that a cut removes: the larger (1) or the smaller positions (-1).
        """
        axis = axis_index(axis)
        direction = np.eye(3)[axis]
        return cls(tuple(np.sign(toward) * direction), tuple(position * direction))

    @classmethod
    def tilted(cls, angle: float, point=(0.0, 0.0, 0.0)) -> "Plane":
        """
        Plane turned about the x axis, from horizontal (0 degrees) to parallel to the sections (90 degrees).

        Parameters
        ----------
        angle : float
            Angle in degrees.
        point : (float, float, float)
            Point through which all these planes pass.
        """
        radians = np.deg2rad(angle)
        return cls((0.0, np.cos(radians), np.sin(radians)), point)

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors in the plane, to the right and upwards for a viewer on the side of ``normal``."""
        return _image_axes(np.array(self.normal))

    def distance(self, points) -> np.ndarray:
        """Signed distance of (..., 3) points, positive on the side of ``normal``."""
        return (np.asarray(points, float) - self.point) @ np.array(self.normal)

    def coordinates(self, points) -> np.ndarray:
        """Positions (..., 2) in the plane along :attr:`axes`, relative to ``point``."""
        return (np.asarray(points, float) - self.point) @ np.stack(self.axes, 1)


def axis_index(axis: int | str) -> int:
    """Index of an axis given as "x", "y", "z" or 0, 1, 2."""
    index = "xyz".find(axis) if isinstance(axis, str) and len(axis) == 1 else axis
    if index not in (0, 1, 2):
        raise ValueError(f"axis must be 'x', 'y' or 'z', not {axis!r}")
    return int(index)


def removed_depth(points, planes: Sequence[Plane]) -> np.ndarray:
    """Distance of points to the border of the removed corner, positive for removed points: those in front of all planes."""
    return np.min([plane.distance(points) for plane in planes], axis=0)


# ---------------------------------------------------------------- camera
class Camera:
    """
    Camera with a weak perspective that fits given points into an image.

    Parameters
    ----------
    points : (n_points, 3) array
        Points that must be visible.
    view : (3,) array
        Direction from the tissue to the viewer.
    width : int
        Width of the image in pixels; the height follows from the points.
    perspective : float
        Size of the tissue relative to the distance of the viewer; 0 is a parallel projection.
    margin : float
        Empty border as a fraction of the width.

    Attributes
    ----------
    right, up, view : (3,) arrays
        Unit vectors of the image axes and towards the viewer.
    height : int
        Height of the image in pixels.
    pixel_size : float
        Size of a pixel in the plane through the centre of the tissue.
    """

    def __init__(self, points, view, width: int, perspective: float = 0.12, margin: float = 0.03):
        points = np.asarray(points, float)
        self.view = _unit(view)
        self.right, self.up = _image_axes(self.view)
        lower, upper = points.min(0), points.max(0)
        self.centre = (lower + upper) / 2
        self.reach = float(np.linalg.norm(upper - lower))
        self.distance = self.reach / perspective if perspective > 0 else np.inf
        self.width = int(width)
        self._middle, self.pixel_size, self.height = np.zeros(2), 1.0, 0
        x, y, _ = self._image_plane(points)
        self._middle = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
        self.pixel_size = max(float(np.ptp(x)), 1e-9) / (self.width * (1 - 2 * margin))
        self.height = max(int(np.ceil(np.ptp(y) / self.pixel_size + 2 * margin * self.width)), 1)

    @property
    def key(self) -> tuple:
        """Values that are equal for two cameras which give the same picture."""
        return (*self.view, *self.centre, *self._middle, self.distance, self.pixel_size, self.width, self.height)

    def turned(self, view) -> "Camera":
        """Camera with the same size, scale and centre that looks from another direction, for a series of pictures."""
        camera = copy.copy(self)
        camera.view = _unit(view)
        camera.right, camera.up = _image_axes(camera.view)
        return camera

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Origin and direction (height, width, 3) of the ray through every pixel: ``origin + near * direction``."""
        y, x = np.mgrid[:self.height, :self.width] + 0.5
        origin = self.unproject(x, y, 0.0)
        return origin, (self.unproject(x, y, self.reach) - origin) / self.reach

    def _image_plane(self, points):
        """Positions in the image plane, in units of the coordinates, and the distance towards the viewer."""
        relative = np.asarray(points, float) - self.centre
        near = relative @ self.view
        factor = 1.0 if np.isinf(self.distance) else self.distance / (self.distance - near)
        return (relative @ self.right) * factor, (relative @ self.up) * factor, near

    def project(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Pixel positions of points.

        Parameters
        ----------
        points : (n_points, 3) array

        Returns
        -------
        x, y, near : (n_points,) arrays
            Column and row in pixels (row 0 at the top), and the position towards the viewer.
        """
        x, y, near = self._image_plane(np.atleast_2d(points))
        return (x - self._middle[0]) / self.pixel_size + self.width / 2, self.height / 2 - (y - self._middle[1]) / self.pixel_size, near

    def unproject(self, x, y, near) -> np.ndarray:
        """Points that appear at the given pixel positions, at the given positions towards the viewer."""
        factor = 1.0 if np.isinf(self.distance) else (self.distance - near) / self.distance
        across = ((x - self.width / 2) * self.pixel_size + self._middle[0]) * factor
        upwards = ((self.height / 2 - y) * self.pixel_size + self._middle[1]) * factor
        towards = np.broadcast_to(near, across.shape)
        return self.centre + across[..., None] * self.right + upwards[..., None] * self.up + towards[..., None] * self.view


# ---------------------------------------------------------------- cells
def _stable_order(keys: np.ndarray) -> np.ndarray:
    """Indices that sort non-negative 32-bit integers and keep the order of equal ones; two radix passes."""
    order = np.argsort((keys & 0xFFFF).astype(np.uint16), kind="stable")
    return order[np.argsort((keys[order] >> 16).astype(np.uint16), kind="stable")]


def _composite_rows(x, y, colors, opacity, radius, first, last, width):
    """
    Composite the rows ``first`` to ``last`` (exclusive). The points are sorted from front to back.

    Returns the pixels that are covered, their colour times opacity, and their opacity.
    """
    left, right = np.maximum(np.ceil(x - radius - 0.5), 0).astype(np.int64), np.minimum(np.floor(x + radius - 0.5), width - 1).astype(np.int64)
    top, bottom = np.maximum(np.ceil(y - radius - 0.5), first).astype(np.int64), np.minimum(np.floor(y + radius - 0.5), last - 1).astype(np.int64)
    columns = np.maximum(right - left + 1, 0)
    counts = columns * np.maximum(bottom - top + 1, 0)
    point = np.repeat(np.arange(len(x)), counts)
    if not len(point):
        return np.zeros(0, np.int64), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    within = np.arange(len(point)) - np.repeat(np.cumsum(counts) - counts, counts)
    column, row = left[point] + within % columns[point], top[point] + within // columns[point]
    distance = ((column + 0.5 - x[point]) ** 2 + (row + 0.5 - y[point]) ** 2) / radius[point] ** 2
    inside = distance < 1
    point, pixel = point[inside], ((row - first) * width + column)[inside]
    alpha = np.minimum(opacity[point] * np.minimum(1.0, 2.2 * (1 - distance[inside])), 0.999)      # flat core with a soft rim
    order = _stable_order(pixel)
    point, pixel, alpha = point[order], pixel[order], alpha[order].astype(float)
    starts = np.flatnonzero(np.r_[True, pixel[1:] != pixel[:-1]]) if len(pixel) else np.zeros(0, np.int64)
    if not len(starts):
        return np.zeros(0, np.int64), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    passed = np.log1p(-alpha)
    before = np.cumsum(passed) - passed                                                             # log transmittance in front of every fragment
    before -= np.repeat(before[starts], np.diff(np.r_[starts, len(pixel)]))
    weight = np.exp(before) * alpha
    color = np.stack([np.add.reduceat(weight * colors[point, channel], starts) for channel in range(3)], 1)
    return pixel[starts] + first * width, color.astype(np.float32), np.add.reduceat(weight, starts).astype(np.float32)


def composite_cells(camera: Camera, points, colors, opacity, radius, supersampling: int = 2, n_jobs: int | None = None) -> np.ndarray:
    """
    Image of translucent discs, each one in front of those that are farther away.

    Parameters
    ----------
    camera : Camera
    points : (n_cells, 3) array
    colors : (n_cells, 3) array
        Linear RGB.
    opacity, radius : (n_cells,) arrays
    supersampling : int
        Pixels per image pixel along each axis that are averaged.
    n_jobs : int, optional
        Threads (default: all available CPUs). The image does not depend on it.

    Returns
    -------
    (height, width, 4) array
        Linear colour times opacity, and opacity.
    """
    height, width = camera.height * supersampling, camera.width * supersampling
    image = np.zeros((height * width, 4), np.float32)
    x, y, near = camera.project(points)
    scale = supersampling / camera.pixel_size
    if not np.isinf(camera.distance):
        scale = scale * camera.distance / (camera.distance - near)
    x, y, radius, opacity = x * supersampling, y * supersampling, radius * scale, np.asarray(opacity, float)
    small = radius < SMALLEST_RADIUS
    opacity = np.where(small, opacity * (radius / SMALLEST_RADIUS) ** 2, opacity)
    radius = np.maximum(radius, SMALLEST_RADIUS)
    shown = np.flatnonzero((opacity > 0) & (x > -radius) & (x < width + radius) & (y > -radius) & (y < height + radius))
    if len(shown):
        order = shown[np.argsort(-near[shown], kind="stable")]
        x, y, colors, opacity, radius = x[order], y[order], np.asarray(colors, np.float32)[order], opacity[order], radius[order]
        load = np.bincount(np.clip(y, 0, height - 1).astype(np.int64), (2 * radius + 1) ** 2, height)
        block = np.floor((np.cumsum(load) - load) / MAX_FRAGMENTS).astype(np.int64)
        edges = np.r_[np.flatnonzero(np.r_[True, block[1:] != block[:-1]]), height]

        def rows(k):
            first, last = edges[k], edges[k + 1]
            index = np.flatnonzero((y + radius > first) & (y - radius < last))
            pixel, color, alpha = _composite_rows(x[index], y[index], colors[index], opacity[index], radius[index], first, last, width)
            image[pixel, :3], image[pixel, 3] = color, alpha

        _in_threads(rows, range(len(edges) - 1), n_jobs)
    return image.reshape(camera.height, supersampling, camera.width, supersampling, 4).mean((1, 3))


# ---------------------------------------------------------------- tissue volume
class Grid:
    """
    Regular grid of voxels.

    Parameters
    ----------
    lower : (3,) array
        Corner of the first voxel.
    voxel_size : float
        Side of a voxel.
    shape : (int, int, int)
        Number of voxels along every axis.
    """

    def __init__(self, lower, voxel_size: float, shape):
        self.lower, self.voxel_size, self.shape = np.asarray(lower, float), float(voxel_size), tuple(int(n) for n in shape)

    def splat(self, points, weights=None) -> np.ndarray:
        """Number of points in every voxel, or the sum of their weights; points outside the grid are left out."""
        index = np.floor((np.asarray(points, float) - self.lower) / self.voxel_size).astype(np.int64)
        inside = ((index >= 0) & (index < self.shape)).all(1)
        flat = np.ravel_multi_index(tuple(index[inside].T), self.shape)
        total = np.bincount(flat, None if weights is None else np.asarray(weights, float)[inside], int(np.prod(self.shape)))
        return total.reshape(self.shape).astype(np.float32)

    def sample(self, field, points) -> np.ndarray:
        """Values of a field on the grid at given points, by linear interpolation."""
        position = (np.asarray(points, float) - self.lower) / self.voxel_size - 0.5
        return map_coordinates(field, position.reshape(-1, 3).T, order=1, mode="nearest").reshape(position.shape[:-1])


class Volume(Grid):
    """
    Cell density on a grid, and the closed surface around the tissue.

    Parameters
    ----------
    points : (n_cells, 3) array
        Positions of the cells.
    voxel_size : float, optional
        Side of a voxel (default: 1/280 of the largest extent).
    smoothness : float
        Blur of the hull in voxels.
    margin : float
        Distance between the tissue and the hull in voxels.

    Attributes
    ----------
    density : array
        Cell density; 1 is typical of the tissue.
    hull : array
        Distance to the hull, positive inside.
    in_tissue : (n_cells,) bool array
        False for cells that lie apart from the tissue.
    """

    CLOSING = 12                                            # voxels; gaps and dents that the hull bridges
    THRESHOLD = 0.16                                        # density at the edge of the tissue

    def __init__(self, points, voxel_size: float | None = None, smoothness: float = 3.0, margin: float = 2.0):
        points = np.asarray(points, float)
        lower, upper = np.percentile(points, 0.01, axis=0), np.percentile(points, 99.99, axis=0)
        self.smoothness, self.margin = smoothness, margin
        voxel_size = float((upper - lower).max() / 280 if voxel_size is None else voxel_size)
        if not voxel_size > 0:
            raise ValueError("voxel_size must be positive")
        border = (margin + 3 * smoothness + 3) * voxel_size
        super().__init__(lower - border, voxel_size, np.ceil((upper - lower + 2 * border) / voxel_size))
        density = gaussian_filter(self.splat(points), 1.2)
        self.density = density / np.median(density[density > 0.05 * np.percentile(density[density > 0], 99)])
        parts, _ = label(self.density > self.THRESHOLD)
        tissue = parts == np.argmax(np.bincount(parts.ravel())[1:]) + 1
        self.in_tissue = self.sample(gaussian_filter(tissue.astype(np.float32), 1.0), points) > 0.08
        pad = self.CLOSING + 2
        closed = binary_fill_holes(binary_closing(np.pad(tissue, pad), iterations=self.CLOSING)[(slice(pad, -pad),) * 3])
        distance = distance_transform_edt(closed) - distance_transform_edt(~closed)
        self.hull = ((gaussian_filter(distance, smoothness) + margin) * self.voxel_size).astype(np.float32)

    def brightness(self, light, absorption: float, darkest: float, cut: Sequence[Plane] = ()) -> np.ndarray:
        """
        Brightness of every voxel for light that is absorbed on its way through the tissue.

        Parameters
        ----------
        light : (3,) array
            Direction towards the light.
        absorption : float
            Optical depth of tissue as deep as the largest extent of the grid.
        darkest : float
            Brightness where no light arrives.
        cut : sequence of Plane
            Planes in front of which the tissue has been removed.

        Returns
        -------
        array
            Values from ``darkest`` to 1 on the grid.
        """
        depth, direction, step = self.density, _unit(light), 1.0
        grid = np.indices(self.shape, dtype=np.float32)
        if cut:
            centres = self.lower + (np.moveaxis(grid, 0, -1) + 0.5) * self.voxel_size
            depth = np.where(removed_depth(centres, cut) > 0, np.float32(0), depth)
        while step < max(self.shape):                                                   # every pass doubles the length of the path
            shifted = [grid[axis] + np.float32(step * direction[axis]) for axis in range(3)]
            depth = depth + map_coordinates(depth, shifted, order=1, mode="constant", output=np.float32)
            step *= 2
        return darkest + (1 - darkest) * np.exp(-gaussian_filter(depth, 1.0) * absorption / max(self.shape))


class Hull:
    """
    First and last layer of a closed surface seen by a camera.

    Parameters
    ----------
    camera : Camera
    grid : Grid
        Grid of ``distance``.
    distance : array, optional
        Distance to the surface, positive inside (default: ``grid.hull``, the surface of the tissue).
    cut : sequence of Plane
        Planes in front of which the inside has been removed.
    n_jobs : int, optional
        Threads (default: all available CPUs).

    Attributes
    ----------
    coverage : (height, width) array
        Share of every pixel that the surface covers.
    depth : (height, width) array
        Position of the front layer towards the viewer; NaN beside the surface.
    normals : (2, height, width, 3) array
        Outward normals of the front (0) and the back layer (1). They ignore ``cut``.
    """

    ROWS = 16                                               # traced at once by one thread
    SMALLEST_STEP = 0.25                                    # in voxels

    def __init__(self, camera: Camera, grid: Grid, distance: np.ndarray | None = None, cut: Sequence[Plane] = (), n_jobs: int | None = None):
        distance = grid.hull if distance is None else distance                          # type: ignore[attr-defined]
        smooth = gaussian_filter(distance, 1.0)
        gradient = [np.gradient(smooth, axis=axis).astype(np.float32) for axis in range(3)]
        self.camera = camera
        self.coverage = np.zeros((camera.height, camera.width), np.float32)
        self.depth = np.full((camera.height, camera.width), np.nan)
        self.normals = np.zeros((2, camera.height, camera.width, 3), np.float32)
        limit = 0.55 * camera.reach + 4 * grid.voxel_size

        def inside(points):
            value = grid.sample(distance, points)
            return np.minimum(value, -removed_depth(points, cut)) if cut else value

        def trace(first):
            y, x = np.mgrid[first:min(first + self.ROWS, camera.height), :camera.width] + 0.5
            shape, x, y = x.shape, x.ravel(), y.ravel()
            rows = slice(first, first + shape[0])
            for side, direction in enumerate((-1.0, 1.0)):                          # from the front away from the viewer, and from the back
                near, best, peak = np.full(len(x), -direction * limit), np.zeros(len(x)), np.full(len(x), -np.inf)
                active = np.arange(len(x))
                while len(active):                                                  # the surface is never nearer than the value of the field
                    value = inside(camera.unproject(x[active], y[active], near[active]))
                    higher = value > peak[active]
                    best[active[higher]], peak[active[higher]] = near[active[higher]], value[higher]
                    near[active] += direction * np.maximum(-0.98 * value, self.SMALLEST_STEP * grid.voxel_size)
                    active = active[(value < 0) & (direction * near[active] < limit)]
                point = camera.unproject(x, y, best)
                normal = -np.stack([grid.sample(g, point) for g in gradient], -1)
                normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
                self.normals[side, rows] = normal.reshape(*shape, 3)
                if side == 0:                                                       # soft edge, one pixel wide
                    self.coverage[rows] = np.clip(1 + peak / camera.pixel_size, 0, 1).reshape(shape)
                    self.depth[rows] = np.where(peak >= 0, best, np.nan).reshape(shape)

        _in_threads(trace, range(0, camera.height, self.ROWS), n_jobs)

    def layer(self, side: int, color, face: float, rim: float, power: float, gloss: float = 0.0) -> np.ndarray:
        """
        Picture of one layer of the hull as glass.

        Parameters
        ----------
        side : int
            Front (0) or back layer (1).
        color : (3,) array
            Linear RGB.
        face, rim : float
            Opacity where the surface faces the viewer, and what is added to it at the edges.
        power : float
            Narrowness of the edges.
        gloss : float
            Strength of the reflection.

        Returns
        -------
        (height, width, 4) array
            Linear colour times opacity, and opacity.
        """
        camera, normals = self.camera, self.normals[side]
        facing = np.clip(np.abs(normals @ camera.view.astype(np.float32)), 0, 1)
        alpha = np.clip(face + rim * (1 - facing) ** power, 0, 1) * self.coverage
        light = _unit(-0.4 * camera.right + 0.8 * camera.up + 0.5 * camera.view)
        shade = 0.82 + 0.18 * np.clip(normals @ light.astype(np.float32), 0, 1)
        shine = gloss * np.clip(normals @ _unit(light + camera.view).astype(np.float32), 0, 1) ** 40
        return np.dstack([(np.asarray(color, np.float32) * shade[..., None] + shine[..., None]) * alpha[..., None], alpha])


    def solid(self, color, far_color) -> np.ndarray:
        """
        Picture of the front layer as an opaque body.

        Parameters
        ----------
        color, far_color : (3,) arrays
            Linear RGB of the parts nearest to and farthest from the viewer.

        Returns
        -------
        (height, width, 4) array
            Linear colour times opacity, and opacity.
        """
        camera, normals = self.camera, self.normals[0]
        depth = np.where(np.isnan(self.depth), 0.0, self.depth)
        nearness = np.clip(0.5 + depth / (0.8 * camera.reach), 0, 1)[..., None]
        light = _unit(-0.45 * camera.right + 0.75 * camera.up + 0.6 * camera.view)
        shade = 0.4 + 0.6 * np.clip(normals @ light.astype(np.float32), 0, 1)
        shine = 0.2 * np.clip(normals @ _unit(light + camera.view).astype(np.float32), 0, 1) ** 30
        body = (np.asarray(far_color) * (1 - nearness) + np.asarray(color) * nearness) * shade[..., None] + shine[..., None]
        return np.dstack([body * self.coverage[..., None], self.coverage]).astype(np.float32)


# ---------------------------------------------------------------- planes in a picture
def plane_layers(camera: Camera, planes: Sequence[Plane], frames: Sequence[np.ndarray], tissue: Hull, voxel_size: float, color,
                 line_color) -> tuple[np.ndarray, np.ndarray]:
    """
    Translucent planes around the tissue that they cut.

    Parameters
    ----------
    camera : Camera
    planes : sequence of Plane
    frames : sequence of (2, 2) arrays
        Lowest and highest :meth:`Plane.coordinates` of every plane that are drawn.
    tissue : Hull
        Surface of the cut tissue; it hides what lies behind it.
    voxel_size : float
        Precision of ``tissue.depth``.
    color, line_color : (3,) arrays
        Linear RGB of the planes, and of the lines where they meet the surface of the tissue.

    Returns
    -------
    front, back : (height, width, 4) arrays
        Parts in front of and behind the tissue, as colour times opacity, and opacity.
    """
    origin, direction = camera.rays()
    covered = ~np.isnan(tissue.depth)
    layers, lines = [], np.zeros((camera.height, camera.width))
    for plane, frame in zip(planes, frames):
        slope = direction @ np.array(plane.normal)
        near = -plane.distance(origin) / np.where(np.abs(slope) < 1e-9, 1e-9, slope)
        points = origin + near[..., None] * direction
        position = plane.coordinates(points)
        border = np.minimum(position - frame[0], frame[1] - position).min(-1) / camera.pixel_size        # in pixels, positive inside
        inside, edge = np.clip(border + 0.5, 0, 1), np.clip(2.2 - np.abs(border - 2), 0, 1) * (border > -1)
        gap = np.where(covered, near - np.nan_to_num(tissue.depth), np.inf)
        others = [other for other in planes if other is not plane]
        at_corner = removed_depth(points, others) >= 0 if others else np.ones(gap.shape, bool)
        face = at_corner & (np.abs(gap) < 0.5 * voxel_size)                             # the cut itself; the plane is not drawn on it
        layers.append((near, gap > 0, np.where(face, 0.0, np.maximum(0.18 * inside, 0.8 * edge))))
        # lines around the cut face, and, beside the corner, where the plane passes through the surface of the tissue
        slope_of_gap = np.hypot(*np.gradient(np.clip(gap, -100 * voxel_size, 100 * voxel_size)))
        crossing = np.clip(2 - np.abs(gap) / np.maximum(slope_of_gap, 1e-9), 0, 1) * (np.abs(gap) < 10 * voxel_size) * ~at_corner
        outline = np.clip(1 - np.abs(gaussian_filter(face.astype(float), 1.0) - 0.5) * 2.6, 0, 1)
        lines = np.maximum(lines, np.maximum(crossing, outline) * inside * covered)

    def paint(rgb, alpha):
        return np.dstack([np.asarray(rgb) * alpha[..., None], alpha])

    front = back = np.zeros((camera.height, camera.width, 4))
    order = np.argsort([layer[0] for layer in layers], axis=0)                          # per pixel, the farthest plane first
    for rank in range(len(layers)):
        for k, (_, in_front, alpha) in enumerate(layers):
            alpha = np.where(order[rank] == k, alpha, 0.0)
            front, back = over(paint(color, alpha * in_front), front), over(paint(color, alpha * ~in_front), back)
    return over(paint(line_color, 0.85 * lines), front), back


# ---------------------------------------------------------------- finished pictures
def over(front: np.ndarray, back: np.ndarray) -> np.ndarray:
    """Layer in front of another one; both hold colour times opacity, and opacity."""
    return front + (1 - front[..., 3:]) * back


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)


def transparent_image(layer: np.ndarray) -> np.ndarray:
    """(height, width, 4) uint8 image that looks on white as the layer does."""
    alpha = np.clip(layer[..., 3:], 0, 1)
    on_white = to_srgb(layer[..., :3] + (1 - alpha))
    color = np.where(alpha > 1e-4, (on_white - (1 - alpha)) / np.maximum(alpha, 1e-4), 1.0)
    return _to_uint8(np.dstack([color, alpha]))


def opaque_image(layer: np.ndarray, background) -> np.ndarray:
    """(height, width, 3) uint8 image of the layer in front of a ``background`` in linear RGB."""
    return _to_uint8(to_srgb(layer[..., :3] + (1 - layer[..., 3:]) * np.asarray(background)))
