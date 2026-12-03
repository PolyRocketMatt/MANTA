"""
Particle-mesh evaluation of Gaussian kernel sums.

For weights w_i at points x_i, the kernel sum F(y) = sum_i w_i G_sigma(y - x_i) with
G_sigma(u) = exp(-|u|^2 / (2 sigma^2)) / (2 pi sigma^2) is approximated in three steps:

1. splat:  bilinear deposit of the weights onto a regular mesh of pixel size h (mass per pixel);
2. blur:   separable Gaussian filter of the mass image;
3. sample: bilinear interpolation of (blurred mass / h^2) at the query points y.

Bilinear splatting and bilinear sampling each convolve with a tent kernel of per-axis variance
h^2 / 6, so the mesh blur uses sigma_blur^2 = sigma^2 - h^2 / 3 to keep the total variance at sigma^2.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


class Mesh:
    """Regular mesh with pixel size ``h``, lower corner ``origin`` and ``shape`` (nx, ny)."""

    def __init__(self, origin, h: float, shape):
        self.origin = np.asarray(origin, float).reshape(2)
        self.h = float(h)
        self.shape = (int(shape[0]), int(shape[1]))

    @classmethod
    def covering(cls, points_list, h: float, pad: float) -> "Mesh":
        """Mesh covering all point sets with a margin ``pad``."""
        points = np.concatenate([np.atleast_2d(p) for p in points_list], 0)
        lower = points.min(0) - pad
        upper = points.max(0) + pad
        shape = np.ceil((upper - lower) / h).astype(int) + 2
        return cls(lower, h, shape)

    @staticmethod
    def size_for(points_list, h: float, pad: float) -> tuple[int, int]:
        """Shape of the mesh :meth:`covering` would create."""
        points = np.concatenate([np.atleast_2d(p) for p in points_list], 0)
        extent = points.max(0) - points.min(0) + 2 * pad
        shape = np.ceil(extent / h).astype(int) + 2
        return int(shape[0]), int(shape[1])

    @property
    def n_pixels(self) -> int:
        return self.shape[0] * self.shape[1]

    def corners(self, points) -> list:
        """The four (flat pixel index, bilinear weight) pairs of every point."""
        position = (np.asarray(points, float) - self.origin) / self.h
        position = np.clip(position, 0.0, np.array(self.shape, float) - 1.000001)
        cell = np.floor(position).astype(int)
        fraction = position - cell
        corners = []
        for di in (0, 1):
            for dj in (0, 1):
                index = (cell[:, 0] + di) * self.shape[1] + (cell[:, 1] + dj)
                weight = (fraction[:, 0] if di else 1 - fraction[:, 0]) * (fraction[:, 1] if dj else 1 - fraction[:, 1])
                corners.append((index, weight))
        return corners

    def _corners(self, points):
        """Backwards-compatible (indices, weights) lists."""
        corners = self.corners(points)
        return [index for index, _ in corners], [weight for _, weight in corners]

    def splat(self, points, values, corners: list | None = None) -> np.ndarray:
        """Deposit values (N, C) at points onto the mesh -> array (nx, ny, C) of mass per pixel."""
        values = np.asarray(values, float)
        if values.ndim == 1:
            values = values[:, None]
        corners = corners if corners is not None else self.corners(points)
        n_channels = values.shape[1]
        channel_offsets = np.arange(n_channels)
        image = np.zeros(self.n_pixels * n_channels)
        for index, weight in corners:
            flat_index = (index[:, None] * n_channels + channel_offsets).ravel()
            image += np.bincount(flat_index, weights=(weight[:, None] * values).ravel(),
                                 minlength=self.n_pixels * n_channels)
        return image.reshape(self.shape[0], self.shape[1], n_channels)

    def blur(self, image: np.ndarray, sigma: float) -> np.ndarray:
        """Gaussian blur with physical width sigma (variance-corrected for bilinear splat + sample), all channels."""
        corrected_variance = sigma ** 2 - self.h ** 2 / 3.0
        sigma_pixels = np.sqrt(max(corrected_variance, 1e-12)) / self.h
        blurred = gaussian_filter1d(image, sigma_pixels, axis=0, mode="constant", truncate=4.0)
        return gaussian_filter1d(blurred, sigma_pixels, axis=1, mode="constant", truncate=4.0)

    def sample(self, image: np.ndarray, points, corners: list | None = None) -> np.ndarray:
        """Bilinear interpolation of an image (nx, ny, C) at points -> (N, C)."""
        corners = corners if corners is not None else self.corners(points)
        flat = image.reshape(-1, image.shape[2])
        samples = np.zeros((len(corners[0][0]), image.shape[2]))
        for index, weight in corners:
            samples += weight[:, None] * flat[index]
        return samples

    def kernel_sum(self, source_points, weights, query_points, sigma: float) -> np.ndarray:
        """F(y) = sum_i w_i G_sigma(y - x_i) for all query points, shape (N_q, C)."""
        image = self.blur(self.splat(source_points, weights), sigma)
        return self.sample(image, query_points) / self.h ** 2


def direct_kernel_sum(source_points, weights, query_points, sigma: float) -> np.ndarray:
    """Exact O(N M) reference implementation of the Gaussian kernel sum (testing only)."""
    squared_distance = ((query_points[:, None, :] - source_points[None, :, :]) ** 2).sum(-1)
    kernel = np.exp(-squared_distance / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    weights = np.asarray(weights, float)
    if weights.ndim == 1:
        weights = weights[:, None]
    return kernel @ weights