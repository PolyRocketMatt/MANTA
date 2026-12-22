"""
Particle-mesh evaluation of Gaussian kernel sums.

For weights w_i at points x_i, the kernel sum F(y) = sum_i w_i G_sigma(y - x_i) with
G_sigma(u) = exp(-|u|^2 / (2 sigma^2)) / (2 pi sigma^2) is approximated in three steps:

1. splat:  bilinear deposit of the weights onto a regular mesh of pixel size h (mass per pixel);
2. blur:   separable Gaussian filter of the mass image;
3. sample: bilinear interpolation of (blurred mass / h^2) at the query points y.

Bilinear splatting and bilinear sampling each convolve with a tent kernel of per-axis variance
h^2 / 6, so the mesh blur uses sigma_blur^2 = sigma^2 - h^2 / 3 to keep the total variance at sigma^2.
In the code, h is ``pixel_size``.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


class Mesh:
    """
    Regular mesh of square pixels.

    Parameters
    ----------
    origin : (2,) array
        Position of pixel (0, 0), the lower corner.
    pixel_size : float
        Side of a pixel.
    shape : tuple of int
        Number of pixels (nx, ny) along x and y.
    """

    def __init__(self, origin, pixel_size: float, shape):
        self.origin = np.asarray(origin, float).reshape(2)
        self.pixel_size = float(pixel_size)
        self.shape = (int(shape[0]), int(shape[1]))

    @classmethod
    def covering(cls, points_list, pixel_size: float, pad: float) -> "Mesh":
        """
        Mesh that covers several sets of points.

        Parameters
        ----------
        points_list : list of (n, 2) array
            Sets of points.
        pixel_size : float
            Side of a pixel.
        pad : float
            Margin around the points, in coordinate units.

        Returns
        -------
        Mesh
        """
        points = np.concatenate([np.atleast_2d(points) for points in points_list], 0)
        lower = points.min(0) - pad
        upper = points.max(0) + pad
        shape = np.ceil((upper - lower) / pixel_size).astype(int) + 2
        return cls(lower, pixel_size, shape)

    @property
    def n_pixels(self) -> int:
        """Total number of pixels."""
        return self.shape[0] * self.shape[1]

    def corners(self, points) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        The four pixels around every point and their bilinear weights.

        Parameters
        ----------
        points : (n, 2) array
            Positions; those outside the mesh are moved to its border.

        Returns
        -------
        list of (index, weight)
            One entry per corner: flat pixel indices (n,) and weights (n,).
        """
        position = (np.asarray(points, float) - self.origin) / self.pixel_size
        position = np.clip(position, 0.0, np.array(self.shape, float) - 1.000001)
        cell = np.floor(position).astype(int)
        fraction = position - cell
        corners = []
        for step_x in (0, 1):
            for step_y in (0, 1):
                index = (cell[:, 0] + step_x) * self.shape[1] + (cell[:, 1] + step_y)
                weight = ((fraction[:, 0] if step_x else 1 - fraction[:, 0])
                          * (fraction[:, 1] if step_y else 1 - fraction[:, 1]))
                corners.append((index, weight))
        return corners

    def splat(self, points, values, corners: list | None = None) -> np.ndarray:
        """
        Deposit values at points onto the mesh.

        Parameters
        ----------
        points : (n, 2) array
            Positions of the values.
        values : (n,) or (n, n_channels) array
            Mass of every point in every channel.
        corners : list, optional
            Result of :meth:`corners` for the same points, to avoid computing it again.

        Returns
        -------
        (nx, ny, n_channels) array
            Mass per pixel.
        """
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
        """
        Gaussian blur of every channel, corrected for the width added by splatting and sampling.

        Parameters
        ----------
        image : (nx, ny, n_channels) array
            Image on the mesh.
        sigma : float
            Blur width in coordinate units.

        Returns
        -------
        (nx, ny, n_channels) array
        """
        corrected_variance = sigma ** 2 - self.pixel_size ** 2 / 3.0
        sigma_pixels = np.sqrt(max(corrected_variance, 1e-12)) / self.pixel_size
        blurred = gaussian_filter1d(image, sigma_pixels, axis=0, mode="constant", truncate=4.0)
        return gaussian_filter1d(blurred, sigma_pixels, axis=1, mode="constant", truncate=4.0)

    def sample(self, image: np.ndarray, points, corners: list | None = None) -> np.ndarray:
        """
        Bilinear interpolation of an image at points.

        Parameters
        ----------
        image : (nx, ny, n_channels) array
            Image on the mesh.
        points : (n, 2) array
            Positions to interpolate at.
        corners : list, optional
            Result of :meth:`corners` for the same points, to avoid computing it again.

        Returns
        -------
        (n, n_channels) array
        """
        corners = corners if corners is not None else self.corners(points)
        flat_image = image.reshape(-1, image.shape[2])
        samples = np.zeros((len(corners[0][0]), image.shape[2]))
        for index, weight in corners:
            samples += weight[:, None] * flat_image[index]
        return samples

    def kernel_sum(self, source_points, weights, query_points, sigma: float) -> np.ndarray:
        """
        Gaussian kernel sum F(y) = sum_i w_i G_sigma(y - x_i).

        Parameters
        ----------
        source_points : (n, 2) array
            Positions x_i.
        weights : (n,) or (n, n_channels) array
            Weights w_i.
        query_points : (n_query, 2) array
            Positions y.
        sigma : float
            Kernel width in coordinate units.

        Returns
        -------
        (n_query, n_channels) array
        """
        image = self.blur(self.splat(source_points, weights), sigma)
        return self.sample(image, query_points) / self.pixel_size ** 2
