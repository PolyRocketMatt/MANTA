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
from scipy.ndimage import gaussian_filter


class Mesh:
    def __init__(self, origin, h: float, shape):
        self.origin = np.asarray(origin, float).reshape(2)
        self.h = float(h)
        self.shape = (int(shape[0]), int(shape[1]))

    @classmethod
    def covering(cls, points_list, h: float, pad: float) -> "Mesh":
        pts = np.concatenate([np.atleast_2d(p) for p in points_list], 0)
        lo = pts.min(0) - pad
        hi = pts.max(0) + pad
        shape = np.ceil((hi - lo) / h).astype(int) + 2
        return cls(lo, h, shape)

    @staticmethod
    def size_for(points_list, h: float, pad: float) -> tuple[int, int]:
        pts = np.concatenate([np.atleast_2d(p) for p in points_list], 0)
        ext = pts.max(0) - pts.min(0) + 2 * pad
        s = np.ceil(ext / h).astype(int) + 2
        return int(s[0]), int(s[1])

    def _corners(self, points):
        t = (np.asarray(points, float) - self.origin) / self.h
        t = np.clip(t, 0.0, np.array(self.shape, float) - 1.000001)
        i = np.floor(t).astype(int)
        f = t - i
        idx, wts = [], []
        for di in (0, 1):
            for dj in (0, 1):
                idx.append((i[:, 0] + di) * self.shape[1] + (i[:, 1] + dj))
                wts.append((f[:, 0] if di else 1 - f[:, 0]) * (f[:, 1] if dj else 1 - f[:, 1]))
        return idx, wts

    def splat(self, points, values) -> np.ndarray:
        """Deposit values (N, C) at points onto the mesh -> array (nx, ny, C) of mass per pixel."""
        values = np.asarray(values, float)
        if values.ndim == 1:
            values = values[:, None]
        n_pix = self.shape[0] * self.shape[1]
        out = np.zeros((n_pix, values.shape[1]))
        idx, wts = self._corners(points)
        for ii, ww in zip(idx, wts):
            for c in range(values.shape[1]):
                out[:, c] += np.bincount(ii, weights=ww * values[:, c], minlength=n_pix)
        return out.reshape(self.shape[0], self.shape[1], values.shape[1])

    def blur(self, img: np.ndarray, sigma: float) -> np.ndarray:
        """Gaussian blur with physical width sigma (variance-corrected for bilinear splat+sample)."""
        s2 = sigma ** 2 - self.h ** 2 / 3.0
        s_pix = np.sqrt(max(s2, 1e-12)) / self.h
        out = np.empty_like(img)
        for c in range(img.shape[2]):
            out[:, :, c] = gaussian_filter(img[:, :, c], s_pix, mode="constant", truncate=4.0)
        return out

    def sample(self, img: np.ndarray, points) -> np.ndarray:
        """Bilinear interpolation of an image (nx, ny, C) at points -> (N, C)."""
        flat = img.reshape(-1, img.shape[2])
        idx, wts = self._corners(points)
        out = np.zeros((len(points), img.shape[2]))
        for ii, ww in zip(idx, wts):
            out += ww[:, None] * flat[ii]
        return out

    def kernel_sum(self, src_points, weights, query_points, sigma: float) -> np.ndarray:
        """F(y) = sum_i w_i G_sigma(y - x_i) for all query points (N_q, C)."""
        img = self.blur(self.splat(src_points, weights), sigma)
        return self.sample(img, query_points) / self.h ** 2


def direct_kernel_sum(src_points, weights, query_points, sigma: float) -> np.ndarray:
    """Exact O(N M) reference implementation (testing only)."""
    d2 = ((query_points[:, None, :] - src_points[None, :, :]) ** 2).sum(-1)
    G = np.exp(-d2 / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    w = np.asarray(weights, float)
    if w.ndim == 1:
        w = w[:, None]
    return G @ w
