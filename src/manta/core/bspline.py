"""Uniform cubic B-spline free-form deformation (FFD) lattice.

A displacement field on the plane is written as

    d(x) = sum_p beta_p(x) theta_p,     beta_p(x) = B3((x1 - cp1) / h) * B3((x2 - c_p2) / h),

with control points c_p on a regular lattice of spacing h and coefficients theta_p in R^2.
Each point is influenced by 4 x 4 = 16 control points, s.t. the design matrix remains sparse.

The lattice index p = i * ny + j enumerates control point (i, j) at origin + h * (i, j).
"""
import numpy as np
import scipy.sparse as sp


def _cubic_weights(f: np.ndarray):
    """Cubic B-spline weights for the 4 control points i-1, i, i+1, i+2 at fractional offset f."""
    f2, f3 = f * f, f * f * f
    w0 = (1 - f) ** 3 / 6.0
    w1 = (3 * f3 - 6 * f2 + 4) / 6.0
    w2 = (-3 * f3 + 3 * f2 + 3 * f + 1) / 6.0
    w3 = f3 / 6.0
    return np.stack([w0, w1, w2, w3], axis=-1)


def _cubic_weights_deriv(f: np.ndarray):
    """Derivatives d/df of the cubic B-spline weights."""
    f2 = f * f
    d0 = -0.5 * (1 - f) ** 2
    d1 = 1.5 * f2 - 2 * f
    d2 = -1.5 * f2 + f + 0.5
    d3 = 0.5 * f2
    return np.stack([d0, d1, d2, d3], axis=-1)


def cubic_bspline(t: np.ndarray) -> np.ndarray:
    """Centred cubic B-spline B3(t), support [-2, 2]."""
    a = np.abs(np.asarray(t, float))
    out = np.zeros_like(a)
    m1 = a < 1
    m2 = (a >= 1) & (a < 2)
    out[m1] = 2.0 / 3.0 - a[m1] ** 2 + 0.5 * a[m1] ** 3
    out[m2] = (2 - a[m2]) ** 3 / 6.0
    return out


class Lattice:
    """Regular lattice of cubic B-spline control points covering a 2D box."""

    def __init__(
        self,
        origin: np.ndarray, 
        spacing: float, 
        shape
    ) -> None:
        self.origin = np.asarray(origin, float).reshape(2)
        self.h = spacing
        self.shape = (int(shape[0]), int(shape[1]))
        self.P = self.shape[0] * self.shape[1]

    @classmethod
    def from_bounds(cls, lo, hi, spacing: float) -> "Lattice":
        """
        Lattice whose B-spline support covers the box [lo, hi] (one node of margin on the low side,
        two on the high side, as required by the 4-point cubic stencil).
        """
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        origin = lo - spacing
        n = np.ceil((hi - origin) / spacing).astype(int) + 3
        return cls(origin, spacing, n)

    def copy(self) -> "Lattice":
        return Lattice(self.origin.copy(), self.h, self.shape)

    @property
    def nodes(self) -> np.ndarray:
        ii, jj = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        return self.origin + self.h * np.stack([ii.ravel(), jj.ravel()], 1)

    @property
    def bounds(self):
        """Box in which every point has a complete 4 x 4 stencil."""
        lo = self.origin + self.h
        hi = self.origin + self.h * (np.array(self.shape) - 3)
        return lo, hi

    def _locate(self, points):
        t = (np.asarray(points, float) - self.origin) / self.h
        upper = np.array(self.shape, float) - 3.0 - 1e-9
        t = np.clip(t, 1.0, upper)
        i = np.floor(t).astype(int)
        f = t - i
        return i, f

    def basis(self, points, derivative: int | None = None) -> sp.csr_matrix:
        """
        Sparse (N, P) matrix with entries beta_p(x_n).

        derivative=None gives the basis itself, derivative=0 / 1 the partial derivative of the basis
        with respect to x1 / x2 (in physical units).
        """
        points = np.atleast_2d(points)
        n = len(points)
        i, f = self._locate(points)
        wx = _cubic_weights(f[:, 0])
        wy = _cubic_weights(f[:, 1])
        if derivative == 0:
            wx = _cubic_weights_deriv(f[:, 0]) / self.h
        elif derivative == 1:
            wy = _cubic_weights_deriv(f[:, 1]) / self.h
        rows = np.repeat(np.arange(n), 16)
        a = np.arange(4)
        ix = (i[:, 0, None] - 1 + a[None, :])  # (n, 4)
        iy = (i[:, 1, None] - 1 + a[None, :])
        cols = (ix[:, :, None] * self.shape[1] + iy[:, None, :]).reshape(n, 16)
        vals = (wx[:, :, None] * wy[:, None, :]).reshape(n, 16)
        return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n, self.P))

    def basis_cols_vals(self, points):
        """Column indices (N, 16) and values (N, 16) of the non-zero basis entries of every point."""
        points = np.atleast_2d(points)
        n = len(points)
        i, f = self._locate(points)
        wx = _cubic_weights(f[:, 0])
        wy = _cubic_weights(f[:, 1])
        a = np.arange(4)
        ix = (i[:, 0, None] - 1 + a[None, :])
        iy = (i[:, 1, None] - 1 + a[None, :])
        cols = (ix[:, :, None] * self.shape[1] + iy[:, None, :]).reshape(n, 16)
        vals = (wx[:, :, None] * wy[:, None, :]).reshape(n, 16)
        return cols, vals

    def pointwise_variance(self, points, Sigma) -> np.ndarray:
        """Var[d_c(x)] = b(x)^T Sigma b(x) for every point (one displacement component)."""
        cols, vals = self.basis_cols_vals(points)
        out = np.empty(len(cols))
        for s in range(0, len(cols), 20000):
            c, v = cols[s:s + 20000], vals[s:s + 20000]
            S = Sigma[c[:, :, None], c[:, None, :]]
            out[s:s + 20000] = np.einsum('na,nab,nb->n', v, S, v)
        return out

    def displacement(self, points, theta) -> np.ndarray:
        """Displacement d(x) = B(x) theta, theta of shape (P, 2)."""
        return self.basis(points) @ np.asarray(theta).reshape(self.P, 2)

    def transform(self, points, theta) -> np.ndarray:
        return np.asarray(points, float) + self.displacement(points, theta)

    def jacobian_det(self, points, theta) -> np.ndarray:
        """Determinant of the Jacobian of x -> x + d(x)."""
        theta = np.asarray(theta).reshape(self.P, 2)
        g0 = self.basis(points, derivative=0) @ theta  # d d / d x1  (N, 2)
        g1 = self.basis(points, derivative=1) @ theta  # d d / d x2
        return (1 + g0[:, 0]) * (1 + g1[:, 1]) - g1[:, 0] * g0[:, 1]

    def bending_stencils(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """
        Rows D_e such that sum_e (D_e theta_c)^2 approximates the thin-plate bending energy
        int (d11^2 + 2 d12^2 + d22^2) dA of one displacement component.

        Second differences of coefficients approximate h^2 * second derivatives; the energy element
        is h^2, so every row is divided by h. Returns the stencil matrix and the stencil centres.
        """
        nx, ny = self.shape
        idx = np.arange(self.P).reshape(nx, ny)
        rows, cols, vals, centres = [], [], [], []
        r = 0
        s = 1.0 / self.h
        # d^2/dx1^2
        for i in range(1, nx - 1):
            for j in range(ny):
                rows += [r, r, r]
                cols += [idx[i - 1, j], idx[i, j], idx[i + 1, j]]
                vals += [s, -2 * s, s]
                centres.append((i, j))
                r += 1
        # d^2/dx2^2
        for i in range(nx):
            for j in range(1, ny - 1):
                rows += [r, r, r]
                cols += [idx[i, j - 1], idx[i, j], idx[i, j + 1]]
                vals += [s, -2 * s, s]
                centres.append((i, j))
                r += 1
        # mixed derivative, weight sqrt(2) so that it counts twice
        c = np.sqrt(2.0) * s
        for i in range(nx - 1):
            for j in range(ny - 1):
                rows += [r] * 4
                cols += [idx[i, j], idx[i + 1, j], idx[i, j + 1], idx[i + 1, j + 1]]
                vals += [c, -c, -c, c]
                centres.append((i + 0.5, j + 0.5))
                r += 1
        D = sp.csr_matrix((vals, (rows, cols)), shape=(r, self.P))
        centres = self.origin + self.h * np.asarray(centres, float)
        return D, centres

    def membrane_stencils(self) -> sp.csr_matrix:
        """First differences (membrane energy), divided by 1 (energy element h^2 / h^2)."""
        nx, ny = self.shape
        idx = np.arange(self.P).reshape(nx, ny)
        a = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel()])
        b = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel()])
        r = np.arange(len(a))
        return sp.csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[r, r], np.r_[a, b])),
                             shape=(len(a), self.P))

    def refined(self) -> "Lattice":
        """Lattice with half the spacing and the same origin (2n - 1 nodes per axis)."""
        return Lattice(self.origin.copy(), self.h / 2.0, (2 * self.shape[0] - 1, 2 * self.shape[1] - 1))

    @staticmethod
    def _subdivide_1d(c: np.ndarray, axis: int) -> np.ndarray:
        """
        Exact knot insertion for a uniform cubic B-spline (Lane-Riesenfeld masks).

        Fine coefficient 2p   = (c_{p-1} + 6 c_p + c_{p+1}) / 8
        Fine coefficient 2p+1 = (c_p + c_{p+1}) / 2
        The missing neighbours at the two ends are linearly extrapolated.
        """
        c = np.moveaxis(c, axis, 0)
        n = c.shape[0]
        ext = np.concatenate([2 * c[:1] - c[1:2], c, 2 * c[-1:] - c[-2:-1]], axis=0)  # n + 2
        out = np.empty((2 * n - 1,) + c.shape[1:])
        out[0::2] = (ext[0:n] + 6 * ext[1:n + 1] + ext[2:n + 2]) / 8.0
        out[1::2] = (c[:-1] + c[1:]) / 2.0
        return np.moveaxis(out, 0, axis)

    def refine_theta(self, theta) -> tuple["Lattice", np.ndarray]:
        """Return the refined lattice and coefficients representing the same displacement field."""
        theta = np.asarray(theta).reshape(self.shape[0], self.shape[1], 2)
        t = self._subdivide_1d(theta, 0)
        t = self._subdivide_1d(t, 1)
        fine = self.refined()
        return fine, t.reshape(fine.P, 2)