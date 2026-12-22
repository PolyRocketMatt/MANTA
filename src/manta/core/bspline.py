"""Uniform cubic B-spline free-form deformation (FFD) lattice.

A displacement field on the plane is written as

    d(x) = sum_p b_p(x) theta_p,     b_p(x) = B3((x1 - c_p1) / h) * B3((x2 - c_p2) / h),

with control points c_p (``Lattice.nodes``) on a regular lattice of spacing h (``Lattice.spacing``) and coefficients
theta_p in R^2 (``coefficients``). Each point is influenced by 4 x 4 = 16 control points, so the matrix of basis
functions is sparse.

The index p = i * ny + j enumerates control point (i, j) at origin + h * (i, j).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _cubic_weights(offset: np.ndarray) -> np.ndarray:
    """Cubic B-spline weights of the 4 control points i-1, i, i+1, i+2 at a fractional offset from i."""
    offset2, offset3 = offset * offset, offset * offset * offset
    weight_before = (1 - offset) ** 3 / 6.0
    weight_at = (3 * offset3 - 6 * offset2 + 4) / 6.0
    weight_after = (-3 * offset3 + 3 * offset2 + 3 * offset + 1) / 6.0
    weight_last = offset3 / 6.0
    return np.stack([weight_before, weight_at, weight_after, weight_last], axis=-1)


def _cubic_weights_derivative(offset: np.ndarray) -> np.ndarray:
    """Derivatives of the cubic B-spline weights with respect to the offset."""
    offset2 = offset * offset
    slope_before = -0.5 * (1 - offset) ** 2
    slope_at = 1.5 * offset2 - 2 * offset
    slope_after = -1.5 * offset2 + offset + 0.5
    slope_last = 0.5 * offset2
    return np.stack([slope_before, slope_at, slope_after, slope_last], axis=-1)


class Lattice:
    """
    Regular lattice of cubic B-spline control points covering a 2D box.

    Parameters
    ----------
    origin : (2,) array
        Position of control point (0, 0).
    spacing : float
        Distance between neighbouring control points.
    shape : tuple of int
        Number of control points along x and y.

    Attributes
    ----------
    n_control : int
        Total number of control points.
    """

    def __init__(self, origin: np.ndarray, spacing: float, shape) -> None:
        self.origin = np.asarray(origin, float).reshape(2)
        self.spacing = spacing
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_control = self.shape[0] * self.shape[1]

    @classmethod
    def from_bounds(cls, lower, upper, spacing: float) -> "Lattice":
        """
        Lattice that covers a box.

        There is one node of margin on the low side and two on the high side, as the 4-point cubic stencil requires.

        Parameters
        ----------
        lower, upper : (2,) array
            Corners of the box.
        spacing : float
            Distance between neighbouring control points.

        Returns
        -------
        Lattice
        """
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        origin = lower - spacing
        shape = np.ceil((upper - origin) / spacing).astype(int) + 3
        return cls(origin, spacing, shape)

    def copy(self) -> "Lattice":
        """Independent copy of the lattice."""
        return Lattice(self.origin.copy(), self.spacing, self.shape)

    @property
    def nodes(self) -> np.ndarray:
        """Positions of the control points, (n_control, 2)."""
        i, j = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        return self.origin + self.spacing * np.stack([i.ravel(), j.ravel()], 1)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corner of the box in which every point has a complete 4 x 4 stencil."""
        lower = self.origin + self.spacing
        upper = self.origin + self.spacing * (np.array(self.shape) - 3)
        return lower, upper

    def _locate(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Lattice cell of every point and the fractional offset within it; points outside are moved to the border."""
        position = (np.asarray(points, float) - self.origin) / self.spacing
        upper = np.array(self.shape, float) - 3.0 - 1e-9
        position = np.clip(position, 1.0, upper)
        cell = np.floor(position).astype(int)
        offset = position - cell
        return cell, offset

    def _stencil_columns(self, cell: np.ndarray) -> np.ndarray:
        """Indices (n, 16) of the control points that influence a point in the given lattice cells (n, 2)."""
        steps = np.arange(4)
        columns_x = cell[:, 0, None] - 1 + steps[None, :]       # (n, 4)
        columns_y = cell[:, 1, None] - 1 + steps[None, :]
        return (columns_x[:, :, None] * self.shape[1] + columns_y[:, None, :]).reshape(len(cell), 16)

    def basis(self, points, derivative: int | None = None) -> sp.csr_matrix:
        """
        Sparse matrix of the basis functions at the points.

        Parameters
        ----------
        points : (n, 2) array
            Positions at which the basis is evaluated.
        derivative : {None, 0, 1}
            None gives the basis itself, 0 or 1 its partial derivative with respect to x or y, per coordinate unit.

        Returns
        -------
        (n, n_control) sparse matrix
            Entry (i, p) is b_p(x_i), or its derivative.
        """
        points = np.atleast_2d(points)
        n_points = len(points)
        cell, offset = self._locate(points)
        weights_x = _cubic_weights(offset[:, 0])
        weights_y = _cubic_weights(offset[:, 1])
        if derivative == 0:
            weights_x = _cubic_weights_derivative(offset[:, 0]) / self.spacing
        elif derivative == 1:
            weights_y = _cubic_weights_derivative(offset[:, 1]) / self.spacing
        rows = np.repeat(np.arange(n_points), 16)
        columns = self._stencil_columns(cell)
        values = (weights_x[:, :, None] * weights_y[:, None, :]).reshape(n_points, 16)
        return sp.csr_matrix((values.ravel(), (rows, columns.ravel())), shape=(n_points, self.n_control))

    def basis_entries(self, points) -> tuple[np.ndarray, np.ndarray]:
        """
        Non-zero entries of the basis matrix, point by point.

        Parameters
        ----------
        points : (n, 2) array
            Positions at which the basis is evaluated.

        Returns
        -------
        columns : (n, 16) array of int
            Indices of the control points that influence every point.
        values : (n, 16) array
            Values of their basis functions.
        """
        points = np.atleast_2d(points)
        cell, offset = self._locate(points)
        weights_x = _cubic_weights(offset[:, 0])
        weights_y = _cubic_weights(offset[:, 1])
        values = (weights_x[:, :, None] * weights_y[:, None, :]).reshape(len(points), 16)
        return self._stencil_columns(cell), values

    def pointwise_variance(self, points, covariance) -> np.ndarray:
        """
        Variance of one displacement component at the points, b(x)^T Sigma b(x).

        Parameters
        ----------
        points : (n, 2) array
            Positions at which the variance is evaluated.
        covariance : (n_control, n_control) array
            Covariance Sigma of the coefficients of this component.

        Returns
        -------
        (n,) array
            Variance in squared coordinate units.
        """
        columns, values = self.basis_entries(points)
        variance = np.empty(len(columns))
        chunk_size = 20000
        for start in range(0, len(columns), chunk_size):
            chunk_columns, chunk_values = columns[start:start + chunk_size], values[start:start + chunk_size]
            local_covariance = covariance[chunk_columns[:, :, None], chunk_columns[:, None, :]]
            variance[start:start + chunk_size] = np.einsum('na,nab,nb->n', chunk_values, local_covariance, chunk_values)
        return variance

    def displacement(self, points, coefficients) -> np.ndarray:
        """
        Displacement d(x) at the points.

        Parameters
        ----------
        points : (n, 2) array
            Positions at which the field is evaluated.
        coefficients : (n_control, 2) array
            Coefficients of the field.

        Returns
        -------
        (n, 2) array
        """
        return self.basis(points) @ np.asarray(coefficients).reshape(self.n_control, 2)

    def transform(self, points, coefficients) -> np.ndarray:
        """
        Displaced points x + d(x).

        Parameters
        ----------
        points : (n, 2) array
            Positions to move.
        coefficients : (n_control, 2) array
            Coefficients of the field.

        Returns
        -------
        (n, 2) array
        """
        return np.asarray(points, float) + self.displacement(points, coefficients)

    def jacobian_det(self, points, coefficients) -> np.ndarray:
        """
        Determinant of the Jacobian of x -> x + d(x) at the points.

        Parameters
        ----------
        points : (n, 2) array
            Positions at which the determinant is evaluated.
        coefficients : (n_control, 2) array
            Coefficients of the field.

        Returns
        -------
        (n,) array
            Local change of area; the map folds where it is not positive.
        """
        coefficients = np.asarray(coefficients).reshape(self.n_control, 2)
        derivative_x = self.basis(points, derivative=0) @ coefficients      # (n, 2): derivative of d with respect to x
        derivative_y = self.basis(points, derivative=1) @ coefficients
        return (1 + derivative_x[:, 0]) * (1 + derivative_y[:, 1]) - derivative_y[:, 0] * derivative_x[:, 1]

    def bending_stencils(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """
        Finite-difference stencils of the thin-plate bending energy.

        Returns
        -------
        stencils : (n_stencils, n_control) sparse matrix
            Rows D_e such that sum_e (D_e theta_c)^2 approximates the bending energy
            int (d11^2 + 2 d12^2 + d22^2) dA of the displacement component with coefficients theta_c.
        centres : (n_stencils, 2) array
            Position of every stencil.

        Notes
        -----
        Second differences of the coefficients approximate h^2 times the second derivatives and the area element is
        h^2, so every row is divided by the spacing h.
        """
        nx, ny = self.shape
        node_index = np.arange(self.n_control).reshape(nx, ny)
        rows, columns, values, centres = [], [], [], []
        n_stencils = 0
        weight = 1.0 / self.spacing
        # Second derivative along x
        for i in range(1, nx - 1):
            for j in range(ny):
                rows += [n_stencils] * 3
                columns += [node_index[i - 1, j], node_index[i, j], node_index[i + 1, j]]
                values += [weight, -2 * weight, weight]
                centres.append((i, j))
                n_stencils += 1
        # Second derivative along y
        for i in range(nx):
            for j in range(1, ny - 1):
                rows += [n_stencils] * 3
                columns += [node_index[i, j - 1], node_index[i, j], node_index[i, j + 1]]
                values += [weight, -2 * weight, weight]
                centres.append((i, j))
                n_stencils += 1
        # Mixed derivative, with weight sqrt(2) so that its square counts twice
        mixed_weight = np.sqrt(2.0) * weight
        for i in range(nx - 1):
            for j in range(ny - 1):
                rows += [n_stencils] * 4
                columns += [node_index[i, j], node_index[i + 1, j], node_index[i, j + 1], node_index[i + 1, j + 1]]
                values += [mixed_weight, -mixed_weight, -mixed_weight, mixed_weight]
                centres.append((i + 0.5, j + 0.5))
                n_stencils += 1
        stencils = sp.csr_matrix((values, (rows, columns)), shape=(n_stencils, self.n_control))
        centres = self.origin + self.spacing * np.asarray(centres, float)
        return stencils, centres

    def refined(self) -> "Lattice":
        """Lattice with half the spacing and the same origin (2n - 1 nodes per axis)."""
        return Lattice(self.origin.copy(), self.spacing / 2.0, (2 * self.shape[0] - 1, 2 * self.shape[1] - 1))

    @staticmethod
    def _subdivide_1d(coefficients: np.ndarray, axis: int) -> np.ndarray:
        """
        Exact knot insertion for a uniform cubic B-spline along one axis (Lane-Riesenfeld masks).

        Fine coefficient 2p   = (c_{p-1} + 6 c_p + c_{p+1}) / 8
        Fine coefficient 2p+1 = (c_p + c_{p+1}) / 2
        The missing neighbours at the two ends are linearly extrapolated.
        """
        coarse = np.moveaxis(coefficients, axis, 0)
        n_nodes = coarse.shape[0]
        extended = np.concatenate([2 * coarse[:1] - coarse[1:2], coarse, 2 * coarse[-1:] - coarse[-2:-1]], axis=0)
        fine = np.empty((2 * n_nodes - 1,) + coarse.shape[1:])
        fine[0::2] = (extended[0:n_nodes] + 6 * extended[1:n_nodes + 1] + extended[2:n_nodes + 2]) / 8.0
        fine[1::2] = (coarse[:-1] + coarse[1:]) / 2.0
        return np.moveaxis(fine, 0, axis)

    def refine_coefficients(self, coefficients) -> tuple["Lattice", np.ndarray]:
        """
        Express a displacement field on the refined lattice, without changing the field.

        Parameters
        ----------
        coefficients : (n_control, 2) array
            Coefficients of the field on this lattice.

        Returns
        -------
        fine_lattice : Lattice
            The lattice returned by :meth:`refined`.
        fine_coefficients : (fine_lattice.n_control, 2) array
            Coefficients of the same field on it.
        """
        coefficients = np.asarray(coefficients).reshape(self.shape[0], self.shape[1], 2)
        fine_coefficients = self._subdivide_1d(coefficients, 0)
        fine_coefficients = self._subdivide_1d(fine_coefficients, 1)
        fine_lattice = self.refined()
        return fine_lattice, fine_coefficients.reshape(fine_lattice.n_control, 2)
