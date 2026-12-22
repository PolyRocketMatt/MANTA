"""Particle-mesh kernel sums and the B-spline lattice."""
import numpy as np

from manta.core.bspline import Lattice
from manta.core.mesh import Mesh


def exact_kernel_sum(source, weights, query, sigma):
    """O(N M) sum of w_i G_sigma(y - x_i)."""
    squared_distance = ((query[:, None] - source[None]) ** 2).sum(-1)
    return np.exp(-squared_distance / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2) @ weights


def test_mesh_kernel_sum_matches_the_exact_sum():
    rng = np.random.default_rng(0)
    source, query, weights = rng.uniform(0, 100, (400, 2)), rng.uniform(0, 100, (300, 2)), rng.uniform(0, 1, (400, 2))
    sigma = 8.0
    mesh = Mesh.covering([source, query], sigma / 4, 4 * sigma)
    exact = exact_kernel_sum(source, weights, query, sigma)
    np.testing.assert_allclose(mesh.kernel_sum(source, weights, query, sigma), exact, atol=0.01 * exact.max())


def test_refinement_preserves_the_field():
    rng = np.random.default_rng(0)
    lattice = Lattice.from_bounds([0, 0], [100, 60], 20.0)
    coefficients, points = rng.normal(size=(lattice.n_control, 2)), rng.uniform([0, 0], [100, 60], (500, 2))
    fine_lattice, fine_coefficients = lattice.refine_coefficients(coefficients)
    assert fine_lattice.spacing == lattice.spacing / 2
    np.testing.assert_allclose(fine_lattice.displacement(points, fine_coefficients),
                               lattice.displacement(points, coefficients), atol=1e-12)


def test_basis_is_a_partition_of_unity_with_correct_derivatives():
    rng, step = np.random.default_rng(0), 1e-4
    lattice = Lattice.from_bounds([0, 0], [100, 60], 20.0)
    points = rng.uniform([1, 1], [99, 59], (200, 2))
    np.testing.assert_allclose(lattice.basis(points).sum(1), 1.0)
    for axis in (0, 1):
        shift = step * np.eye(2)[axis]
        numeric = (lattice.basis(points + shift) - lattice.basis(points - shift)).toarray() / (2 * step)
        np.testing.assert_allclose(lattice.basis(points, derivative=axis).toarray(), numeric, atol=1e-8)
