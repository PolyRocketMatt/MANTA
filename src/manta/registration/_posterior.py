"""Laplace posterior of the pairwise field: observed information (Louis' identity) and design effect."""
import numpy as np
import scipy.sparse as sp

from ..core.bspline import Lattice


def _observed_information(
    source_coords: np.ndarray,
    target_coords: np.ndarray,
    warped_source: np.ndarray,
    lattice: Lattice,
    neighbours: np.ndarray,
    responsibilities: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """
    Observed information of the B-spline coefficients by Louis' identity.

        I_obs = I_complete - sum_j Cov_{q(z_j)}[score_j]
              = I_complete - sum_j E_q[score_j score_j^T] + sum_j E_q[score_j] E_q[score_j]^T

    Parameters
    ----------
    source_coords : (N_A, 2) source positions x_i (the B-spline basis is evaluated here).
    target_coords : (N_B, 2) target positions y_j.
    warped_source : (N_A, 2) warped source positions phi_i.
    lattice : lattice of the posterior.
    neighbours, responsibilities : (N_B, k) candidate source cells of every target cell and their q_ij.
    sigma : kernel width.

    Returns
    -------
    (2P, 2P) symmetric matrix, x-components first.
    """
    n_control = lattice.P
    n_target, k = neighbours.shape
    basis_cols, basis_vals = lattice.basis_cols_vals(source_coords)
    basis = lattice.basis(source_coords)
    sigma2 = sigma ** 2
    residuals = target_coords[:, None, :] - warped_source[neighbours]       # (N_B, k, 2): y_j - phi_i
    flat_neighbours = neighbours.ravel()

    # Complete-data information: B^T diag(n) B / sigma^2 per component
    matched_mass = np.bincount(flat_neighbours, responsibilities.ravel(), len(source_coords))
    complete_information = (basis.T @ sp.diags(matched_mass) @ basis) / sigma2

    # Second moments E_q[score score^T] for the component pairs (x, x), (x, y), (y, y)
    second_moments = {}
    for a in range(2):
        for b in range(a, 2):
            weights = np.bincount(
                flat_neighbours, (responsibilities * residuals[:, :, a] * residuals[:, :, b]).ravel(), len(source_coords)
            )
            second_moments[(a, b)] = (basis.T @ sp.diags(weights) @ basis) / sigma2 ** 2

    # sum_j E_q[score_j] E_q[score_j]^T, accumulated as V^T V in chunks of target cells (memory O(chunk * k * 16))
    expected_score_outer = np.zeros((2 * n_control, 2 * n_control))
    chunk = max(1, 400000 // max(k * 16, 1))
    for start in range(0, n_target, chunk):
        rows = slice(start, min(n_target, start + chunk))
        n_rows = rows.stop - rows.start
        row_index = np.repeat(np.arange(n_rows), k * 16)
        col_index = basis_cols[neighbours[rows]].reshape(-1)
        component_blocks = []
        for a in range(2):
            values = (
                (responsibilities[rows] * residuals[rows, :, a])[:, :, None] * basis_vals[neighbours[rows]]
            ).reshape(-1) / sigma2
            component_blocks.append(sp.csr_matrix((values, (row_index, col_index)), shape=(n_rows, n_control)))
        expected_score = sp.hstack(component_blocks).tocsr()
        expected_score_outer += (expected_score.T @ expected_score).toarray()

    # Assemble the 2 x 2 block matrix and symmetrise
    information = (
        sp.bmat(
            [
                [complete_information - second_moments[(0, 0)], -second_moments[(0, 1)]],
                [-second_moments[(0, 1)].T, complete_information - second_moments[(1, 1)]],
            ]
        )
    ).toarray() + expected_score_outer
    return 0.5 * (information + information.T)


def _design_effect(
    source_coords: np.ndarray,
    warped_source: np.ndarray,
    matched_mass: np.ndarray,
    matched_sum: np.ndarray,
    block_size: float,
) -> float:
    """
    Spatial design effect of the barycentric residuals r_i = m_i / n_i - phi_i.

    Cells are grouped in square blocks of side ``block_size``. Under independence the variance of a block mean is
    the cell variance divided by the block's effective size; the ratio of the observed to this expected variance
    (averaged over blocks and components) is the factor by which spatially correlated residuals inflate the
    information (Kish design effect). Returns max(1, deff).
    """
    keep = matched_mass > 0.2 * matched_mass.mean()
    if keep.sum() < 50:
        return 1.0

    # Barycentric residuals of the well-matched source cells
    weights = matched_mass[keep]
    residuals = matched_sum[keep] / weights[:, None] - warped_source[keep]

    # Block membership, block weights and effective block sizes
    block_index = np.floor((source_coords[keep] - source_coords[keep].min(0)) / block_size).astype(np.int64)
    block_label = np.unique(block_index[:, 0] * 1_000_003 + block_index[:, 1], return_inverse=True)[1]
    block_weight = np.bincount(block_label, weights)
    block_weight_squared = np.bincount(block_label, weights ** 2)
    effective_size = block_weight ** 2 / np.maximum(block_weight_squared, 1e-300)
    usable = effective_size >= 3

    # Observed vs. expected variance of the block means, per component
    ratios = []
    for component in range(2):
        r = residuals[:, component]
        block_mean = np.bincount(block_label, weights * r) / block_weight
        grand_mean = np.sum(weights * r) / weights.sum()
        variance = np.sum(weights * (r - grand_mean) ** 2) / weights.sum()
        ratios.append(np.mean(effective_size[usable] * (block_mean[usable] - grand_mean) ** 2) / max(variance, 1e-300))
    return float(max(1.0, np.mean(ratios)))