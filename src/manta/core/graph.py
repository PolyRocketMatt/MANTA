"""Spatial neighbourhood graphs and random-walk diffusion."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..config import DomainConfig


def knn_graph(
    coords: np.ndarray,
    n_neighbours: int = DomainConfig.n_neighbours,
    edge_alpha: float = 3.0
) -> sp.csr_matrix:
    """
    Symmetric k-nearest-neighbour graph without long edges.

    Two cells are connected if one of them is among the ``n_neighbours`` nearest neighbours of the other and their distance does
    not exceed ``edge_alpha`` times the median nearest-neighbour distance.

    Parameters
    ----------
    coords : (n_cells, n_dimensions) array
        Cell positions.
    n_neighbours : int
        Number of neighbours.
    edge_alpha : float
        Longest edge, in median nearest-neighbour distances.

    Returns
    -------
    (n_cells, n_cells) sparse matrix
        Adjacency matrix with entries 0 and 1.
    """
    coords = np.asarray(coords, float)
    n_cells = len(coords)
    n_neighbours = int(min(n_neighbours, n_cells))

    tree = cKDTree(coords)
    distances, neighbours = tree.query(coords, n_neighbours + 1)       # the nearest one is the cell itself
    distances, neighbours = distances[:, 1:], neighbours[:, 1:]

    median_distance = np.median(distances[:, 0])
    keep = distances <= edge_alpha * max(median_distance, 1e-12)

    rows = np.repeat(np.arange(n_cells), n_neighbours)[keep.ravel()]
    columns = neighbours.ravel()[keep.ravel()]

    adjacency = sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n_cells, n_cells))
    adjacency = ((adjacency + adjacency.T) > 0).astype(float)
    return adjacency.tocsr()


def random_walk(adjacency: sp.csr_matrix) -> sp.csr_matrix:
    """
    Transition matrix of the random walk on a graph.

    Parameters
    ----------
    adjacency : (n_cells, n_cells) sparse matrix
        Adjacency matrix. Cells without neighbours get an edge to themselves.

    Returns
    -------
    (n_cells, n_cells) sparse matrix
        Adjacency matrix with every row divided by its sum.
    """
    degree = np.asarray(adjacency.sum(1)).ravel()
    isolated = degree == 0
    if isolated.any():
        adjacency = adjacency + sp.diags(isolated.astype(float))
        degree = np.asarray(adjacency.sum(1)).ravel()

    inverse_degree = sp.diags(1.0 / degree)
    return sp.csr_matrix(inverse_degree @ adjacency)


def diffuse(
    transition: sp.csr_matrix,
    features: np.ndarray,
    steps: int
) -> list[np.ndarray]:
    """
    Features after 0, 1, ..., ``steps`` steps of a random walk.

    Parameters
    ----------
    transition : (n_cells, n_cells) sparse matrix
        Transition matrix, see :func:`random_walk`.
    features : (n_cells, n_features) array
        Features of the cells.
    steps : int
        Number of steps.

    Returns
    -------
    list of (n_cells, n_features) array
        The ``steps + 1`` feature matrices, starting with the features themselves.
    """
    diffused = [np.asarray(features, float)]
    for _ in range(steps):
        diffused.append(transition @ diffused[-1])
    return diffused


def median_spacing(coords: np.ndarray) -> float:
    """
    Median distance of the cells to their nearest neighbour.

    Parameters
    ----------
    coords : (n_cells, n_dimensions) array
        Cell positions.

    Returns
    -------
    float
        Spacing in coordinate units.
    """
    distances, _ = cKDTree(coords).query(coords, 2)
    return float(np.median(distances[:, 1]))
