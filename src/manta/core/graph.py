"""Spatial neighbourhood graphs and random-walk diffusion."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.spatial import cKDTree  # type: ignore[import-not-found]

from ..config import DomainConfig


def knn_graph(
    coords: np.ndarray,
    k: int = DomainConfig.k_graph,
    edge_alpha: float = 3.0
) -> sp.csr_matrix:
    """
    Symmetric k-NN adjacency with long edges removed.

    An edge (i, j) is kept when j is among the k nearest neighbours of i or vice versa,
    and its length does not exceed edge_alpha times the median nearest-neighbour distance. 
    """
    coords = np.asarray(coords, float)
    n = len(coords)
    k = int(min(k, n))

    tree = cKDTree(coords)
    d, idx = tree.query(coords, k + 1)  # include self
    d, idx = d[:, 1:], idx[:, 1:]

    med = np.median(d[:, 0])
    keep = d <= edge_alpha * max(med, 1e-12)

    rows = np.repeat(np.arange(n), k)[keep.ravel()]
    cols = idx.ravel()[keep.ravel()]

    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(float)
    return A.tocsr()


def random_walk(A: sp.csr_matrix) -> sp.csr_matrix:
    """Row-stochastic transition matrix P = D^{-1} A. Isolated nodes get a self-loop."""
    deg = np.asarray(A.sum(1)).ravel()
    iso = deg == 0
    if iso.any():
        A = A + sp.diags(iso.astype(float))
        deg = np.asarray(A.sum(1)).ravel()

    D_inv = sp.diags(1.0 / deg)
    P = D_inv @ A
    return sp.csr_matrix(P)


def diffuse(
    P: sp.csr_matrix,
    F: np.ndarray,
    steps: int
) -> list[np.ndarray]:
    """[F, P F, P^2 F, ..., P^steps F]"""
    out = [np.asarray(F, float)]
    for _ in range(steps):
        out.append(P @ out[-1])
    return out


def median_spacing(coords: np.ndarray) -> float:
    d, _ = cKDTree(coords).query(coords, 2)
    return float(np.median(d[:, 1]))