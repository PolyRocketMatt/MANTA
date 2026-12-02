from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import logsumexp
from scipy.spatial import cKDTree   # type: ignore[import-not-found]
from sklearn.mixture import GaussianMixture

from .core.graph import diffuse, knn_graph, random_walk
from .data import Slice


def _standardize_blocks(blocks_per_slice: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Standardize every feature block with pooled statistics and give each block unit total variance."""
    n_blocks = len(blocks_per_slice)
    out = [[None] * n_blocks for _ in blocks_per_slice]

    for b in range(n_blocks):
        pooled = np.concatenate([bl[b] for bl in blocks_per_slice], 0)
        mu = pooled.mean(0)
        sd = pooled.std(0) + 1e-8
        w = 1.0 / np.sqrt(pooled.shape[1])
        for s, bl in enumerate(blocks_per_slice):
            out[s][b] = (bl[b] - mu) / sd * w
    return [np.concatenate(np.asarray(o), 1) for o in out]


def potts_mean_field(
    loglik: np.ndarray,
    log_pi: np.ndarray,
    W: sp.csr_matrix,
    beta: float,
    n_iter: int = 5,
    damping: float = 0.5,
    r0: np.ndarray | None = None
) -> np.ndarray:
    """Mean-field posteriors of a hidden Potts modele with Gaussian-mixtures emissisions."""
    a = loglik + log_pi[None, :]
    r = np.exp(a - logsumexp(a, 1, keepdims=True)) if r0 is None else r0.copy()
    for _ in range(n_iter):
        field = beta * (W @ r)
        b = a + field
        r_new = np.exp(b - logsumexp(b, 1, keepdims=True))
        r = damping * r + (1 - damping) * r_new
    return r


class DomainModel:
    """
    Pooled Gaussian-Mixture domains with Potts smoothing and a merge hierarchy.
    """
    def __init__(
        self,
        n_domains: int = 16, 
        levels: tuple[int,...] = (4, 8),
        beta: float = 1.0,
        n_iter: int = 5,
        n_features: int = 20,
        n_diffusion: int = 2,
        k_graph: int = 10,
        max_fit_cells: int = 50_000,
        seed: int = 42
    ) -> None:
        self.K = int(n_domains)
        self.levels = sorted(set([int(l) for l in levels if l < n_domains] + [self.K]))
        self.beta = beta
        self.n_iter = n_iter
        self.n_features = n_features
        self.n_diffusion = n_diffusion
        self.k_graph = k_graph
        self.max_fit_cells = max_fit_cells
        self.seed = seed

    def features(
        self,
        slices: list[Slice],
        embeddings: list[tuple[np.ndarray, np.ndarray]],
        graphs = None
    ) -> list[np.ndarray]:
        blocks = []
        self.graphs = []

        for (s, (pca, nmf)) in zip(slices, embeddings):
            A = graphs[len(blocks)] if graphs is not None else knn_graph(s.coords, self.k_graph)
            self.graphs.append(A)

            P = random_walk(A)
            dp = diffuse(P, pca, self.n_diffusion)
            dn = diffuse(P, nmf, self.n_diffusion)
            blocks.append(dp + dn)

        F = _standardize_blocks(blocks)
        pooled = np.concatenate(F, 0)
        mu = pooled.mean(0)

        _, _, Vt = np.linalg.svd(pooled - mu, full_matrices=False)
        d = min(self.n_features, Vt.shape[0])

        self._feat_mu, self._feat_V = mu, Vt[:d]
        return [(f - mu) @ Vt[:d].T for f in F]

    def _loglik(self, F: np.ndarray) -> np.ndarray:
        m = np.asarray(self.gmm.means_, dtype=np.float64)
        v = np.asarray(self.gmm.covariances_, dtype=np.float64)
        F = np.asarray(F, dtype=np.float64)

        return (
            -0.5 * np.log(2.0 * np.pi * v).sum(axis=1)[None, :]
            -0.5 * (((F[:, None, :] - m[None, :, :]) ** 2) / v[None, :, :]).sum(axis=-1)
        )

    def fit(
        self,
        slices: list[Slice],
        embeddings: list[tuple[np.ndarray, np.ndarray]],
        graphs = None
    ) -> "DomainModel":
        rng = np.random.default_rng(self.seed)
        feats = self.features(slices, embeddings, graphs)
        pooled = np.concatenate(feats, 0)
        if len(pooled) > self.max_fit_cells:
            pooled = pooled[rng.choice(len(pooled), self.max_fit_cells, replace=False)]

        self.gmm = GaussianMixture(self.K, covariance_type="diag", reg_covar=1e-3, n_init=2,
                                   max_iter=300, random_state=self.seed).fit(pooled)

        gmm_weights = np.asarray(self.gmm.weights_)
        log_pi = np.log(gmm_weights + 1e-12)
        self.loglik_ = [self._loglik(f) for f in feats]
        self.post_ = []

        for ll, A in zip(self.loglik_, self.graphs):
            W = random_walk(A)
            self.post_.append(potts_mean_field(ll, log_pi, W, self.beta, self.n_iter))
        self.pi_ = np.concatenate(self.post_, 0).mean(0)

        # Hierarchy by Ward linkage on component means
        Z = linkage(self.gmm.means_, method="ward")
        self.linkage_ = Z
        self.memberships_ = {}

        for K_l in self.levels:
            if K_l >= self.K:
                M = np.eye(self.K)
            else:
                lab = fcluster(Z, t=K_l, criterion="maxclust") - 1
                M = np.zeros((self.K, lab.max() + 1))
                M[np.arange(self.K), lab] = 1.0
            self.memberships_[K_l] = M
        return self

    def membership(self, level: int | None = None) -> np.ndarray:
        level = self.K if level is None else level
        return self.memberships_[level]

    def posteriors(self, k: int, level: int | None = None) -> np.ndarray:
        return self.post_[k] @ self.membership(level)

    def prior(self, level: int | None = None) -> np.ndarray:
        return self.pi_ @ self.membership(level)

    def labels(self, k: int, level: int | None = None) -> np.ndarray:
        return self.posteriors(k, level).argmax(1)

    def refine_3d(
        self,
        coords_3d: list[np.ndarray],
        k: int = 32,
        beta: float | None = None,
        n_iter: int | None = None 
    ) -> list[np.ndarray]:
        """
        Re-smooth posteriors with a Potts prior on a 3D neighbourhood graoh of the aligned stack
        (cells of adjacent sections become neighbours). 

        Returns the refined posteriors per section.
        """
        beta = self.beta if beta is None else beta
        n_iter = self.n_iter if n_iter is None else n_iter

        size = [len(c) for c in coords_3d]
        xyz = np.concatenate(coords_3d, 0)
        A = knn_graph(xyz, k, edge_alpha=4.0)
        W = random_walk(A)

        ll = np.concatenate(self.loglik_, 0)
        r0 = np.concatenate(self.post_, 0)
        weights = np.asarray(self.gmm.weights_)
        r = potts_mean_field(ll, np.log(weights + 1e-12), W, beta, n_iter, r0=r0)

        return np.split(r, np.cumsum(size)[:-1])