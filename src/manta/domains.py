from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from .config import DomainConfig
from .core.graph import diffuse, knn_graph, random_walk


def _standardise_blocks(blocks_per_slice: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Standardise every feature block with pooled statistics and give each block unit total variance."""
    n_blocks = len(blocks_per_slice[0])
    standardised = [[None] * n_blocks for _ in blocks_per_slice]
    for b in range(n_blocks):
        pooled = np.concatenate([blocks[b] for blocks in blocks_per_slice], 0)
        mean = pooled.mean(0)
        sd = pooled.std(0) + 1e-8
        block_weight = 1.0 / np.sqrt(pooled.shape[1])
        for s, blocks in enumerate(blocks_per_slice):
            standardised[s][b] = (blocks[b] - mean) / sd * block_weight
    return [np.concatenate(blocks, 1) for blocks in standardised] # type: ignore


def potts_mean_field(
    loglik: np.ndarray,
    log_prior: np.ndarray,
    transition: sp.csr_matrix,
    beta: float,
    n_iter: int = DomainConfig.n_iter,
    damping: float = 0.5,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Mean-field posteriors of a hidden Potts model with Gaussian-mixture emissions.

    Parameters
    ----------
    loglik : (N, K) emission log-likelihoods.
    log_prior : (K,) log mixture weights.
    transition : (N, N) row-normalised spatial adjacency W.
    beta : Potts coupling.
    n_iter, damping : mean-field iterations and damping of the updates.
    initial : optional starting posteriors (default: the posteriors without spatial coupling).
    """
    unary = loglik + log_prior[None, :]
    posteriors = np.exp(unary - logsumexp(unary, 1, keepdims=True)) if initial is None else initial.copy()
    for _ in range(n_iter):
        coupled = unary + beta * (transition @ posteriors)
        updated = np.exp(coupled - logsumexp(coupled, 1, keepdims=True))
        posteriors = damping * posteriors + (1 - damping) * updated
    return posteriors


def _balanced_merge(means: np.ndarray, weights: np.ndarray, n_clusters: int) -> np.ndarray:
    """
    Greedy size-aware agglomeration: repeatedly merge the pair of clusters minimising
    ||mu_a - mu_b||^2 * (w_a + w_b), so that large clusters are not grown further (avoids one giant coarse domain).
    Returns a cluster index per mixture component.
    """
    groups = [[i] for i in range(len(means))]
    centres = [means[i].astype(float) for i in range(len(means))]
    sizes = [float(weights[i]) for i in range(len(means))]
    while len(groups) > n_clusters:
        best_cost, best_pair = np.inf, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                cost = float(((centres[a] - centres[b]) ** 2).sum()) * (sizes[a] + sizes[b])
                if cost < best_cost:
                    best_cost, best_pair = cost, (a, b)
        a, b = best_pair # type: ignore
        total = sizes[a] + sizes[b]
        centres[a] = (sizes[a] * centres[a] + sizes[b] * centres[b]) / max(total, 1e-12)
        sizes[a] = total
        groups[a] = groups[a] + groups[b]
        del groups[b], centres[b], sizes[b]
    labels = np.empty(len(means), int)
    for g, members in enumerate(groups):
        labels[members] = g
    return labels


class DomainModel:
    """
    Pooled Gaussian-mixture domains with Potts smoothing and a merge hierarchy.

    Parameters
    ----------
    n_domains : number of mixture components (the finest domain level).
    levels : coarser hierarchy levels (numbers of domains), coarse to fine.
    beta, n_iter : Potts coupling and mean-field iterations.
    n_features : number of principal components of the pooled feature matrix kept for the mixture.
    n_diffusion : random-walk diffusion steps of the embedding features.
    k_graph : neighbours of the spatial graph.
    max_fit_cells : cells used to fit the mixture.
    seed : random seed of the subsample and the mixture.
    balanced : size-aware merge hierarchy instead of Ward linkage.
    """

    def __init__(
        self,
        n_domains: int = DomainConfig.n_domains,
        levels=DomainConfig.levels,
        beta: float = DomainConfig.beta,
        n_iter: int = DomainConfig.n_iter,
        n_features: int = DomainConfig.n_features,
        n_diffusion: int = DomainConfig.n_diffusion,
        k_graph: int = DomainConfig.k_graph,
        max_fit_cells: int = DomainConfig.max_fit_cells,
        seed: int = DomainConfig.seed,
        balanced: bool = DomainConfig.balanced,
    ):
        self.K = int(n_domains)
        self.levels = sorted(set([int(level) for level in levels if level < n_domains] + [self.K]))
        self.beta = beta
        self.n_iter = n_iter
        self.n_features = n_features
        self.n_diffusion = n_diffusion
        self.k_graph = k_graph
        self.max_fit_cells = max_fit_cells
        self.seed = seed
        self.balanced = balanced

    def features(self, slices, embeddings, graphs=None) -> list[np.ndarray]:
        """Diffused, standardised and PCA-reduced features of every section (also stores the spatial graphs)."""
        blocks = []
        self.graphs = []
        for s, (pca, nmf) in zip(slices, embeddings):
            adjacency = graphs[len(blocks)] if graphs is not None else knn_graph(s.coords, self.k_graph)
            self.graphs.append(adjacency)
            transition = random_walk(adjacency)
            blocks.append(diffuse(transition, pca, self.n_diffusion) + diffuse(transition, nmf, self.n_diffusion))
        features = _standardise_blocks(blocks)
        pooled = np.concatenate(features, 0)
        mean = pooled.mean(0)
        _, _, components = np.linalg.svd(pooled - mean, full_matrices=False)
        n_keep = min(self.n_features, components.shape[0])
        self._feat_mu, self._feat_V = mean, components[:n_keep]
        return [(f - mean) @ components[:n_keep].T for f in features]

    def _loglik(self, features: np.ndarray) -> np.ndarray:
        means, variances = self.gmm.means_, self.gmm.covariances_
        return (-0.5 * (np.log(2 * np.pi * variances).sum(1))[None, :]  # type: ignore
                - 0.5 * (((features[:, None, :] - means[None]) ** 2) / variances[None]).sum(-1)) # type: ignore

    def fit(self, slices, embeddings, graphs=None, verbose: bool = True) -> "DomainModel":
        """Fit the pooled mixture, smooth the posteriors and build the hierarchy."""
        if verbose:
            print(f"  Fitting {self.K} domains")
        rng = np.random.default_rng(self.seed)
        features = self.features(slices, embeddings, graphs)

        # Pooled mixture on a subsample
        pooled = np.concatenate(features, 0)
        if len(pooled) > self.max_fit_cells:
            pooled = pooled[rng.choice(len(pooled), self.max_fit_cells, replace=False)]
        self.gmm = GaussianMixture(self.K, covariance_type="diag", reg_covar=1e-3, n_init=2, max_iter=300,
                                   random_state=self.seed).fit(pooled)

        # Potts-smoothed posteriors per section
        log_prior = np.log(self.gmm.weights_ + 1e-12) # type: ignore
        self.loglik_ = [self._loglik(f) for f in features]
        self.post_ = [potts_mean_field(loglik, log_prior, random_walk(adjacency), self.beta, self.n_iter)
                      for loglik, adjacency in zip(self.loglik_, self.graphs)]
        self.pi_ = np.concatenate(self.post_, 0).mean(0)

        # Merge hierarchy
        self.linkage_ = linkage(self.gmm.means_, method="ward")
        self.memberships_ = {}
        for n_level in self.levels:
            if n_level >= self.K:
                merge = np.eye(self.K)
            else:
                labels = (_balanced_merge(self.gmm.means_, self.pi_, n_level) if self.balanced # type: ignore
                          else fcluster(self.linkage_, t=n_level, criterion="maxclust") - 1)
                merge = np.zeros((self.K, labels.max() + 1))
                merge[np.arange(self.K), labels] = 1.0
            self.memberships_[n_level] = merge
        return self

    def membership(self, level: int | None = None) -> np.ndarray:
        """(K, K_level) merge matrix of a hierarchy level (default: the finest)."""
        level = self.K if level is None else level
        return self.memberships_[level]

    def posteriors(self, k: int, level: int | None = None) -> np.ndarray:
        """Soft domain posteriors of section k at a hierarchy level."""
        return self.post_[k] @ self.membership(level)

    def prior(self, level: int | None = None) -> np.ndarray:
        """Pooled domain frequencies at a hierarchy level."""
        return self.pi_ @ self.membership(level)

    def labels(self, k: int, level: int | None = None) -> np.ndarray:
        """Arg-max domain of every cell of section k."""
        return self.posteriors(k, level).argmax(1)

    def refine_3d(self, coords3d: list[np.ndarray], k: int = 12, beta: float | None = None,
                  n_iter: int | None = None, verbose: bool = True) -> list[np.ndarray]:
        """Re-smooth the posteriors with a Potts prior on a 3D neighbourhood graph of the aligned stack (cells of
        adjacent sections become neighbours). Returns the refined posteriors per section."""
        beta = self.beta if beta is None else beta
        n_iter = self.n_iter if n_iter is None else n_iter
        if verbose:
            print("  Refining domains on the aligned stack")
        sizes = [len(c) for c in coords3d]
        transition = random_walk(knn_graph(np.concatenate(coords3d, 0), k, edge_alpha=4.0))
        refined = potts_mean_field(np.concatenate(self.loglik_, 0), np.log(self.gmm.weights_ + 1e-12), transition, # type: ignore
                                   beta, n_iter, initial=np.concatenate(self.post_, 0))
        return np.split(refined, np.cumsum(sizes)[:-1])