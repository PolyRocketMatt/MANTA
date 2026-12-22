"""Tissue domains shared by all sections: a Gaussian mixture with Potts smoothing and a merge hierarchy."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from scipy.cluster.hierarchy import fcluster, linkage
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from .config import DomainConfig
from .core.graph import diffuse, knn_graph, random_walk


__all__ = ["DomainModel", "potts_mean_field"]


def _standardise_blocks(blocks_per_slice: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Standardise every feature block with pooled statistics and give each block unit total variance."""
    n_blocks = len(blocks_per_slice[0])
    standardised = [[None] * n_blocks for _ in blocks_per_slice]
    for block in range(n_blocks):
        pooled = np.concatenate([blocks[block] for blocks in blocks_per_slice], 0)
        mean = pooled.mean(0)
        sd = pooled.std(0) + 1e-8
        block_weight = 1.0 / np.sqrt(pooled.shape[1])
        for section, blocks in enumerate(blocks_per_slice):
            standardised[section][block] = (blocks[block] - mean) / sd * block_weight
    return [np.concatenate(blocks, 1) for blocks in standardised]  # type: ignore


def potts_mean_field(
    log_likelihoods: np.ndarray,
    log_prior: np.ndarray,
    transition: sp.csr_matrix,
    beta: float,
    n_iter: int = DomainConfig.n_iter,
    damping: float = 0.5,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """
    Mean-field posteriors of a hidden Potts model.

    Parameters
    ----------
    log_likelihoods : (n_cells, n_domains) array
        Log-likelihood of every cell under every domain.
    log_prior : (n_domains,) array
        Log weights of the domains.
    transition : (n_cells, n_cells) sparse matrix
        Spatial adjacency matrix with rows that sum to 1, see :func:`manta.core.graph.random_walk`.
    beta : float
        Coupling between neighbours.
    n_iter : int
        Number of mean-field iterations.
    damping : float
        Weight of the previous posteriors in every update, from 0 to 1.
    initial : (n_cells, n_domains) array, optional
        Starting posteriors. By default those without spatial coupling.

    Returns
    -------
    (n_cells, n_domains) array
        Posteriors; every row sums to 1.
    """
    uncoupled = log_likelihoods + log_prior[None, :]
    posteriors = np.exp(uncoupled - logsumexp(uncoupled, 1, keepdims=True)) if initial is None else initial.copy()
    for _ in range(n_iter):
        coupled = uncoupled + beta * (transition @ posteriors)
        updated = np.exp(coupled - logsumexp(coupled, 1, keepdims=True))
        posteriors = damping * posteriors + (1 - damping) * updated
    return posteriors


def _balanced_merge(means: np.ndarray, weights: np.ndarray, n_clusters: int) -> np.ndarray:
    """
    Cluster index of every mixture component after greedy, size-aware merging.

    The pair of clusters with the smallest ||mu_a - mu_b||^2 * (w_a + w_b) is merged repeatedly, so that large clusters
    do not grow further and no single coarse domain covers most of the tissue.
    """
    groups = [[component] for component in range(len(means))]
    centres = [means[component].astype(float) for component in range(len(means))]
    sizes = [float(weights[component]) for component in range(len(means))]
    while len(groups) > n_clusters:
        best_cost, best_pair = np.inf, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                cost = float(((centres[i] - centres[j]) ** 2).sum()) * (sizes[i] + sizes[j])
                if cost < best_cost:
                    best_cost, best_pair = cost, (i, j)
        i, j = best_pair  # type: ignore
        merged_size = sizes[i] + sizes[j]
        centres[i] = (sizes[i] * centres[i] + sizes[j] * centres[j]) / max(merged_size, 1e-12)
        sizes[i] = merged_size
        groups[i] = groups[i] + groups[j]
        del groups[j], centres[j], sizes[j]
    labels = np.empty(len(means), int)
    for label, components in enumerate(groups):
        labels[components] = label
    return labels


class DomainModel:
    """
    Gaussian-mixture domains of all sections, with Potts smoothing and a merge hierarchy.

    Parameters
    ----------
    n_domains : int
        Number of mixture components, the domains of the finest level.
    levels : sequence of int
        Numbers of domains of the coarser hierarchy levels. The finest level is always added.
    beta : float
        Coupling of the Potts model; larger values give smoother domains.
    n_iter : int
        Mean-field iterations of the Potts model.
    n_features : int
        Number of principal components of the pooled features that the mixture is fitted on.
    n_diffusion : int
        Random-walk steps over which the embeddings are diffused.
    n_neighbours : int
        Number of neighbours in the spatial graph.
    max_fit_cells : int
        Largest number of cells, pooled over all sections, used to fit the mixture.
    seed : int
        Seed of the subsample and the mixture.
    balanced : bool
        Build the hierarchy with size-aware merges instead of Ward linkage.

    Attributes
    ----------
    levels : list of int
        Numbers of domains of all hierarchy levels, from coarse to fine.
    graphs : list of (n_cells, n_cells) sparse matrix
        Spatial graph of every section.
    mixture_ : sklearn.mixture.GaussianMixture
        Fitted mixture.
    log_likelihoods_ : list of (n_cells, n_domains) array
        Log-likelihood of the cells of every section under every component.
    posteriors_ : list of (n_cells, n_domains) array
        Potts-smoothed posteriors of every section at the finest level.
    frequencies_ : (n_domains,) array
        Mean posterior of every domain over all cells.
    linkage_ : (n_domains - 1, 4) array
        Ward linkage of the component means.
    memberships_ : dict
        Merge matrix of every hierarchy level, see :meth:`membership`.
    """

    def __init__(
        self,
        n_domains: int = DomainConfig.n_domains,
        levels=DomainConfig.levels,
        beta: float = DomainConfig.beta,
        n_iter: int = DomainConfig.n_iter,
        n_features: int = DomainConfig.n_features,
        n_diffusion: int = DomainConfig.n_diffusion,
        n_neighbours: int = DomainConfig.n_neighbours,
        max_fit_cells: int = DomainConfig.max_fit_cells,
        seed: int = DomainConfig.seed,
        balanced: bool = DomainConfig.balanced,
    ):
        self.n_domains = int(n_domains)
        self.levels = sorted(set([int(level) for level in levels if level < n_domains] + [self.n_domains]))
        self.beta = beta
        self.n_iter = n_iter
        self.n_features = n_features
        self.n_diffusion = n_diffusion
        self.n_neighbours = n_neighbours
        self.max_fit_cells = max_fit_cells
        self.seed = seed
        self.balanced = balanced

    def features(self, slices, embeddings, graphs=None) -> list[np.ndarray]:
        """
        Features that the mixture is fitted on; also stores the spatial graphs.

        The embeddings are diffused on the spatial graph, standardised over all sections and reduced by PCA.

        Parameters
        ----------
        slices : list of Slice
            Sections.
        embeddings : list of (pca, nmf)
            Embeddings of every section, see :func:`manta.fit_joint_representation`.
        graphs : list of (n_cells, n_cells) sparse matrix, optional
            Spatial graph of every section. By default they are computed from the cell positions.

        Returns
        -------
        list of (n_cells, n_features) array
            Features of every section.
        """
        blocks = []
        self.graphs = []
        for section, (pca, nmf) in zip(slices, embeddings):
            adjacency = graphs[len(blocks)] if graphs is not None else knn_graph(section.coords, self.n_neighbours)
            self.graphs.append(adjacency)
            transition = random_walk(adjacency)
            blocks.append(diffuse(transition, pca, self.n_diffusion) + diffuse(transition, nmf, self.n_diffusion))
        standardised = _standardise_blocks(blocks)
        pooled = np.concatenate(standardised, 0)
        mean = pooled.mean(0)
        _, _, components = np.linalg.svd(pooled - mean, full_matrices=False)
        n_keep = min(self.n_features, components.shape[0])
        return [(section_features - mean) @ components[:n_keep].T for section_features in standardised]

    def _log_likelihoods(self, features: np.ndarray) -> np.ndarray:
        """Log-likelihood (n_cells, n_domains) of the features under every mixture component."""
        means, variances = self.mixture_.means_, self.mixture_.covariances_
        return (-0.5 * (np.log(2 * np.pi * variances).sum(1))[None, :]  # type: ignore
                - 0.5 * (((features[:, None, :] - means[None]) ** 2) / variances[None]).sum(-1))  # type: ignore

    def fit(self, slices, embeddings, graphs=None, verbose: bool = True) -> "DomainModel":
        """
        Fit the mixture, smooth the posteriors and build the hierarchy.

        Parameters
        ----------
        slices : list of Slice
            Sections.
        embeddings : list of (pca, nmf)
            Embeddings of every section, see :func:`manta.fit_joint_representation`.
        graphs : list of (n_cells, n_cells) sparse matrix, optional
            Spatial graph of every section. By default they are computed from the cell positions.
        verbose : bool
            Print progress.

        Returns
        -------
        DomainModel
            The model itself.
        """
        if verbose:
            print(f"  Fitting {self.n_domains} domains")
        rng = np.random.default_rng(self.seed)
        features = self.features(slices, embeddings, graphs)

        # Pooled mixture on a subsample
        pooled = np.concatenate(features, 0)
        if len(pooled) > self.max_fit_cells:
            pooled = pooled[rng.choice(len(pooled), self.max_fit_cells, replace=False)]
        self.mixture_ = GaussianMixture(self.n_domains, covariance_type="diag", reg_covar=1e-3, n_init=2, max_iter=300,
                                        random_state=self.seed).fit(pooled)

        # Potts-smoothed posteriors per section
        log_prior = np.log(self.mixture_.weights_ + 1e-12)  # type: ignore
        self.log_likelihoods_ = [self._log_likelihoods(section_features) for section_features in features]
        self.posteriors_ = [
            potts_mean_field(log_likelihoods, log_prior, random_walk(adjacency), self.beta, self.n_iter)
            for log_likelihoods, adjacency in zip(self.log_likelihoods_, self.graphs)
        ]
        self.frequencies_ = np.concatenate(self.posteriors_, 0).mean(0)

        # Merge hierarchy
        self.linkage_ = linkage(self.mixture_.means_, method="ward")
        self.memberships_ = {}
        for level in self.levels:
            if level >= self.n_domains:
                merge = np.eye(self.n_domains)
            else:
                labels = (_balanced_merge(self.mixture_.means_, self.frequencies_, level) if self.balanced  # type: ignore
                          else fcluster(self.linkage_, t=level, criterion="maxclust") - 1)
                merge = np.zeros((self.n_domains, labels.max() + 1))
                merge[np.arange(self.n_domains), labels] = 1.0
            self.memberships_[level] = merge
        return self

    def membership(self, level: int | None = None) -> np.ndarray:
        """
        Merge matrix of a hierarchy level.

        Parameters
        ----------
        level : int, optional
            Number of domains of the level, one of ``levels``. By default the finest.

        Returns
        -------
        (n_domains, level) array
            Entry (i, j) is 1 if fine domain i belongs to domain j of the level, and 0 otherwise.
        """
        level = self.n_domains if level is None else level
        return self.memberships_[level]

    def posteriors(self, section: int, level: int | None = None) -> np.ndarray:
        """
        Domain posteriors of the cells of a section.

        Parameters
        ----------
        section : int
            Index of the section.
        level : int, optional
            Number of domains of the hierarchy level. By default the finest.

        Returns
        -------
        (n_cells, level) array
            Posteriors; every row sums to 1.
        """
        return self.posteriors_[section] @ self.membership(level)

    def prior(self, level: int | None = None) -> np.ndarray:
        """
        Domain frequencies over all cells.

        Parameters
        ----------
        level : int, optional
            Number of domains of the hierarchy level. By default the finest.

        Returns
        -------
        (level,) array
            Frequencies, which sum to 1.
        """
        return self.frequencies_ @ self.membership(level)

    def labels(self, section: int, level: int | None = None) -> np.ndarray:
        """
        Most probable domain of the cells of a section.

        Parameters
        ----------
        section : int
            Index of the section.
        level : int, optional
            Number of domains of the hierarchy level. By default the finest.

        Returns
        -------
        (n_cells,) array of int
        """
        return self.posteriors(section, level).argmax(1)

    def refine_3d(self, coords: list[np.ndarray], n_neighbours: int = 12, beta: float | None = None,
                  n_iter: int | None = None, verbose: bool = True) -> list[np.ndarray]:
        """
        Smooth the posteriors on a 3D neighbourhood graph of the aligned stack.

        Cells of adjacent sections become neighbours. The model itself is not changed.

        Parameters
        ----------
        coords : list of (n_cells, 3) array
            Aligned positions of the cells of every section.
        n_neighbours : int
            Number of neighbours in the graph.
        beta : float, optional
            Coupling of the Potts model. By default that of the model.
        n_iter : int, optional
            Mean-field iterations. By default those of the model.
        verbose : bool
            Print progress.

        Returns
        -------
        list of (n_cells, n_domains) array
            Posteriors of every section at the finest level.
        """
        beta = self.beta if beta is None else beta
        n_iter = self.n_iter if n_iter is None else n_iter
        if verbose:
            print("  Refining domains on the aligned stack")
        sizes = [len(section_coords) for section_coords in coords]
        transition = random_walk(knn_graph(np.concatenate(coords, 0), n_neighbours, edge_alpha=4.0))
        refined = potts_mean_field(np.concatenate(self.log_likelihoods_, 0),
                                   np.log(self.mixture_.weights_ + 1e-12), transition,  # type: ignore
                                   beta, n_iter, initial=np.concatenate(self.posteriors_, 0))
        return np.split(refined, np.cumsum(sizes)[:-1])
