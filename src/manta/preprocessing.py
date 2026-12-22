"""Centring of the sections and the joint PCA / NMF representation of their expression."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from sklearn.decomposition import NMF
from sklearn.utils.extmath import randomized_svd
from tqdm import tqdm

from .config import RepresentationConfig
from .data import Slice
from .gpu._online_nmf import _online_nmf


__all__ = ["JointRepresentation", "center", "fit_joint_representation"]


def _normalize_log1p(X, target_sum: float = RepresentationConfig.target_sum) -> np.ndarray:
    """Library-size normalisation followed by log1p, with dense output."""
    X = X.toarray() if sp.issparse(X) else np.asarray(X, float)
    library_size = X.sum(axis=1, keepdims=True)
    library_size[library_size == 0] = 1.0
    return np.log1p(X / library_size * target_sum)


def _normalize_log1p_sparse(
    X: sp.spmatrix,
    target_sum: float,
    dtype=np.float64
) -> sp.csr_matrix:
    """Library-size normalisation followed by log1p, with sparse output."""
    X = sp.csr_matrix(X, dtype=dtype, copy=True)
    library_size = np.asarray(X.sum(1)).ravel()
    library_size[library_size == 0] = 1.0
    X.data = np.log1p(X.data / np.repeat(library_size, np.diff(X.indptr)) * target_sum)
    return X


def _nnls_project(
    expression: np.ndarray | sp.spmatrix,
    dictionary: np.ndarray,
    n_iter: int = RepresentationConfig.nnls_iter,
) -> np.ndarray:
    """Loadings W >= 0 that minimise ||E - W H||_F^2 for expression E and a fixed dictionary H (Lee-Seung updates)."""
    gram = dictionary @ dictionary.T
    projection = expression @ dictionary.T
    loadings = np.maximum(projection, 0) / (np.diag(gram)[None, :] + 1e-12)
    loadings = np.maximum(loadings, 1e-6)
    for _ in range(n_iter):
        loadings *= projection / (loadings @ gram + 1e-12)
    return loadings


@dataclass
class JointRepresentation:
    """
    PCA and NMF model fitted on the pooled cells of all sections.

    Attributes
    ----------
    gene_mean, gene_sd : (n_genes,) array
        Mean and standard deviation of the normalised expression of every gene.
    pca_components : (n_pcs, n_genes) array
        Gene loadings of the principal components.
    pca_scale : (n_pcs,) array
        Standard deviation of the fitting cells along every principal component.
    nmf_dictionary : (n_nmf, n_genes) array
        Gene loadings of the NMF factors.
    nmf_scale : (n_nmf,) array
        Standard deviation of the NMF loadings of the fitting cells, by which the NMF embedding is divided.
    normalized_input : bool
        The expression is already normalised, so :meth:`transform` does not normalise it.
    target_sum : float
        Library size of every cell after normalisation.
    """

    gene_mean: np.ndarray
    gene_sd: np.ndarray
    pca_components: np.ndarray
    pca_scale: np.ndarray
    nmf_dictionary: np.ndarray
    nmf_scale: np.ndarray
    normalized_input: bool = RepresentationConfig.normalized_input
    target_sum: float = RepresentationConfig.target_sum

    def _normalize(self, X) -> np.ndarray:
        """Dense expression, normalised unless the input already is."""
        expression = np.asarray(X.toarray() if sp.issparse(X) else X, float)
        if not self.normalized_input:
            expression = _normalize_log1p(expression, self.target_sum)
        return expression

    def _transform_dense(self, X, nnls_iter: int) -> tuple[np.ndarray, np.ndarray]:
        """PCA and NMF embeddings of a dense expression matrix."""
        expression = self._normalize(X)
        standardised = np.clip((expression - self.gene_mean) / self.gene_sd, -10, 10)
        pca = standardised @ self.pca_components.T
        nmf = _nnls_project(np.clip(expression, 0, None), self.nmf_dictionary, nnls_iter) / self.nmf_scale
        return pca, nmf

    def _transform_sparse(self, X, nnls_iter: int) -> tuple[np.ndarray, np.ndarray]:
        """PCA and NMF embeddings of a sparse expression matrix, without making it dense."""
        if self.normalized_input:
            expression = sp.csr_matrix(X, dtype=np.float64, copy=True)
        else:
            expression = _normalize_log1p_sparse(X, self.target_sum)
        expression.sum_duplicates()

        # Standardised value of a zero entry, per gene
        standardised_zero = np.clip(-self.gene_mean / self.gene_sd, -10, 10)

        # PCA: standardised = standardised_zero + difference, where difference is non-zero only where expression is
        genes = expression.indices
        difference_values = (np.clip((expression.data - self.gene_mean[genes]) / self.gene_sd[genes], -10, 10)
                             - standardised_zero[genes])
        difference = sp.csr_matrix((difference_values, expression.indices, expression.indptr), shape=expression.shape)
        pca = (np.asarray(difference @ self.pca_components.T)
               + (standardised_zero @ self.pca_components.T)[None, :])

        # NMF: projection of the non-negative part
        expression.data = np.clip(expression.data, 0, None)
        nmf = _nnls_project(expression, self.nmf_dictionary, nnls_iter) / self.nmf_scale
        return pca, nmf

    def transform(
        self,
        X,
        chunk_size: int = RepresentationConfig.chunk_size,
        dtype=RepresentationConfig.dtype,
        nnls_iter: int = RepresentationConfig.nnls_iter,
        verbose: bool = True,
        desc: str = "Embedding cells"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Embed cells with the fitted model.

        Parameters
        ----------
        X : (n_cells, n_genes) array or sparse matrix
            Expression, with the genes of the fitted sections in the same order.
        chunk_size : int
            Number of cells processed at once.
        dtype : dtype
            Data type of the embeddings; ``np.float32`` halves their memory.
        nnls_iter : int
            Iterations of the projection onto the NMF dictionary.
        verbose : bool
            Show a progress bar if there is more than one chunk.
        desc : str
            Label of the progress bar.

        Returns
        -------
        pca : (n_cells, n_pcs) array
            Principal component scores.
        nmf : (n_cells, n_nmf) array
            Scaled NMF loadings.
        """
        n_cells = X.shape[0]
        is_sparse = sp.issparse(X)
        if is_sparse:
            X = X.tocsr()

        pca = np.empty((n_cells, self.pca_components.shape[0]), dtype=dtype)
        nmf = np.empty((n_cells, self.nmf_dictionary.shape[0]), dtype=dtype)

        starts = range(0, n_cells, chunk_size)
        for start in tqdm(starts, desc=desc, disable=not verbose or len(starts) < 2):
            rows = slice(start, min(n_cells, start + chunk_size))
            if is_sparse:
                pca_chunk, nmf_chunk = self._transform_sparse(X[rows], nnls_iter)
            else:
                pca_chunk, nmf_chunk = self._transform_dense(X[rows], nnls_iter)
            pca[rows] = pca_chunk
            nmf[rows] = nmf_chunk
        return pca, nmf


def center(slices: list[Slice], verbose: bool = True) -> None:
    """
    Move the centroid of every section to the origin.

    Parameters
    ----------
    slices : list of Slice
        Sections; their ``coords`` are replaced.
    verbose : bool
        Show a progress bar.
    """
    for section in tqdm(slices, desc="Centering", disable=not verbose, leave=True):
        coords = section.coords
        section.coords = coords - coords.mean(axis=0)


def fit_joint_representation(
    slices: list[Slice],
    n_pcs: int = RepresentationConfig.n_pcs,
    n_nmf: int = RepresentationConfig.n_nmf,
    max_fit_cells: int = RepresentationConfig.max_fit_cells,
    normalized_input: bool = RepresentationConfig.normalized_input,
    target_sum: float = RepresentationConfig.target_sum,
    seed: int = RepresentationConfig.seed,

    # Additional parameters for efficiency
    nmf_solver: Literal["sklearn", "online"] = RepresentationConfig.nmf_solver,
    nmf_kwargs: dict | None = RepresentationConfig.nmf_kwargs,
    nmf_max_iter: int = RepresentationConfig.nmf_max_iter,
    nmf_tolerance: float = RepresentationConfig.nmf_tolerance,
    chunk_size: int = RepresentationConfig.chunk_size,
    dtype=RepresentationConfig.dtype,
    nnls_iter: int = RepresentationConfig.nnls_iter,
    verbose: bool = True
) -> tuple[JointRepresentation, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Fit PCA and NMF on the pooled cells of all sections and embed every section.

    Parameters
    ----------
    slices : list of Slice
        Sections with the same genes in the same order.
    n_pcs : int
        Number of principal components.
    n_nmf : int
        Number of NMF factors.
    max_fit_cells : int
        Largest number of cells used to fit the model; every section contributes in proportion to its size.
    normalized_input : bool
        The expression is already normalised: skip the library-size normalisation and log1p.
    target_sum : float
        Library size of every cell after normalisation.
    seed : int
        Seed of the subsample, the randomised SVD and the NMF.
    nmf_solver : {"online", "sklearn"}
        "online" is the mini-batch solver in PyTorch, "sklearn" is :class:`sklearn.decomposition.NMF`.
    nmf_kwargs : dict, optional
        Further arguments of the online solver, for example ``max_epochs`` or ``batch_size``.
    nmf_max_iter : int
        Largest number of iterations of the scikit-learn solver.
    nmf_tolerance : float
        Stopping tolerance of the scikit-learn solver.
    chunk_size, dtype, nnls_iter
        Passed to :meth:`JointRepresentation.transform`.
    verbose : bool
        Print progress and show progress bars.

    Returns
    -------
    model : JointRepresentation
        The fitted model.
    embeddings : list of (pca, nmf)
        Embeddings of every section, (n_cells, n_pcs) and (n_cells, n_nmf).

    Raises
    ------
    ValueError
        If ``nmf_solver`` is unknown.
    """
    rng = np.random.default_rng(seed)
    n_total = sum(section.n_cells for section in slices)
    log = print if verbose else (lambda *args, **kwargs: None)

    # Proportional subsample of every section for fitting
    fraction = min(1.0, max_fit_cells / n_total)
    samples = []
    for section in tqdm(slices, desc="Subsampling sections", disable=not verbose):
        n_sampled = max(1, int(round(fraction * section.n_cells)))
        rows = rng.choice(section.n_cells, n_sampled, replace=False)

        X: Any = section.X[rows]
        sample = np.asarray(X.toarray() if sp.issparse(X) else X, float)
        if not normalized_input:
            sample = _normalize_log1p(sample, target_sum)
        samples.append(sample)

    expression = np.concatenate(samples, axis=0)
    log(f"  Fitting on {len(expression):,} of {n_total:,} cells x {expression.shape[1]:,} genes")

    # Pooled gene statistics
    gene_mean = expression.mean(0)
    gene_sd = expression.std(0)
    gene_sd[gene_sd < 1e-8] = 1.0

    # PCA
    standardised = np.clip((expression - gene_mean) / gene_sd, -10, 10)
    n_pcs = int(min(n_pcs, standardised.shape[-1] - 1, standardised.shape[0] - 1))
    log("  Performing PCA (randomised SVD)")
    _, singular_values, components = randomized_svd(standardised, n_components=n_pcs, random_state=seed)

    # Sign convention: the largest absolute loading of every component is positive (deterministic output)
    signs = np.sign(components[np.arange(n_pcs), np.abs(components).argmax(1)])
    components = components * signs[:, None]

    # NMF
    nonnegative = np.clip(expression, 0, None)
    log(f"  Performing NMF (solver={nmf_solver})")
    if nmf_solver == "sklearn":
        nmf = NMF(n_components=n_nmf, init="nndsvda", max_iter=nmf_max_iter, tol=nmf_tolerance, random_state=seed)
        loadings = nmf.fit_transform(nonnegative)
        dictionary = nmf.components_
    elif nmf_solver == "online":
        dictionary = _online_nmf(nonnegative, n_components=n_nmf, seed=seed, **(nmf_kwargs or {}))
        dictionary = dictionary.cpu().double().numpy()
        loadings = _nnls_project(nonnegative, dictionary)       # of the fitting cells, needed for the scale below
    else:
        raise ValueError(f"unknown nmf_solver {nmf_solver!r}; use 'sklearn' or 'online'")
    nmf_scale = loadings.std(0) + 1e-12

    # Representation and embedding of every section
    model = JointRepresentation(
        gene_mean=gene_mean,
        gene_sd=gene_sd,
        pca_components=components,
        pca_scale=singular_values / np.sqrt(len(standardised)),
        nmf_dictionary=dictionary,
        nmf_scale=nmf_scale,
        normalized_input=normalized_input,
        target_sum=target_sum,
    )
    embeddings = [
        model.transform(section.X, chunk_size=chunk_size, dtype=dtype, nnls_iter=nnls_iter, verbose=False)
        for section in tqdm(slices, desc="Embedding slices", disable=not verbose)
    ]

    return model, embeddings
