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


def _normalize_log1p(X, target_sum: float = RepresentationConfig.target_sum) -> np.ndarray:
    """Library-size normalization followed by log1p (dense) output."""
    X = X.toarray() if sp.issparse(X) else np.asarray(X, float)
    lib_size = X.sum(axis=1, keepdims=True)
    lib_size[lib_size == 0] = 1.0
    return np.log1p(X / lib_size * target_sum)


def _normalize_log1p_sparse(
    X: sp.spmatrix,
    target_sum: float,
    dtype=np.float64
) -> sp.csr_matrix:
    """Sparse library-size normalisation followed by log1p output."""
    X = sp.csr_matrix(X, dtype=dtype, copy=True)
    lib_size = np.asarray(X.sum(1)).ravel()
    lib_size[lib_size == 0] = 1.0
    X.data = np.log1p(X.data / np.repeat(lib_size, np.diff(X.indptr)) * target_sum)
    return X


def _nnls_project(
    E: np.ndarray | sp.spmatrix,
    H: np.ndarray,
    n_iter: int = RepresentationConfig.nnls_iter,
) -> np.ndarray:
    """
    Non-negative loadings W >= 0 minimising ||E - WH||_F^2 for a fixed dictionary H (Lee and Seung updates).
    """
    HHt = H @ H.T
    EHt = E @ H.T
    W = np.maximum(EHt, 0) / (np.diag(HHt)[None, :] + 1e-12)
    W = np.maximum(W, 1e-6)
    for _ in range(n_iter):
        W *= EHt / (W @ HHt + 1e-12)
    return W


@dataclass
class JointRepresentation:
    """Pooled model of gene statistics, PCA loadings and NMF dictionary."""
    gene_mean: np.ndarray
    gene_sd: np.ndarray
    pca_components: np.ndarray          # (d_pca, G)
    pca_scale: np.ndarray               
    nmf_dictionary: np.ndarray          # (d_nmf, G)
    nmf_scale: np.ndarray
    normalized_input: bool = RepresentationConfig.normalized_input
    target_sum: float = RepresentationConfig.target_sum

    def _prep(self, X):
        E = np.asarray(X.toarray() if sp.issparse(X) else X, float)
        if not self.normalized_input:
            E = _normalize_log1p(E, self.target_sum)
        return E

    def _transform_dense(self, X, nnls_iter: int):
        """Return (pca, nmf) embeddings of an expression matrix."""
        E = self._prep(X)
        Z = np.clip((E - self.gene_mean) / self.gene_sd, -10, 10)
        pca = Z @ self.pca_components.T
        nmf = _nnls_project(np.clip(E, 0, None), self.nmf_dictionary, nnls_iter) / self.nmf_scale
        return pca, nmf

    def _transform_sparse(self, X, nnls_iter: int):
        """Return (pca, nmf) embeddings of an expression matrix."""
        if self.normalized_input:
            E = sp.csr_matrix(X, dtype=np.float64, copy=True)
        else:
            E = _normalize_log1p_sparse(X, self.target_sum)
        E.sum_duplicates()

        # Standardized value of a zero entry, per gene
        zero_z = np.clip(-self.gene_mean / self.gene_sd, -10, 10)

        # PCA: Z = zero_z (broadcast)  Delta, where Delta is non-zero only where E is
        genes = E.indices
        delta = np.clip((E.data - self.gene_mean[genes]) / self.gene_sd[genes], -10, 10) - zero_z[genes]
        Delta = sp.csr_matrix((delta, E.indices, E.indptr), shape=E.shape)
        pca = np.asarray(Delta @ self.pca_components.T) + (zero_z @ self.pca_components.T)[None, :]

        # NMF: projection of the non-negative part
        E.data = np.clip(E.data, 0, None)
        nmf = _nnls_project(E, self.nmf_dictionary, nnls_iter) / self.nmf_scale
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
        Return (pca, nmf) embeddings of an expression matrix (cells x genes).

        Parameters
        ----------
        X : dense array or SciPy sparse matrix
        chunk_size : cells processed at once
        dtype : dtype of the returned embedding (``np.float32`` halves the output memory)
        nnls_iter : iterations of the NMF projection
        verbose : show progress over chunks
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
    for slice in tqdm(slices, desc="Centering", disable=not verbose, leave=True):
        coords = slice.coords
        centered = coords - coords.mean(axis=0)
        slice.coords = centered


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
) -> tuple[JointRepresentation, list]:
    """
    Fit the pooled PCA / NMF model and embed every slice.

    Parameters
    ----------
    slices : sections to pool.
    n_pcs, n_nmf : number of PCA components and NMF factors.
    max_fit_cells : size of the pooled, proportional subsample used to fit the model.
    normalized_input : the expression is already normalised (skip library-size normalisation + log1p).
    target_sum : library size after normalisation.
    seed : seed of the subsample, the randomised SVD and the NMF initialisation.
    max_nmf_cells : optional smaller subsample (of the fitting subsample) for the NMF, its most expensive step.
    nmf_max_iter, nmf_tol : NMF iteration budget and tolerance (scikit-learn defaults: 400 / 1e-4).
    chunk_size, dtype, nnls_iter : passed to :meth:`JointRepresentation.transform`.
    verbose : print timings and show progress bars.

    Returns
    -------
    The model and a list of (pca, nmf) tuples, one per slice.
    """
    rng = np.random.default_rng(seed)
    sizes = [s.n_cells for s in slices]
    total = sum(sizes)
    log = print if verbose else (lambda *a, **k: None)

    # Proportional subsample of every section for fitting
    frac = min(1.0, max_fit_cells / total)
    parts = []
    for s in tqdm(slices, desc="Subsampling sections", disable=not verbose):
        n_take = max(1, int(round(frac * s.n_cells)))
        idx = rng.choice(s.n_cells, n_take, replace=False)
        
        X: Any = s.X[idx]
        E = np.asarray(X.toarray() if sp.issparse(X) else X, float)
        if not normalized_input:
            E = _normalize_log1p(E, target_sum)
        parts.append(E)
    
    E = np.concatenate(parts, axis=0)
    log(f"  Fitting on {len(E):,} of {total:,} cells x {E.shape[1]:,} genes")

    # Pooled gene statistics
    mean = E.mean(0)
    sd = E.std(0)
    sd[sd < 1e-8] = 1.0

    # PCA
    Z = np.clip((E - mean) / sd, -10, 10)
    n_pcs = int(min(n_pcs, Z.shape[-1] - 1, Z.shape[0] - 1))
    log("  Performing PCA (randomised SVD)")
    U, S, Vt = randomized_svd(Z, n_components=n_pcs, random_state=seed)

    # sign convention - largest absolute loading positive (deterministic output)
    signs = np.sign(Vt[np.arange(n_pcs), np.abs(Vt).argmax(1)])
    Vt = Vt * signs[:, None]

    # NMF (optionally on a smaller subsample)
    E_nonneg = np.clip(E, 0, None)
    log(f"  Performing NMF (solver={nmf_solver})")
    if nmf_solver == "sklearn":
        nmf = NMF(n_components=n_nmf, init="nndsvda", max_iter=nmf_max_iter, tol=nmf_tolerance, random_state=seed)
        W = nmf.fit_transform(E_nonneg)
        H = nmf.components_
    elif nmf_solver == "online":
        H = _online_nmf(E_nonneg, n_components=n_nmf, seed=seed, **(nmf_kwargs or {})).cpu().double().numpy()
        W = _nnls_project(E_nonneg, H)        # loadings of the fitting cells, needed for the scale below
    else:
        raise ValueError(f"unknown nmf_solver {nmf_solver!r}; use 'sklearn' or 'online'")
    scale = W.std(0) + 1e-12

    # Representation and embedding of every slice
    model = JointRepresentation(mean, sd, Vt, S / np.sqrt(len(Z)), H, scale, normalized_input, target_sum)
    embeddings = [
        model.transform(s.X, chunk_size=chunk_size, dtype=dtype, nnls_iter=nnls_iter, verbose=False)
        for s in tqdm(slices, desc="Embedding slices", disable=not verbose)
    ]
    
    return model, embeddings
