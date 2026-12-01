from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from sklearn.decomposition import NMF
from sklearn.utils.extmath import randomized_svd

from .data import Slice


def normalize_log1p(X, target_sum: float = 1e4) -> np.ndarray:
    """Library-size normalization followed by log1p (dense) output."""
    X = X.toarray() if sp.issparse(X) else np.asarray(X, float)
    lib = X.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    return np.log1p(X / lib * target_sum)


@dataclass
class JointRepresentation:
    """Pooled model of gene statistics, PCA loadings and NMF dictionary."""
    gene_mean: np.ndarray
    gene_sd: np.ndarray
    pca_components: np.ndarray
    pca_scale: np.ndarray
    nmf_dictionary: np.ndarray
    nmf_scale: np.ndarray
    normalized_input: bool = True
    target_sum: float = 1e4

    def _prep(self, X):
        E = np.asarray(X.toarray() if sp.issparse(X) else X, float)
        if not self.normalized_input:
            E = normalize_log1p(E, self.target_sum)
        return E

    def transform(self, X):
        """Return (pca, nmf) embeddings of an expression matrix."""
        E = self._prep(X)
        Z = np.clip((E - self.gene_mean) / self.gene_sd, -10, 10)
        pca = Z @ self.pca_components.T
        nmf = _nnls_project(np.clip(E, 0, None), self.nmf_dictionary) / self.nmf_scale
        return pca, nmf


def _nnls_project(
    E: np.ndarray,
    H: np.ndarray,
    n_iter: int = 200
) -> np.ndarray:
    """
    Non-negative loadings W >= 0 minimising ||E - WH||_F^2 for a fixed dictionary H.
    """
    HHt = H @ H.T
    EHt = E @ H.T
    W = np.maximum(EHt, 0) / (np.diag(HHt)[None, :] + 1e-12)
    W = np.maximum(W, 1e-6)
    for _ in range(n_iter):
        W *= EHt / (W @ HHt + 1e-12)
    return W


def fit_joint_representation(
    slices: list[Slice],
    n_pcs: int = 30,
    n_nmf: int = 12,
    max_fit_cells: int = 50_000,
    normalized_input: bool = False,
    target_sum: float = 1e4,
    seed: int = 0
) -> tuple[JointRepresentation, list]:
    """
    Fit the pooled PCA / NMF model and embed every slice.

    Returns the model and a list of (pca, nmf) tuples, one per slice.
    """
    rng = np.random.default_rng(seed)
    sizes = [s.n_cells for s in slices]
    total = sum(sizes)

    # Proportional subsample of every section for fitting
    frac = min(1.0, max_fit_cells / total)
    parts = []

    for s in slices:
        m = max(1, int(round(frac * s.n_cells)))
        idx = rng.choice(s.n_cells, m, replace=False)
        
        X: Any = s.X[idx]
        E = np.asarray(X.toarray() if sp.issparse(X) else X, float)
        if not normalized_input:
            E = normalize_log1p(E, target_sum)
        parts.append(E)
    
    E = np.concatenate(parts, axis=0)
    mean = E.mean(0)
    sd = E.std(0)
    sd[sd < 1e-8] = 1.0

    # PCA
    Z = np.clip((E - mean) / sd, -10, 10)
    n_pcs = int(min(n_pcs, Z.shape[-1] - 1, Z.shape[0] - 1))
    U, S, Vt = randomized_svd(Z, n_components=n_pcs, random_state=seed)

    # sign convention - largest absolute loading positive (deterministic output)
    signs = np.sign(Vt[np.arange(n_pcs), np.abs(Vt).argmax(1)])
    Vt = Vt * signs[:, None]

    # NMF
    nmf = NMF(n_components=n_nmf, init="nndsvda", max_iter=400, random_state=seed)
    W = nmf.fit_transform(np.clip(E, 0, None))
    H = nmf.components_
    scale = W.std(0) + 1e-12

    # Representation
    model = JointRepresentation(mean, sd, Vt, S / np.sqrt(len(Z)), H, scale, normalized_input, target_sum)
    embeddings = [model.transform(s.X) for s in slices]
    
    return model, embeddings
