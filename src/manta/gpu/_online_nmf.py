"""Seeded online NMF in PyTorch (mini-batch multiplicative updates with accumulated statistics)."""
import numpy as np
import scipy.sparse as sp
import torch

from sklearn.decomposition._nmf import _initialize_nmf  # type: ignore[import-not-found]

from ..config import RepresentationConfig


def _dense_batch(X, rows, device, dtype):
    """Rows of a NumPy, SciPy-sparse or torch matrix as a dense, non-negative tensor on ``device``."""
    if isinstance(X, torch.Tensor):
        batch = X[torch.as_tensor(rows, device=X.device)]
    else:
        block = X[rows]
        block = block.toarray() if sp.issparse(block) else np.asarray(block)
        batch = torch.as_tensor(block)
    return batch.to(device=device, dtype=dtype).clamp(min=0)


@torch.no_grad()
def _project_loadings(batch, dictionary, gram, n_iter, eps):
    """Non-negative loadings of a batch for a fixed dictionary with Gram matrix ``gram`` (multiplicative updates)."""
    projection = batch @ dictionary.T
    loadings = (projection.clamp(min=0) / (torch.diagonal(gram)[None, :] + eps)).clamp(min=1e-6)
    for _ in range(n_iter):
        loadings *= projection / (loadings @ gram + eps)
    return loadings


@torch.no_grad()
def _online_nmf(
    X,
    n_components: int = 25,
    max_epochs: int = 5,
    batch_size: int = 4096,
    inner_iter: int = 20,
    forget_factor: float = 0.7,
    init_cells: int = 10_000,
    seed: int = RepresentationConfig.seed,
    device: str | None = None,
    dtype=torch.float32,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Fit the dictionary of a non-negative matrix factorisation X ~ W H by online multiplicative updates.

    Parameters
    ----------
    X : (n_cells, n_genes) array, sparse matrix or tensor
        Expression; negative values are set to 0. Only the current batch is moved to the device, so a large sparse
        matrix can stay in main memory.
    n_components : int
        Number of factors.
    max_epochs : int
        Passes over all cells.
    batch_size : int
        Cells per mini-batch.
    inner_iter : int
        Updates of the loadings W of a batch for the current dictionary H.
    forget_factor : float
        Factor by which the accumulated statistics decay per epoch.
    init_cells : int
        Largest number of cells used for the initialisation.
    seed : int
        Seed of the initialisation and of the order of the cells.
    device : str, optional
        PyTorch device. By default the GPU if one is available, otherwise the CPU.
    dtype : torch.dtype
        Data type of the computation.
    eps : float
        Added to the denominators of the updates.

    Returns
    -------
    (n_components, n_genes) tensor
        Dictionary H. The loadings of the cells follow from a projection onto it.

    Notes
    -----
    H starts from a deterministic NNDSVDa initialisation on a random subsample. The statistics sum W^T X
    (``loadings_data``) and sum W^T W (``loadings_gram``) are accumulated over the batches with a decay, and after
    every batch H takes one multiplicative step with them. H therefore averages over batches instead of following the
    last one.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_cells = X.shape[0]

    # Deterministic NNDSVDa initialisation on a subsample
    init_rows = np.sort(rng.choice(n_cells, min(init_cells, n_cells), replace=False))
    init_data = _dense_batch(X, init_rows, "cpu", torch.float64).numpy()
    _, init_dictionary = _initialize_nmf(init_data, n_components, init="nndsvda", random_state=seed)
    dictionary = torch.as_tensor(init_dictionary, device=device, dtype=dtype)

    # Accumulated statistics; the decay per batch amounts to `forget_factor` per epoch
    loadings_data = torch.zeros_like(dictionary)
    loadings_gram = torch.zeros((n_components, n_components), device=device, dtype=dtype)
    batch_decay = forget_factor ** (batch_size / n_cells)

    for _ in range(max_epochs):
        order = torch.randperm(n_cells, generator=generator).numpy()
        for start in range(0, n_cells, batch_size):
            rows = np.sort(order[start:start + batch_size])
            batch = _dense_batch(X, rows, device, dtype)
            dictionary_gram = dictionary @ dictionary.T
            loadings = _project_loadings(batch, dictionary, dictionary_gram, inner_iter, eps)
            loadings_data.mul_(batch_decay).add_(loadings.T @ batch)
            loadings_gram.mul_(batch_decay).add_(loadings.T @ loadings)
            dictionary *= loadings_data / (loadings_gram @ dictionary + eps)
    return dictionary
