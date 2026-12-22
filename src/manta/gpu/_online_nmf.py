"""
Seeded online NMF in PyTorch (mini-batch multiplicative updates with accumulated statistics).
"""
import numpy as np
import scipy.sparse as sp
import torch

from sklearn.decomposition._nmf import _initialize_nmf # type: ignore[import-not-found]

from ..config import RepresentationConfig


def _dense_batch(X, rows, device, dtype):
    """Rows of a NumPy / SciPy-sparse / torch matrix as a dense, non-negative tensor on ``device``."""
    if isinstance(X, torch.Tensor):
        batch = X[torch.as_tensor(rows, device=X.device)]
    else:
        block = X[rows]
        block = block.toarray() if sp.issparse(block) else np.asarray(block)
        batch = torch.as_tensor(block)
    return batch.to(device=device, dtype=dtype).clamp(min=0)


@torch.no_grad()
def _project_loadings(Xb, H, HHt, n_iter, eps):
    """Non-negative loadings of a batch for fixed H (multiplicative updates in K-dimensional space)."""
    XHt = Xb @ H.T
    Wb = (XHt.clamp(min=0) / (torch.diagonal(HHt)[None, :] + eps)).clamp(min=1e-6)
    for _ in range(n_iter):
        Wb *= XHt / (Wb @ HHt + eps)
    return Wb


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
    Fit an NMF dictionary H (K x G) by online multiplicative updates.

    * H is initialised deterministically with NNDSVDa on a seeded subsample (correct scale, reproducible).
    * For every mini-batch the loadings are solved for the current H (``inner_iter`` updates), then the running
      sufficient statistics A = sum W^T X and B = sum W^T W are updated with a forgetting factor and H takes one
      multiplicative step A / (B H). H therefore averages over batches instead of jumping to the last one.
    * Rows are moved to the device batch by batch, so ``X`` can be a large SciPy sparse matrix on the CPU.

    Returns H. Loadings for all cells are obtained afterwards with a fixed-H projection (chunked).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]

    # Deterministic NNDSVDa initialisation on a subsample
    init_rows = np.sort(rng.choice(n_samples, min(init_cells, n_samples), replace=False))
    X_init = _dense_batch(X, init_rows, "cpu", torch.float64).numpy()
    _, H0 = _initialize_nmf(X_init, n_components, init="nndsvda", random_state=seed)
    H = torch.as_tensor(H0, device=device, dtype=dtype)

    # Running sufficient statistics; per-batch decay equivalent to `forget_factor` per epoch-sized window
    A = torch.zeros_like(H)
    B = torch.zeros((n_components, n_components), device=device, dtype=dtype)
    rho = forget_factor ** (batch_size / n_samples)

    for _ in range(max_epochs):
        perm = torch.randperm(n_samples, generator=generator).numpy()
        for start in range(0, n_samples, batch_size):
            rows = np.sort(perm[start:start + batch_size])
            Xb = _dense_batch(X, rows, device, dtype)
            HHt = H @ H.T
            Wb = _project_loadings(Xb, H, HHt, inner_iter, eps)
            A.mul_(rho).add_(Wb.T @ Xb)
            B.mul_(rho).add_(Wb.T @ Wb)
            H *= A / (B @ H + eps)
    return H