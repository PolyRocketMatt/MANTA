"""PyTorch backend (CPU or CUDA)."""
from __future__ import annotations

import math

import numpy as np

from ._base import Backend


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("The torch backend requires PyTorch: pip install torch") from exc
    return torch


class TorchBackend(Backend):
    """
    PyTorch backend.

    Parameters
    ----------
    device : str or torch.device, optional
        ``"cuda"``, ``"cuda:1"``, ``"cpu"``... Defaults to CUDA when available, otherwise CPU.
    dtype : str, optional
        ``"float64"`` (default; agrees with the NumPy backend to round-off) or ``"float32"`` (faster on GPUs,
        results differ slightly).
    deterministic : bool, optional
        Enable :func:`torch.use_deterministic_algorithms` so that CUDA runs are bitwise reproducible.
    knn_block : int, optional
        Number of query points per block in the brute-force nearest-neighbour search (memory/speed trade-off).
    """

    name = "torch"

    def __init__(self, device=None, dtype: str = "float64", deterministic: bool = True, knn_block: int = 1024):
        torch = _require_torch()
        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = {"float64": torch.float64, "float32": torch.float32}[str(dtype).replace("torch.", "")]
        self.deterministic = deterministic
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.knn_block = int(knn_block)
        self._sparse = {}

    def __repr__(self) -> str:
        return f"<TorchBackend device={self.device} dtype={self.dtype}>"

    def asarray(self, x):
        t = self.torch
        if isinstance(x, t.Tensor):
            return x.to(device=self.device, dtype=self.dtype)
        return t.as_tensor(np.asarray(x, dtype=float), dtype=self.dtype, device=self.device)

    def to_numpy(self, x) -> np.ndarray:
        if isinstance(x, self.torch.Tensor):
            return x.detach().to("cpu", dtype=self.torch.float64).numpy()
        return np.asarray(x)

    def sum(self, x, axis=None, keepdims: bool = False):
        return x.sum() if axis is None else x.sum(dim=axis, keepdim=keepdims)

    def stack(self, arrays, axis: int = 0):
        return self.torch.stack(list(arrays), dim=axis)

    def _sparse_tensor(self, A, transpose=False):
        key = (id(A), transpose)
        hit = self._sparse.get(key)
        if hit is not None and hit[0] is A:
            return hit[1]
        M = (A.T if transpose else A).tocoo()
        idx = np.vstack([M.row, M.col]).astype(np.int64)
        T = self.torch.sparse_coo_tensor(self.torch.as_tensor(idx, device=self.device),
                                         self.torch.as_tensor(M.data, dtype=self.dtype, device=self.device),
                                         size=M.shape, check_invariants=False).coalesce()
        self._sparse[key] = (A, T)
        return T

    def spmm(self, A, x):
        x = self.asarray(x)
        return self.torch.sparse.mm(self._sparse_tensor(A), x if x.ndim == 2 else x[:, None]).reshape(
            (A.shape[0],) + tuple(x.shape[1:]))

    def spmm_T(self, A, x):
        x = self.asarray(x)
        return self.torch.sparse.mm(self._sparse_tensor(A, True), x if x.ndim == 2 else x[:, None]).reshape(
            (A.shape[1],) + tuple(x.shape[1:]))

    def clear_cache(self) -> None:
        self._sparse.clear()

    def _corners(self, mesh, points):
        t = self.torch
        p = self.asarray(points)
        origin = t.as_tensor(mesh.origin, dtype=self.dtype, device=self.device)
        upper = t.as_tensor(np.array(mesh.shape, float) - 1.000001, dtype=self.dtype, device=self.device)
        u = (p - origin) / mesh.h
        u = t.minimum(t.clamp(u, min=0.0), upper)
        i = t.floor(u).to(t.int64)
        f = u - i.to(self.dtype)
        out = []
        for di in (0, 1):
            for dj in (0, 1):
                idx = (i[:, 0] + di) * mesh.shape[1] + (i[:, 1] + dj)
                wt = (f[:, 0] if di else 1 - f[:, 0]) * (f[:, 1] if dj else 1 - f[:, 1])
                out.append((idx, wt))
        return out

    def splat(self, mesh, points, values):
        v = self.asarray(values)
        if v.ndim == 1:
            v = v[:, None]
        n_pix = mesh.shape[0] * mesh.shape[1]
        img = self.torch.zeros((n_pix, v.shape[1]), dtype=self.dtype, device=self.device)
        for idx, wt in self._corners(mesh, points):
            img.index_add_(0, idx, wt[:, None] * v)
        return img.reshape(mesh.shape[0], mesh.shape[1], v.shape[1])

    def _kernel(self, s_pix):
        radius = int(4.0 * float(s_pix) + 0.5)
        x = np.arange(-radius, radius + 1)
        phi = np.exp(-0.5 / (s_pix * s_pix) * x ** 2)
        phi = phi / phi.sum()
        return self.torch.as_tensor(phi, dtype=self.dtype, device=self.device), radius

    def blur(self, mesh, img, sigma: float):
        F = self.torch.nn.functional
        s2 = sigma ** 2 - mesh.h ** 2 / 3.0
        s_pix = math.sqrt(max(s2, 1e-12)) / mesh.h
        w, r = self._kernel(s_pix)
        x = img.permute(2, 0, 1).unsqueeze(1)                 # (C, 1, nx, ny)
        x = F.conv2d(x, w.view(1, 1, -1, 1), padding=(r, 0))
        x = F.conv2d(x, w.view(1, 1, 1, -1), padding=(0, r))
        return x.squeeze(1).permute(1, 2, 0)

    def sample(self, mesh, img, points):
        flat = img.reshape(-1, img.shape[2])
        out = None
        for idx, wt in self._corners(mesh, points):
            term = wt[:, None] * flat[idx]
            out = term if out is None else out + term
        return out

    def gradient(self, img, h: float, axis: int):
        return self.torch.gradient(img, spacing=float(h), dim=axis, edge_order=1)[0]

    def estep_knn(self, phi, omega, R, S, pi, Y, sigma, w, nu, area, k, return_pairs=False):
        t = self.torch
        NA = len(phi)
        k = int(min(k, NA))
        P_ = self.asarray(phi); Y_ = self.asarray(Y); R_ = self.asarray(R)
        Sp = self.asarray(np.asarray(S) / np.asarray(pi)); om = self.asarray(omega)
        pref = math.log((1.0 - w) / NA) - math.log(2 * math.pi * sigma ** 2)
        logc = math.log(w / area)
        n = t.zeros(NA, dtype=self.dtype, device=self.device)
        m = t.zeros((NA, 2), dtype=self.dtype, device=self.device)
        q = t.zeros(NA, dtype=self.dtype, device=self.device)
        NB = len(Y)
        P0 = t.empty(NB, dtype=self.dtype, device=self.device)
        ent = t.empty(NB, dtype=self.dtype, device=self.device)
        lse_all = t.empty(NB, dtype=self.dtype, device=self.device)
        nu_mass = t.zeros((), dtype=self.dtype, device=self.device)
        all_idx, all_P = [], []
        for s in range(0, NB, self.knn_block):
            Yc = Y_[s:s + self.knn_block]
            D = t.cdist(Yc, P_)
            d, idx = t.topk(D, k, dim=1, largest=False, sorted=True)
            g = nu + (1.0 - nu) * t.einsum("jck,jk->jc", R_[idx], Sp[s:s + self.knn_block])
            logp = pref + t.log(g) + t.log(om[idx]) - d ** 2 / (2 * sigma ** 2)
            full = t.full((len(Yc), 1), logc, dtype=self.dtype, device=self.device)
            lse = t.logsumexp(t.cat([logp, full], 1), dim=1)
            Pm = t.exp(logp - lse[:, None])
            p0 = t.exp(logc - lse)
            P0[s:s + self.knn_block] = p0
            lse_all[s:s + self.knn_block] = lse
            ent[s:s + self.knn_block] = -(Pm * t.log(Pm + 1e-300)).sum(1) - p0 * t.log(p0 + 1e-300)
            flat, Pf = idx.reshape(-1), Pm.reshape(-1)
            Yr = Yc.repeat_interleave(k, dim=0)
            n.index_add_(0, flat, Pf)
            m.index_add_(0, flat, Pf[:, None] * Yr)
            q.index_add_(0, flat, Pf * (Yr ** 2).sum(1))
            nu_mass = nu_mass + (Pm * (nu / g)).sum()
            if return_pairs:
                all_idx.append(idx); all_P.append(Pm)
        tn = self.to_numpy
        out = dict(n=tn(n), m=tn(m), q=tn(q), P0=tn(P0), nu_mass=float(nu_mass), loglik=float(lse_all.sum()),
                   gain=float((lse_all - logc).mean()), entropy=tn(ent), mode="knn")
        if return_pairs:
            out["idx"] = t.cat(all_idx, 0).cpu().numpy()
            out["P"] = tn(t.cat(all_P, 0))
        return out

    def cholesky(self, A):
        return self.torch.linalg.cholesky(self.asarray(A))

    def cho_solve(self, factor, B) -> np.ndarray:
        return self.to_numpy(self.torch.cholesky_solve(self.asarray(B), factor))

    def cho_inverse(self, factor) -> np.ndarray:
        return self.to_numpy(self.torch.cholesky_inverse(factor))

    def eigh(self, A):
        w, V = self.torch.linalg.eigh(self.asarray(A))
        return self.to_numpy(w), self.to_numpy(V)

    def inv(self, A) -> np.ndarray:
        return self.to_numpy(self.torch.linalg.inv(self.asarray(A)))
