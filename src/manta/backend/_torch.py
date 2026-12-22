"""PyTorch backend (CPU or CUDA)."""
from __future__ import annotations

import math

import numpy as np

from ._base import Backend


def _require_torch():
    """The torch module, or an ImportError that says how to install it."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("The torch backend requires PyTorch: pip install torch") from exc
    return torch


class TorchBackend(Backend):
    """
    PyTorch backend (CPU or CUDA).

    Parameters
    ----------
    device : str or torch.device, optional
        For example ``"cuda"``, ``"cuda:1"`` or ``"cpu"``; ``None`` takes CUDA when available, otherwise the CPU.
    dtype : str
        ``"float64"`` (agrees with the NumPy backend up to round-off) or ``"float32"`` (faster on GPUs, results differ
        slightly).
    deterministic : bool
        Call :func:`torch.use_deterministic_algorithms`, so that CUDA runs are bitwise reproducible. This is a global
        setting of PyTorch; operations without a deterministic version only give a warning.
    knn_block : int
        Number of target cells per block of the brute-force nearest-neighbour search. Larger blocks are faster and
        need more memory.

    Raises
    ------
    ImportError
        If PyTorch is not installed.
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
        if isinstance(x, self.torch.Tensor):
            return x.to(device=self.device, dtype=self.dtype)
        return self.torch.as_tensor(np.asarray(x, dtype=float), dtype=self.dtype, device=self.device)

    def to_numpy(self, x) -> np.ndarray:
        if isinstance(x, self.torch.Tensor):
            return x.detach().to("cpu", dtype=self.torch.float64).numpy()
        return np.asarray(x)

    def sum(self, x, axis=None, keepdims: bool = False):
        return x.sum() if axis is None else x.sum(dim=axis, keepdim=keepdims)

    def stack(self, arrays, axis: int = 0):
        return self.torch.stack(list(arrays), dim=axis)

    def _sparse_tensor(self, matrix, transpose=False):
        """Device copy of a SciPy sparse matrix (or of its transpose), cached until :meth:`clear_cache`."""
        key = (id(matrix), transpose)
        cached = self._sparse.get(key)
        if cached is not None and cached[0] is matrix:
            return cached[1]
        entries = (matrix.T if transpose else matrix).tocoo()
        indices = np.vstack([entries.row, entries.col]).astype(np.int64)
        tensor = self.torch.sparse_coo_tensor(self.torch.as_tensor(indices, device=self.device),
                                              self.torch.as_tensor(entries.data, dtype=self.dtype, device=self.device),
                                              size=entries.shape, check_invariants=False).coalesce()
        self._sparse[key] = (matrix, tensor)
        return tensor

    def spmm(self, matrix, x):
        x = self.asarray(x)
        return self.torch.sparse.mm(self._sparse_tensor(matrix), x if x.ndim == 2 else x[:, None]).reshape(
            (matrix.shape[0],) + tuple(x.shape[1:]))

    def spmm_T(self, matrix, x):
        x = self.asarray(x)
        return self.torch.sparse.mm(self._sparse_tensor(matrix, True), x if x.ndim == 2 else x[:, None]).reshape(
            (matrix.shape[1],) + tuple(x.shape[1:]))

    def clear_cache(self) -> None:
        self._sparse.clear()

    def _corners(self, mesh, points):
        """The four (flat pixel index, bilinear weight) pairs of every point."""
        torch = self.torch
        points = self.asarray(points)
        origin = torch.as_tensor(mesh.origin, dtype=self.dtype, device=self.device)
        upper = torch.as_tensor(np.array(mesh.shape, float) - 1.000001, dtype=self.dtype, device=self.device)
        position = (points - origin) / mesh.pixel_size
        position = torch.minimum(torch.clamp(position, min=0.0), upper)
        cell = torch.floor(position).to(torch.int64)
        fraction = position - cell.to(self.dtype)
        corners = []
        for di in (0, 1):
            for dj in (0, 1):
                index = (cell[:, 0] + di) * mesh.shape[1] + (cell[:, 1] + dj)
                weight = (fraction[:, 0] if di else 1 - fraction[:, 0]) * (fraction[:, 1] if dj else 1 - fraction[:, 1])
                corners.append((index, weight))
        return corners

    def splat(self, mesh, points, values):
        values = self.asarray(values)
        if values.ndim == 1:
            values = values[:, None]
        n_pixels = mesh.shape[0] * mesh.shape[1]
        image = self.torch.zeros((n_pixels, values.shape[1]), dtype=self.dtype, device=self.device)
        for index, weight in self._corners(mesh, points):
            image.index_add_(0, index, weight[:, None] * values)
        return image.reshape(mesh.shape[0], mesh.shape[1], values.shape[1])

    def _gaussian_kernel(self, sigma_pixels):
        """Normalised Gaussian kernel truncated at 4 standard deviations (as SciPy does) and its radius."""
        radius = int(4.0 * float(sigma_pixels) + 0.5)
        offsets = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 / (sigma_pixels * sigma_pixels) * offsets ** 2)
        kernel = kernel / kernel.sum()
        return self.torch.as_tensor(kernel, dtype=self.dtype, device=self.device), radius

    def blur(self, mesh, image, sigma: float):
        conv2d = self.torch.nn.functional.conv2d
        corrected_variance = sigma ** 2 - mesh.pixel_size ** 2 / 3.0
        sigma_pixels = math.sqrt(max(corrected_variance, 1e-12)) / mesh.pixel_size
        kernel, radius = self._gaussian_kernel(sigma_pixels)
        blurred = image.permute(2, 0, 1).unsqueeze(1)                 # (n_channels, 1, nx, ny)
        blurred = conv2d(blurred, kernel.view(1, 1, -1, 1), padding=(radius, 0))
        blurred = conv2d(blurred, kernel.view(1, 1, 1, -1), padding=(0, radius))
        return blurred.squeeze(1).permute(1, 2, 0)

    def sample(self, mesh, image, points):
        flat_image = image.reshape(-1, image.shape[2])
        samples = None
        for index, weight in self._corners(mesh, points):
            term = weight[:, None] * flat_image[index]
            samples = term if samples is None else samples + term
        return samples

    def gradient(self, image, pixel_size: float, axis: int):
        return self.torch.gradient(image, spacing=float(pixel_size), dim=axis, edge_order=1)[0]

    def estep_knn(self, warped_source, source_weights, source_posteriors, target_posteriors, domain_frequencies,
                  target_coords, sigma, outlier_weight, label_noise, target_area, n_neighbours, return_pairs=False):
        # Same computation as manta.registration._estep, with a brute-force neighbour search on the device
        torch = self.torch
        n_source, n_target = len(warped_source), len(target_coords)
        n_neighbours = int(min(n_neighbours, n_source))
        warped_source = self.asarray(warped_source)
        target_coords = self.asarray(target_coords)
        source_posteriors = self.asarray(source_posteriors)
        posterior_ratio = self.asarray(np.asarray(target_posteriors) / np.asarray(domain_frequencies))
        source_weights = self.asarray(source_weights)

        # Log prior of one source component (including the Gaussian normaliser) and log density of the outlier
        log_source_prior = math.log((1.0 - outlier_weight) / n_source) - math.log(2 * math.pi * sigma ** 2)
        log_outlier_density = math.log(outlier_weight / target_area)

        # Accumulators
        matched_mass = torch.zeros(n_source, dtype=self.dtype, device=self.device)
        matched_sum = torch.zeros((n_source, 2), dtype=self.dtype, device=self.device)
        matched_square_sum = torch.zeros(n_source, dtype=self.dtype, device=self.device)
        outlier_probability = torch.empty(n_target, dtype=self.dtype, device=self.device)
        entropy = torch.empty(n_target, dtype=self.dtype, device=self.device)
        log_evidence = torch.empty(n_target, dtype=self.dtype, device=self.device)
        label_noise_mass = torch.zeros((), dtype=self.dtype, device=self.device)
        all_neighbours, all_responsibilities = [], []

        for start in range(0, n_target, self.knn_block):
            block = slice(start, start + self.knn_block)
            targets = target_coords[block]
            distances, neighbours = torch.topk(torch.cdist(targets, warped_source), n_neighbours, dim=1,
                                               largest=False, sorted=True)

            # Log joint probability of every (target, candidate source) pair
            label_ratio = label_noise + (1.0 - label_noise) * torch.einsum(
                "jck,jk->jc", source_posteriors[neighbours], posterior_ratio[block])
            log_joint = (log_source_prior + torch.log(label_ratio) + torch.log(source_weights[neighbours])
                         - distances ** 2 / (2 * sigma ** 2))

            # Normalise over the candidates and the outlier component
            log_outlier = torch.full((len(targets), 1), log_outlier_density, dtype=self.dtype, device=self.device)
            block_log_evidence = torch.logsumexp(torch.cat([log_joint, log_outlier], 1), dim=1)
            responsibilities = torch.exp(log_joint - block_log_evidence[:, None])
            block_outlier_probability = torch.exp(log_outlier_density - block_log_evidence)
            outlier_probability[block] = block_outlier_probability
            log_evidence[block] = block_log_evidence
            entropy[block] = (-(responsibilities * torch.log(responsibilities + 1e-300)).sum(1)
                              - block_outlier_probability * torch.log(block_outlier_probability + 1e-300))

            # Scatter the responsibilities onto the source cells
            flat_neighbours, flat_responsibilities = neighbours.reshape(-1), responsibilities.reshape(-1)
            repeated_targets = targets.repeat_interleave(n_neighbours, dim=0)
            matched_mass.index_add_(0, flat_neighbours, flat_responsibilities)
            matched_sum.index_add_(0, flat_neighbours, flat_responsibilities[:, None] * repeated_targets)
            matched_square_sum.index_add_(0, flat_neighbours,
                                          flat_responsibilities * (repeated_targets ** 2).sum(1))
            label_noise_mass = label_noise_mass + (responsibilities * (label_noise / label_ratio)).sum()
            if return_pairs:
                all_neighbours.append(neighbours)
                all_responsibilities.append(responsibilities)

        statistics = dict(
            matched_mass=self.to_numpy(matched_mass),
            matched_sum=self.to_numpy(matched_sum),
            matched_square_sum=self.to_numpy(matched_square_sum),
            outlier_probability=self.to_numpy(outlier_probability),
            label_noise_mass=float(label_noise_mass),
            log_likelihood=float(log_evidence.sum()),
            gain=float((log_evidence - log_outlier_density).mean()),
            entropy=self.to_numpy(entropy),
        )
        if return_pairs:
            statistics["neighbours"] = torch.cat(all_neighbours, 0).cpu().numpy()
            statistics["responsibilities"] = self.to_numpy(torch.cat(all_responsibilities, 0))
        return statistics

    def cholesky(self, matrix):
        return self.torch.linalg.cholesky(self.asarray(matrix))

    def cho_solve(self, factor, right_hand_side) -> np.ndarray:
        return self.to_numpy(self.torch.cholesky_solve(self.asarray(right_hand_side), factor))

    def cho_inverse(self, factor) -> np.ndarray:
        return self.to_numpy(self.torch.cholesky_inverse(factor))

    def eigh(self, matrix):
        eigenvalues, eigenvectors = self.torch.linalg.eigh(self.asarray(matrix))
        return self.to_numpy(eigenvalues), self.to_numpy(eigenvectors)

    def inv(self, matrix) -> np.ndarray:
        return self.to_numpy(self.torch.linalg.inv(self.asarray(matrix)))
