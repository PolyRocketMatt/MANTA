"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np

__all__ = ["set_seed", "check_random_state"]


def set_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed every random number generator MANTA may touch.

    MANTA's own functions take explicit ``seed`` arguments and never use global state, so identical inputs, configs,
    seeds and backend give identical results. ``set_seed`` additionally seeds Python, NumPy's legacy global
    generator and (if installed) PyTorch, which matters for user code built around MANTA.

    Parameters
    ----------
    seed : int
        Seed value.
    deterministic_torch : bool
        Also enable deterministic PyTorch algorithms (bitwise reproducible CUDA kernels).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def check_random_state(seed) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` from ``None``, an int or an existing generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed) 