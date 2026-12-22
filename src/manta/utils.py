"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np


__all__ = ["set_seed", "check_random_state"]


def set_seed(seed: int, deterministic_torch: bool = True) -> None:
    """
    Seed the global random number generators of Python, NumPy and PyTorch.

    Parameters
    ----------
    seed : int
        Seed value.
    deterministic_torch : bool
        Also make PyTorch use deterministic algorithms where it has them.

    Notes
    -----
    MANTA does not need this function: its own functions take their seeds from arguments and configurations and do not
    use the global generators. It is meant for user code around MANTA.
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
    """
    Turn a seed into a random number generator.

    Parameters
    ----------
    seed : None, int or numpy.random.Generator
        A generator is returned unchanged; None gives a generator with an unpredictable seed.

    Returns
    -------
    numpy.random.Generator
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)
