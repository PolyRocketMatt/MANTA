"""Evaluation metrics for registration and reconstructions (with known ground truth)."""
import numpy as np

from scipy.spatial import cKDTree # type: ignore[import-not-found]


def registration_error(mapped: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Euclidean distance between mapped and true positions, per cell."""
    return np.linalg.norm(np.asarray(mapped) - np.asarray(truth), axis=1)