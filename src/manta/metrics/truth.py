"""Metrics that need the true positions of the cells."""
import numpy as np


def registration_error(mapped: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """
    Euclidean distance between the mapped and the true position of every cell.

    Parameters
    ----------
    mapped : (n_cells, 2) array
        Positions given by a registration or reconstruction.
    truth : (n_cells, 2) array
        True positions of the same cells, in the same order and units.

    Returns
    -------
    (n_cells,) array
        Distances in the units of the coordinates.
    """
    return np.linalg.norm(np.asarray(mapped) - np.asarray(truth), axis=1)
