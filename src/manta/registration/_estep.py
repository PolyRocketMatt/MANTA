"""
E-step of the point likelihood (NumPy reference implementation).

Model
    Every target cell j is generated either by one warped source cell i (a Gaussian of width ``sigma`` around the
    warped position phi_i) or by a uniform outlier component with weight ``outlier_weight``. The prior weight of
    source cell i is scaled by its positional confidence ``source_weights[i]`` and by the domain likelihood ratio

        g_ij = label_noise + (1 - label_noise) * sum_k r_ik s_jk / pi_k,

    where r (``source_posteriors``) and s (``target_posteriors``) are the soft domain posteriors of the source and
    target cells and pi (``domain_frequencies``) the pooled domain frequencies.

Sufficient statistics of the responsibilities q_ij
    matched_mass         (n_source,)     n_i = sum_j q_ij, matched mass of every source cell
    matched_sum          (n_source, 2)   m_i = sum_j q_ij y_j, weighted sum of the target positions y_j
    matched_square_sum   (n_source,)     sum_j q_ij |y_j|^2, weighted sum of their squared norms
    outlier_probability  (n_target,)     1 - sum_i q_ij, outlier probability of every target cell

The sums over candidate correspondences run over the nearest warped source cells of every target cell
(:func:`_estep_knn`). Backends may provide accelerated versions (see :meth:`manta.backend.Backend.estep_knn`).
"""
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


def _estep_knn(
    warped_source: np.ndarray,
    source_weights: np.ndarray,
    source_posteriors: np.ndarray,
    target_posteriors: np.ndarray,
    domain_frequencies: np.ndarray,
    target_coords: np.ndarray,
    sigma: float,
    outlier_weight: float,
    label_noise: float,
    target_area: float,
    n_neighbours: int,
    return_pairs: bool = False,
    chunk: int = 20000,
) -> dict[str, Any]:
    """
    E-step in which every target cell considers its nearest warped source cells and the outlier component.

    ``chunk`` target cells are processed at once. The other arguments and the returned dictionary are described in
    :meth:`manta.backend.Backend.estep_knn`.
    """
    n_source = len(warped_source)
    n_neighbours = int(min(n_neighbours, n_source))
    tree = cKDTree(warped_source)

    # Log prior of one source component (including the Gaussian normaliser) and log density of the outlier
    log_source_prior = np.log((1.0 - outlier_weight) / n_source) - np.log(2 * np.pi * sigma ** 2)
    log_outlier_density = np.log(outlier_weight / target_area)

    # Accumulators
    matched_mass = np.zeros(n_source)
    matched_sum = np.zeros((n_source, 2))
    matched_square_sum = np.zeros(n_source)
    outlier_probability = np.empty(len(target_coords))
    entropy = np.empty(len(target_coords))
    log_evidence = np.empty(len(target_coords))
    label_noise_mass = 0.0
    posterior_ratio = target_posteriors / domain_frequencies
    all_neighbours, all_responsibilities = [], []

    for start in range(0, len(target_coords), chunk):
        targets = target_coords[start:start + chunk]
        distances, neighbours = tree.query(targets, n_neighbours)
        if n_neighbours == 1:
            distances, neighbours = distances[:, None], neighbours[:, None]

        # Log joint probability of every (target, candidate source) pair
        label_ratio = label_noise + (1.0 - label_noise) * np.einsum(
            "jck,jk->jc", source_posteriors[neighbours], posterior_ratio[start:start + chunk]
        )
        log_joint = (
            log_source_prior
            + np.log(label_ratio)
            + np.log(source_weights[neighbours])
            - distances ** 2 / (2 * sigma ** 2)
        )

        # Normalise over the candidates and the outlier component
        chunk_log_evidence = logsumexp(
            np.concatenate([log_joint, np.full((len(targets), 1), log_outlier_density)], 1), axis=1
        )
        responsibilities = np.exp(log_joint - chunk_log_evidence[:, None])
        chunk_outlier_probability = np.exp(log_outlier_density - chunk_log_evidence)

        outlier_probability[start:start + chunk] = chunk_outlier_probability
        log_evidence[start:start + chunk] = chunk_log_evidence
        entropy[start:start + chunk] = (
            -(responsibilities * np.log(responsibilities + 1e-300)).sum(1)
            - chunk_outlier_probability * np.log(chunk_outlier_probability + 1e-300)
        )

        # Scatter the responsibilities onto the source cells
        flat_neighbours, flat_responsibilities = neighbours.ravel(), responsibilities.ravel()
        repeated_targets = np.repeat(targets, n_neighbours, 0)
        matched_mass += np.bincount(flat_neighbours, flat_responsibilities, n_source)
        matched_sum[:, 0] += np.bincount(flat_neighbours, flat_responsibilities * repeated_targets[:, 0], n_source)
        matched_sum[:, 1] += np.bincount(flat_neighbours, flat_responsibilities * repeated_targets[:, 1], n_source)
        matched_square_sum += np.bincount(
            flat_neighbours, flat_responsibilities * (repeated_targets ** 2).sum(1), n_source
        )
        label_noise_mass += float((responsibilities * (label_noise / label_ratio)).sum())

        if return_pairs:
            all_neighbours.append(neighbours)
            all_responsibilities.append(responsibilities)

    statistics = dict(
        matched_mass=matched_mass,
        matched_sum=matched_sum,
        matched_square_sum=matched_square_sum,
        outlier_probability=outlier_probability,
        label_noise_mass=label_noise_mass,
        log_likelihood=float(log_evidence.sum()),
        gain=float((log_evidence - log_outlier_density).mean()),
        entropy=entropy,
    )
    if return_pairs:
        statistics["neighbours"] = np.concatenate(all_neighbours, 0)
        statistics["responsibilities"] = np.concatenate(all_responsibilities, 0)
    return statistics
