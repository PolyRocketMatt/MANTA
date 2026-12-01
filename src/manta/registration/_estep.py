"""
E-step of the stage-B point likelihood (NumPy reference implementations).
 
Model
    Every target cell j is generated either by one warped source cell i (a Gaussian of width ``sigma`` around the
    warped position phi_i) or by a uniform outlier component with weight ``outlier_weight``. The prior weight of
    source cell i is scaled by its positional confidence ``source_weights[i]`` and by the domain likelihood ratio
 
        g_ij = label_noise + (1 - label_noise) * sum_k R_ik * S_jk / pi_k,
 
    where R and S are the soft domain posteriors of source and target cells and pi the pooled domain frequencies.
 
Output (sufficient statistics of the responsibilities q_ij)
    n   (N_A,)    matched mass of every source cell,              n_i = sum_j q_ij
    m   (N_A, 2)  responsibility-weighted sum of target positions, m_i = sum_j q_ij y_j
    q   (N_A,)    responsibility-weighted sum of squared norms,    q_i = sum_j q_ij |y_j|^2
    P0  (N_B,)    outlier probability of every target cell
 
The sums over candidate correspondences are evaluated either on a particle mesh (:func:`_estep_mesh`) or over the
k nearest warped source cells of every target cell (:func:`_estep_knn`). Backends may provide accelerated versions
of :func:`_estep_knn` (see :meth:`manta.backend.Backend.estep_knn`).
"""
from typing import Any
 
import numpy as np
from scipy.spatial import cKDTree  # type: ignore[reportAttributeAccessIssue]
from scipy.special import logsumexp
 
from ..core.mesh import Mesh
 
 
def _estep_mesh(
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
    pixel_size: float,
) -> dict[str, Any]:
    """
    Particle-mesh E-step (sufficient statistics only; the N_B x N_A matrix is never formed).
 
    Parameters
    ----------
    warped_source : (N_A, 2) warped source positions phi_i.
    source_weights : (N_A,) positional confidence omega_i of the source cells.
    source_posteriors, target_posteriors : (N_A, K), (N_B, K) soft domain posteriors R and S.
    domain_frequencies : (K,) pooled domain frequencies pi.
    target_coords : (N_B, 2) target positions y_j.
    sigma : kernel width.
    outlier_weight : mixture weight w of the uniform outlier component.
    label_noise : probability nu that domain labels carry no information.
    target_area : area of the target tissue (density of the outlier component).
    pixel_size : mesh spacing.
    """
    n_source, n_domains = source_posteriors.shape
    mesh = Mesh.covering([warped_source, target_coords], pixel_size, pad=4.0 * sigma)
    source_prior = (1.0 - outlier_weight) / n_source
 
    # Gaussian sums of the weighted source posteriors around every target cell
    kernel_sums = np.maximum(
        mesh.kernel_sum(warped_source, source_weights[:, None] * source_posteriors, target_coords, sigma), 0.0
    )
    inlier_density = source_prior * (
        label_noise * kernel_sums.sum(1)
        + (1.0 - label_noise) * (kernel_sums * target_posteriors / domain_frequencies).sum(1)
    )
    outlier_density = outlier_weight / target_area
    total_density = inlier_density + outlier_density
 
    # Back-project 1/density (and its first and second moments in y) onto the source cells
    inverse_density = np.concatenate(
        [1.0 / total_density[:, None], target_posteriors / domain_frequencies / total_density[:, None]], 1
    )
    moments = np.concatenate(
        [
            inverse_density,
            inverse_density * target_coords[:, [0]],
            inverse_density * target_coords[:, [1]],
            inverse_density * (target_coords ** 2).sum(1)[:, None],
        ],
        1,
    )
    back_projected = mesh.kernel_sum(target_coords, moments, warped_source, sigma).reshape(n_source, 4, n_domains + 1)
 
    # Combine the label-free and the domain-specific parts
    label_coefficients = np.concatenate(
        [np.full((n_source, 1), label_noise), (1.0 - label_noise) * source_posteriors], 1
    )
    stats = source_prior * source_weights[:, None] * (back_projected * label_coefficients[:, None, :]).sum(2)
 
    return dict(
        n=np.maximum(stats[:, 0], 0),
        m=stats[:, 1:3],
        q=stats[:, 3],
        P0=outlier_density / total_density,
        nu_mass=float((source_prior * source_weights * label_noise * back_projected[:, 0, 0]).sum()),
        loglik=float(np.log(total_density).sum()),
        gain=float(np.log(total_density / outlier_density).mean()),
        entropy=np.full(len(target_coords), np.nan),
        mode="mesh",
    )
 
 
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
    k: int,
    return_pairs: bool = False,
    chunk: int = 20000,
) -> dict[str, Any]:
    """
    Sparse E-step: every target cell considers its k nearest warped source cells and the outlier component.
 
    Parameters are as in :func:`_estep_mesh`; ``k`` is the number of candidate source cells per target cell and
    ``chunk`` the number of target cells processed at once. With ``return_pairs`` the candidate indices (``idx``,
    (N_B, k)) and their responsibilities (``P``, (N_B, k)) are returned as well.
    """
    n_source = len(warped_source)
    k = int(min(k, n_source))
    tree = cKDTree(warped_source)
 
    # Log prior of one source component (including the Gaussian normaliser) and log density of the outlier
    log_source_prior = np.log((1.0 - outlier_weight) / n_source) - np.log(2 * np.pi * sigma ** 2)
    log_outlier_density = np.log(outlier_weight / target_area)
 
    # Accumulators
    matched_mass = np.zeros(n_source)
    matched_sum = np.zeros((n_source, 2))
    matched_square_sum = np.zeros(n_source)
    outlier_prob = np.empty(len(target_coords))
    entropy = np.empty(len(target_coords))
    log_evidence = np.empty(len(target_coords))
    label_noise_mass = 0.0
    posterior_ratio = target_posteriors / domain_frequencies
    all_neighbours, all_responsibilities = [], []
 
    for start in range(0, len(target_coords), chunk):
        targets = target_coords[start:start + chunk]
        distances, neighbours = tree.query(targets, k)
        if k == 1:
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
        responsibilities = np.exp(log_joint - chunk_log_evidence[:, None]) # type: ignore
        chunk_outlier_prob = np.exp(log_outlier_density - chunk_log_evidence)
 
        outlier_prob[start:start + chunk] = chunk_outlier_prob
        log_evidence[start:start + chunk] = chunk_log_evidence
        entropy[start:start + chunk] = (
            -(responsibilities * np.log(responsibilities + 1e-300)).sum(1)
            - chunk_outlier_prob * np.log(chunk_outlier_prob + 1e-300)
        )
 
        # Scatter the responsibilities onto the source cells
        flat_neighbours, flat_responsibilities = neighbours.ravel(), responsibilities.ravel()
        repeated_targets = np.repeat(targets, k, 0)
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
 
    out = dict(
        n=matched_mass,
        m=matched_sum,
        q=matched_square_sum,
        P0=outlier_prob,
        nu_mass=label_noise_mass,
        loglik=float(log_evidence.sum()),
        gain=float((log_evidence - log_outlier_density).mean()),
        entropy=entropy,
        mode="knn",
    )
    if return_pairs:
        out["idx"] = np.concatenate(all_neighbours, 0)
        out["P"] = np.concatenate(all_responsibilities, 0)
    return out