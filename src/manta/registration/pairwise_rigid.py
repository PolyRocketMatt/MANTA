from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from tqdm import tqdm

from .result import RigidAlignment
from ..config import PairwiseConfig
from ..utils import check_random_state


def _apply_transform(
    coords: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    s: float
) -> np.ndarray:
    pts = np.asarray(coords, dtype=float)
    return (s * (R @ pts.T)).T + t


def _bin_sizes(source: np.ndarray, target: np.ndarray, cfg: PairwiseConfig) -> list[float]:
    """
    Bin sizes of the rigid passes, coarse to fine: ``cfg.scales``, or 1/4, 1/8 and 1/16 of the tissue extent.

    The extent is the larger bounding-box side of the two sections, each measured on its own because the sections
    can be far apart before the alignment.
    """
    if cfg.scales is not None:
        return sorted(cfg.scales, reverse=True)
    extent = max(float(np.ptp(points, axis=0).max()) for points in (source, target))
    return [extent / 4, extent / 8, extent / 16]


def _voxelize(
    coords: np.ndarray,
    bin_size: float
) -> tuple[np.ndarray, np.ndarray]:
    origin = coords.min(axis=0)
    voxel_idx = np.floor((coords - origin) / bin_size).astype(np.int64)
    
    return voxel_idx, origin


def _aggregate(
    coords: np.ndarray,
    X: np.ndarray,
    bin_size: float,
    cfg: PairwiseConfig
) -> dict[str, Any]:
    voxel_idx, origin = _voxelize(coords, bin_size)
    keys, inverse, counts = np.unique(voxel_idx, axis=0, return_inverse=True, return_counts=True)
    n_voxels = keys.shape[0]

    expr_sum = np.zeros((n_voxels, X.shape[1]))
    coords_sum = np.zeros((n_voxels, coords.shape[1]))

    np.add.at(expr_sum, inverse, X)
    np.add.at(coords_sum, inverse, coords)

    expr_mean = expr_sum / counts[:, None]
    coords_mean = coords_sum / counts[:, None]

    mask = counts >= cfg.min_bin_points

    return {
        "keys": keys[mask],
        "X": expr_mean[mask],
        "centroid": coords_mean[mask],
        "counts": counts[mask].astype(float),
        "origin": origin
    }


def _match_voxels(
    source_X: np.ndarray,
    target_X: np.ndarray,
    cfg: PairwiseConfig
) -> tuple[np.ndarray,...]:
    # No voxel with enough cells in one of the sections
    if len(source_X) == 0 or len(target_X) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0)

    # Normalize expression for easy comparison
    src_X = source_X / (np.linalg.norm(source_X, axis=1, keepdims=True) + 1e-12)
    tgt_X = target_X / (np.linalg.norm(target_X, axis=1, keepdims=True) + 1e-12)

    sim = src_X @ tgt_X.T
    src_to_tgt = np.argmax(sim, axis=1)

    if cfg.mutual_match:
        tgt_to_src = np.argmax(sim, axis=0)
        is_mutual = tgt_to_src[src_to_tgt] == np.arange(src_X.shape[0])
        src_idx = np.where(is_mutual)[0]
    else:
        src_idx = np.arange(src_X.shape[0])

    tgt_idx = src_to_tgt[src_idx]
    sims = sim[src_idx, tgt_idx]
    mask = sims >= cfg.min_similarity

    return src_idx[mask], tgt_idx[mask], sims[mask]


def _kabsch_umeyama(
    source: np.ndarray,
    target: np.ndarray,
    cfg: PairwiseConfig,
    weights: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    assert source.shape == target.shape

    N, d = source.shape

    if weights is None:
        w = np.ones(N)
    else:
        w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    mu_src = (w[:, None] * source).sum(axis=0)
    mu_tgt = (w[:, None] * target).sum(axis=0)

    src_c = source - mu_src
    tgt_c = target - mu_tgt

    cov = (tgt_c * w[:, None]).T @ src_c
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(d)

    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1

    R = U @ S @ Vt

    if cfg.allow_scaling:
        var_src = (w[:, None] * src_c ** 2).sum()
        s = float(np.trace(np.diag(D) @ S) / var_src) if var_src  > 0 else 1.0
    else:
        s = 1.0

    t = mu_tgt - s * (R @ mu_src)
    return R, t, s
   

@dataclass
class RansacResult:
    R: np.ndarray
    t: np.ndarray
    s: float
    inliers: np.ndarray
    n_iters: int
    threshold: float


def _ransac(
    source: np.ndarray,
    target: np.ndarray,
    bin_size: float,
    cfg: PairwiseConfig,
    weights: Optional[np.ndarray] = None,
) -> RansacResult:
    assert source.shape == target.shape
    
    N, d = source.shape
    generator = check_random_state(cfg.seed)

    min_samples = cfg.ransac_min_samples
    if cfg.ransac_min_samples is None:
        min_samples = d + 1
    if N < min_samples:
        raise ValueError(
            f"need >= {min_samples} correspondences, got {N}"
        )

    if cfg.ransac_threshold is None:
        spread = np.linalg.norm(target - target.mean(axis=0), axis=1)
        threshold = 0.1 * float(np.median(spread)) if np.median(spread) > 0 else 1.0
    else:
        threshold = cfg.ransac_threshold * bin_size

    w_full = np.ones(N) if weights is None else np.asarray(weights, dtype=float)
    best_inliers = None
    best_count = -1

    for _ in range(cfg.ransac_iter):
        sample = generator.choice(N, size=min_samples, replace=False)

        try:
            R, t, s = _kabsch_umeyama(
                source=source[sample],
                target=target[sample],
                cfg=cfg,
                weights=None
            )
        except np.linalg.LinAlgError:
            continue

        pred = _apply_transform(source, R, t, s)
        residuals = np.linalg.norm(pred - target, axis=1)
        inliers = residuals < threshold
        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < min_samples:
        raise RuntimeError(
            f"RANSAC failed to find consistent inlier set."
            f"(best consensus = {best_count}/{N}, need >= {min_samples})"
        )

    R, t, s = _kabsch_umeyama(
        source=source[best_inliers],
        target=target[best_inliers],
        cfg=cfg,
        weights=w_full[best_inliers]
    )

    return RansacResult(
        R=R,
        t=t,
        s=s,
        inliers=best_inliers,
        n_iters=cfg.ransac_iter,
        threshold=threshold
    )


def align_rigid(
    source: np.ndarray,
    target: np.ndarray,
    source_embedding: np.ndarray,
    target_embedding: np.ndarray,
    cfg: PairwiseConfig | None = None,
    verbose: bool = True
) -> RigidAlignment:
    cfg = cfg or PairwiseConfig()
    d: int = int(np.asarray(source.shape[1]))
    R_total = np.eye(d)
    t_total = np.zeros(d)
    s_total = 1.0

    history: list[dict[str, Any]] = []
    last_inlier_pair = None

    for bin_size in tqdm(_bin_sizes(source, target, cfg), desc="Rigid alignment", disable=not verbose):
        # Apply current transform
        src_transformed = _apply_transform(source.copy(), R_total, t_total, s_total)

        # Voxelize (transformed) source/target
        s_agg = _aggregate(src_transformed, source_embedding, bin_size, cfg)
        t_agg = _aggregate(target, target_embedding, bin_size, cfg)

        # Match
        src_idx, tgt_idx, sims = _match_voxels(s_agg["X"], t_agg["X"], cfg)

        if len(src_idx) < d + 1:
            history.append(
                {
                    "scale": bin_size,
                    "status": "skipped; too few matches",
                    "n_matches": int(len(src_idx))
                }
            )
            continue

        src_pts = s_agg["centroid"][src_idx]
        tgt_pts = t_agg["centroid"][tgt_idx]
        match_weights = None
        if cfg.weigh_voxel_count:
            match_weights = np.minimum(s_agg["counts"][src_idx], t_agg["counts"][tgt_idx])

        try:
            result = _ransac(
                source=src_pts,
                target=tgt_pts,
                bin_size=bin_size,
                cfg=cfg,
                weights=match_weights
            )
        except RuntimeError as e:
            result = None
            history.append(
                {
                    "scale": bin_size,
                    "status": f"failed: {e}",
                    "n_matches": int(len(src_idx))
                }
            )

        if result is None:
            continue

        # Compose delta (fit on already-transformed points) onto the running total
        R_total, t_total, s_total = (
            result.R @ R_total,
            result.s * (result.R @ t_total) + result.t,
            result.s * s_total
        )

        last_inlier_pair = (src_pts[result.inliers], tgt_pts[result.inliers])
        history.append(
            {
                "scale": bin_size,
                "status": "ok",
                "n_matches": int(len(src_idx)),
                "n_inliers": int(result.inliers.sum()),
                "inlier_ratio": float(result.inliers.mean()),
                "mean_cosine_sim_inliers": float(sims[result.inliers].mean())
            }
        )

    original_pts = source.copy()
    aligned_pts = _apply_transform(source, R_total, t_total, s_total)

    return RigidAlignment(
        R=R_total,
        t=t_total,
        s=s_total,
        source_original=original_pts,
        source_transformed=aligned_pts,
        history=history,
        last_inlier_pair=last_inlier_pair
    )