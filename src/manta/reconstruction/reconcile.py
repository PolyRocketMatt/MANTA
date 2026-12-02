"""
Bidirectional reconstruction: reconcile forward (k -> l) and backward (l -> k) registrations into one 3D stack.

Why a backward pass
    A pairwise registration is one-sided: the field lives on the source cells, outliers (missing tissue) are only
    modelled in the target, and the prior pulls the source-side field towards zero. Registering k -> l and l -> k
    therefore gives two estimates of the same relative deformation whose one-sided biases differ. With only forward
    pairs, a bias that has the same sign for every pair adds up along the stack and bends (or straightens) the
    reconstruction: the banana effect. Combining both directions cancels the asymmetric part to first order and the
    disagreement between the two directions (inverse inconsistency) becomes a per-pair reliability diagnostic.

What it cannot fix
    A deformation that is smooth along z (a genuine bend, or a slowly accumulating distortion shared by all
    sections) is not identifiable from section-to-section comparisons alone, in either direction. In the stack
    model it is attributed to anatomy (smooth in z) and kept; removing it requires an external reference
    (blockface images, an atlas, fiducials).

How the two directions are combined
    Both registrations of a section pair are Gaussian summaries (information I, mode theta, prior gradient g,
    linear term b = I theta + g) of the same unknown v_l - v_k. The backward result constrains v_k - v_l, i.e.
    -(v_l - v_k), so its mode, prior gradient and linear term change sign and its information stays the same.
    Because both summaries come from the same two sections, simply multiplying them would count the data twice; the
    default ``"consensus"`` mode therefore tempers each by 1/2 (a power posterior):

        I_c = (I_f + I_b) / 2,     b_c = (b_f - b_b) / 2,
        theta_c = ((L_f + L_b) / 2)^-1 b_c   (L = I + Q, posterior precisions),   g_c = b_c - I_c theta_c.

    ``"product"`` uses full weights (treats the two directions as independent; over-confident) and ``"forward"`` /
    ``"backward"`` keep a single direction (for comparisons). The reconciled constraints go through the usual stack
    assembly (:func:`assemble`), which separates artefacts (independent across sections) from anatomy (smooth in z).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from tqdm.auto import tqdm

from ..config import PairwiseConfig, StackConfig
from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ..registration._common import _stack_theta, _unstack_theta
from ..registration.pairwise_non_rigid import align_non_rigid
from .stack import StackResult, assemble

__all__ = ["PairConstraint", "register_bidirectional", "reconcile_pairs", "reconstruct_bidirectional"]

ReconcileMode = Literal["consensus", "product", "forward", "backward"]


@dataclass
class PairConstraint:
    """
    Gaussian constraint on v_l - v_k used by :func:`assemble` (same fields as a pairwise result needs to provide).

    ``post_theta`` (P, 2) is the mode on ``post_lattice``, ``info`` (2P, 2P) the information matrix, ``prior_grad``
    (2P,) the gradient of the pairwise prior at the mode and ``dof`` the effective number of data-determined
    parameters. ``inverse_consistency_um`` is the rms disagreement between the forward and the inverted backward
    field over the source cells (NaN if only one direction was available).
    """

    post_lattice: Lattice
    post_theta: np.ndarray
    info: np.ndarray
    prior_grad: np.ndarray
    dof: float
    mode: str
    inverse_consistency_um: float = float("nan")
    relative_inconsistency: float = float("nan")
    diagnostics: dict = field(default_factory=dict)

    @property
    def theta_stacked(self) -> np.ndarray:
        return _stack_theta(self.post_theta)


def _common_frame(coords: list, cfg: PairwiseConfig):
    """Initial lattice and extent shared by all pairs of a stack."""
    all_points = np.concatenate(coords, 0)
    lower, upper = all_points.min(0), all_points.max(0)
    extent = float((upper - lower).max())
    lattice = Lattice.from_bounds(lower - 0.05 * extent, upper + 0.05 * extent, cfg.lattice_start * extent)
    return lattice, extent


def _pair_list(n_sections: int, skip: int, direction: str) -> list[tuple[int, int]]:
    """(source, target) section pairs: neighbours up to distance skip + 1, forward (k < l) or backward (k > l)."""
    pairs = []
    for k in range(n_sections):
        for step in range(1, skip + 2):
            l = k + step
            if l >= n_sections:
                break
            pairs.append((k, l) if direction == "forward" else (l, k))
    return pairs


def register_bidirectional(
    coords: list,
    posteriors: list | None = None,
    domain_frequencies: np.ndarray | None = None,
    memberships: list | None = None,
    skip: int = 1,
    config: PairwiseConfig | None = None,
    backend=None,
    n_jobs: int = 1,
    verbose: bool = False,
) -> tuple[dict, dict]:
    """
    Register every section onto its neighbours in both directions.

    Parameters
    ----------
    coords : list of (N_k, 2) arrays, ordered by z (rigidly pre-aligned).
    posteriors : list of (N_k, K) soft domain posteriors (optional), with ``domain_frequencies`` (K,) and the
        hierarchy ``memberships``.
    skip : 0 = adjacent pairs only, 1 = also next-but-one, ...
    config : :class:`PairwiseConfig` used for all pairs.
    backend : compute backend for the registrations.
    n_jobs : number of parallel worker processes (joblib); 1 = sequential.
    verbose : show a progress bar.

    Returns
    -------
    forward : {(k, l): NonRigidAlignment} with k < l (source k, target l)
    backward : {(l, k): NonRigidAlignment} with l > k (source l, target k)
    """
    cfg = config or PairwiseConfig()
    n_sections = len(coords)
    lattice, extent = _common_frame(coords, cfg)
    spacing = float(np.median([median_spacing(c) for c in coords]))
    jobs = _pair_list(n_sections, skip, "forward") + _pair_list(n_sections, skip, "backward")

    def run(pair):
        source, target = pair
        source_posteriors = posteriors[source] if posteriors is not None else None
        target_posteriors = posteriors[target] if posteriors is not None else None
        return align_non_rigid(coords[source], coords[target], source_posteriors, target_posteriors,
                               domain_frequencies, memberships, cfg, lattice=lattice, extent=extent,
                               spacing=spacing, backend=backend)

    if n_jobs == 1:
        results = [run(pair) for pair in tqdm(jobs, desc="Registering pairs (both directions)", disable=not verbose)]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs)(
            delayed(run)(pair) for pair in tqdm(jobs, desc="Registering pairs (both directions)", disable=not verbose)
        )

    forward = {pair: result for pair, result in zip(jobs, results) if pair[0] < pair[1]}
    backward = {pair: result for pair, result in zip(jobs, results) if pair[0] > pair[1]}
    return forward, backward


def _constraint_from_result(result, mode: str, sign: float = 1.0) -> PairConstraint:
    """One-directional constraint; ``sign=-1`` expresses a backward result l -> k as a constraint on v_l - v_k."""
    return PairConstraint(
        post_lattice=result.post_lattice,
        post_theta=sign * result.post_theta,
        info=result.info,
        prior_grad=sign * result.prior_grad,
        dof=float(result.dof),
        mode=mode,
    )


def _inverse_consistency(forward, backward) -> tuple[float, float]:
    """rms of forward + backward displacement over the forward source cells (absolute in um, and relative)."""
    lattice = forward.post_lattice
    points = forward.source_coords
    forward_displacement = lattice.displacement(points, forward.post_theta)
    residual = forward_displacement + lattice.displacement(points, backward.post_theta)
    absolute = float(np.sqrt((residual ** 2).sum(1).mean()))
    scale = float(np.sqrt((forward_displacement ** 2).sum(1).mean()))
    return absolute, absolute / max(scale, 1e-12)


def _posterior_precision(result) -> np.ndarray:
    """Posterior precision I + Q of a pairwise result (inverse of its posterior covariance)."""
    factor = cho_factor(0.5 * (result.Sigma + result.Sigma.T), lower=True)
    precision = cho_solve(factor, np.eye(len(result.Sigma)))
    return 0.5 * (precision + precision.T)


def _combine(forward, backward, weight: float, mode: str) -> PairConstraint:
    """
    Tempered product of the forward and the inverted backward Gaussian summaries of one section pair.

    The data term seen by the stack is exact: information I_c = w (I_f + I_b) and linear term
    b_c = w (b_f - b_b) with b = I theta + g. The combined mode is the posterior-precision weighted average
    theta_c = (w (L_f + L_b))^-1 b_c, with L = I + Q the full posterior precision of each direction; including the
    pairwise prior keeps directions without data information (control points outside the tissue) well defined.
    The prior gradient is then g_c = b_c - I_c theta_c, so that I_c theta_c + g_c = b_c.
    """
    info = weight * (forward.info + backward.info)
    linear_forward = forward.info @ forward.theta_stacked + forward.prior_grad
    linear_backward = backward.info @ backward.theta_stacked + backward.prior_grad
    linear = weight * (linear_forward - linear_backward)

    # Mode from the combined posterior precision (full rank thanks to the pairwise priors)
    posterior_precision = weight * (_posterior_precision(forward) + _posterior_precision(backward))
    try:
        theta = cho_solve(cho_factor(posterior_precision, lower=True), linear)
    except LinAlgError:
        theta = np.linalg.lstsq(posterior_precision, linear, rcond=None)[0]

    absolute, relative = _inverse_consistency(forward, backward)
    return PairConstraint(
        post_lattice=forward.post_lattice,
        post_theta=_unstack_theta(theta),
        info=info,
        prior_grad=linear - info @ theta,
        dof=float(weight * (forward.dof + backward.dof)),
        mode=mode,
        inverse_consistency_um=absolute,
        relative_inconsistency=relative,
        diagnostics=dict(forward_score=float(forward.score), backward_score=float(backward.score),
                         forward_outliers=float(forward.w), backward_outliers=float(backward.w)),
    )


def reconcile_pairs(forward: dict, backward: dict, mode: ReconcileMode = "consensus") -> dict:
    """
    Merge forward and backward registrations into one constraint per section pair.

    Parameters
    ----------
    forward : {(k, l): result} with k < l.
    backward : {(l, k): result} with l > k.
    mode : "consensus" (default; tempered product, weights 1/2), "product" (weights 1), "forward" or "backward"
        (one direction only).

    Returns
    -------
    {(k, l): PairConstraint} with k < l, ready for :func:`assemble`.
    """
    if mode not in ("consensus", "product", "forward", "backward"):
        raise ValueError(f"unknown mode {mode!r}")
    weight = 0.5 if mode == "consensus" else 1.0
    constraints = {}
    for k, l in sorted(set(forward) | {(b, a) for a, b in backward}):
        forward_result, backward_result = forward.get((k, l)), backward.get((l, k))

        # Single direction requested or available
        if mode == "forward" or backward_result is None:
            if forward_result is not None:
                constraints[(k, l)] = _constraint_from_result(forward_result, "forward")
                continue
        if mode == "backward" or forward_result is None:
            constraints[(k, l)] = _constraint_from_result(backward_result, "backward", sign=-1.0)
            continue

        # Both directions: tempered product
        constraints[(k, l)] = _combine(forward_result, backward_result, weight, mode)
    return constraints


def reconstruct_bidirectional(
    coords: list,
    z,
    posteriors: list | None = None,
    domain_frequencies: np.ndarray | None = None,
    memberships: list | None = None,
    skip: int = 1,
    mode: ReconcileMode = "consensus",
    pair_config: PairwiseConfig | None = None,
    stack_config: StackConfig | None = None,
    backend=None,
    n_jobs: int = 1,
    verbose: bool = False,
    pairs: tuple[dict, dict] | None = None,
) -> tuple[StackResult, dict, dict]:
    """
    One 3D reconstruction from forward and backward pairwise registrations.

    Parameters
    ----------
    coords, z : per-section (N_k, 2) coordinates (rigidly pre-aligned) and section positions (increasing).
    posteriors, domain_frequencies, memberships : shared domain model (optional).
    skip : neighbour distance beyond adjacent sections (1 = pairs k <-> k+1 and k <-> k+2).
    mode : how the two directions are combined (see :func:`reconcile_pairs`).
    pair_config, stack_config : configurations of the registrations and of the assembly.
    backend, n_jobs, verbose : compute backend, parallel workers and progress output.
    pairs : optional precomputed ``(forward, backward)`` registrations (e.g. to compare modes without
        re-registering).

    Returns
    -------
    stack : :class:`StackResult` (``stack.aligned(k, coords[k])`` gives the corrected cells of section k)
    constraints : {(k, l): PairConstraint} that entered the assembly (with inverse-consistency diagnostics)
    registrations : {"forward": ..., "backward": ...} the raw pairwise results
    """
    z = np.asarray(z, float)
    if len(z) > 1 and not np.all(np.diff(z) > 0):
        raise ValueError("sections must be ordered with strictly increasing z")

    # Registrations in both directions (or reuse)
    if pairs is None:
        forward, backward = register_bidirectional(coords, posteriors, domain_frequencies, memberships, skip,
                                                   pair_config, backend, n_jobs, verbose)
    else:
        forward, backward = pairs

    # One constraint per section pair, then the usual artefact / anatomy assembly
    constraints = reconcile_pairs(forward, backward, mode)
    extent = _common_frame(coords, pair_config or PairwiseConfig())[1]
    stack = assemble(coords, z, constraints, stack_config, extent=extent, verbose=verbose)
    return stack, constraints, dict(forward=forward, backward=backward)