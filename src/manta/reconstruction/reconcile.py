"""Registration of section pairs in both directions, and reconciliation of the two results per pair."""
from __future__ import annotations

from dataclasses import dataclass, field
from joblib import Parallel, delayed
from typing import Literal

import numpy as np

from scipy.linalg import LinAlgError, cho_factor, cho_solve
from tqdm.auto import tqdm

from ..backend import Backend, get_backend
from ..config import PairwiseConfig
from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ..registration._common import _stack_coefficients, _unstack_coefficients
from ..registration._checks import _warn, _without_warnings
from ..registration.pairwise_non_rigid import align_non_rigid
from ..registration.pairwise_rigid import align_rigid


__all__ = ["PairConstraint", "align_bidirectional", "reconcile_pairs"]

ReconciliationMode = Literal["consensus", "product", "forward", "backward"]


@dataclass
class PairConstraint:
    """
    Gaussian constraint of one section pair (source, target) on v_target - v_source, used by the assembly.

    Provides the fields of :class:`~manta.NonRigidAlignment` that
    :func:`~manta.reconstruction.stack.assemble` needs.

    Attributes
    ----------
    posterior_lattice : Lattice
        Lattice of the posterior.
    posterior_coefficients : (n_control, 2) array
        Mode of the displacement field.
    information : (2 * n_control, 2 * n_control) array
        Information matrix of the data, x-components first.
    prior_gradient : (2 * n_control,) array
        Gradient of the pairwise prior at the mode.
    dof : float
        Effective number of parameters determined by the data.
    mode : str
        How the constraint was obtained: "consensus", "product", "forward" or "backward".
    inverse_consistency : float
        Rms disagreement between the forward and the inverted backward field over the source cells, in the units of
        the coordinates (NaN if only one direction was used).
    relative_inconsistency : float
        ``inverse_consistency`` divided by the rms of the forward displacement.
    diagnostics : dict
        Scores and outlier weights of the two directions.
    """

    posterior_lattice: Lattice
    posterior_coefficients: np.ndarray
    information: np.ndarray
    prior_gradient: np.ndarray
    dof: float
    mode: str
    inverse_consistency: float = float("nan")
    relative_inconsistency: float = float("nan")
    diagnostics: dict = field(default_factory=dict)

    @property
    def stacked_coefficients(self) -> np.ndarray:
        """``posterior_coefficients`` as a (2 * n_control,) vector, x-components first."""
        return _stack_coefficients(self.posterior_coefficients)


def _common_frame(coords: list, config: PairwiseConfig):
    """Initial lattice and extent shared by all pairs of a stack."""
    all_points = np.concatenate(coords, 0)
    lower, upper = all_points.min(0), all_points.max(0)
    extent = float((upper - lower).max())
    lattice = Lattice.from_bounds(lower - 0.05 * extent, upper + 0.05 * extent, config.lattice_start * extent)
    return lattice, extent


def _pair_list(n_sections: int, skip: int, direction: str) -> list[tuple[int, int]]:
    """(source, target) section pairs: neighbours up to distance skip + 1, forward (source < target) or backward."""
    pairs = []
    for k in range(n_sections):
        for step in range(1, skip + 2):
            neighbour = k + step
            if neighbour >= n_sections:
                break
            pairs.append((k, neighbour) if direction == "forward" else (neighbour, k))
    return pairs


def _align_pair(coords: list, embeddings: list, posteriors: list | None, domain_frequencies, memberships, source: int, target: int,
                config: PairwiseConfig, lattice: Lattice, extent: float, spacing: float, backend: Backend | str | None):
    """
    Rigid and then non-rigid registration of one section pair of a stack, in the frame shared by all pairs.

    Warnings are left to the caller; the messages of both steps are in ``failures`` of the returned
    :class:`~manta.NonRigidAlignment`. The rigid transform is not part of the result.
    """
    with _without_warnings():
        rigid_alignment = align_rigid(coords[source], coords[target], embeddings[source], embeddings[target], config, verbose=False)
        result = align_non_rigid(rigid_alignment.source_transformed, coords[target],
                                 posteriors[source] if posteriors is not None else None,
                                 posteriors[target] if posteriors is not None else None,
                                 domain_frequencies, memberships, config, lattice=lattice, extent=extent,  # type: ignore
                                 transform=None, spacing=spacing, backend=backend, verbose=False)
    result.failures[:0] = rigid_alignment.failures
    return result


def align_bidirectional(
    coords: list[np.ndarray],
    embeddings: list[np.ndarray],
    posteriors: list[np.ndarray] | None = None,
    domain_frequencies: np.ndarray | None = None,
    memberships: list[np.ndarray] | None = None,
    skip: int = 1,
    config: PairwiseConfig | None = None,
    backend: Backend | str | None = None,
    n_jobs: int = 1,
    verbose: bool = True,
) -> tuple[dict, dict]:
    """
    Register every section and its neighbours in both directions.

    Every pair is aligned rigidly and then non-rigidly. The rigid transform is not part of the returned results.

    Parameters
    ----------
    coords : list of (n_cells, 2) arrays
        Cell positions of every section, ordered by z and in one rigid frame.
    embeddings : list of (n_cells, n_features) arrays
        Joint embedding of the cells, used by the rigid alignment.
    posteriors : list of (n_cells, n_domains) arrays, optional
        Domain posteriors of the cells. If given, ``domain_frequencies`` is needed too.
    domain_frequencies : (n_domains,) array, optional
        Pooled domain frequencies.
    memberships : list of (n_domains, n_level_domains) arrays, optional
        Merge matrices of the domain hierarchy, coarse to fine.
    skip : int
        Number of sections that a pair may skip: 0 registers adjacent sections only, 1 also next-but-one sections.
    config : PairwiseConfig, optional
        Configuration of the registrations.
    backend : Backend or str, optional
        Compute backend of the registrations (default: the global backend).
    n_jobs : int
        Number of parallel worker processes; 1 runs the registrations one after the other.
    verbose : bool
        Show a progress bar.

    Returns
    -------
    forward : dict
        ``{(source, target): NonRigidAlignment}`` with source < target.
    backward : dict
        ``{(source, target): NonRigidAlignment}`` with source > target.
    """
    config = config or PairwiseConfig()
    backend = get_backend(backend)      # resolved here: worker processes do not see the default of set_backend
    n_sections = len(coords)
    lattice, extent = _common_frame(coords, config)
    spacing = float(np.median([median_spacing(section_coords) for section_coords in coords]))
    jobs = _pair_list(n_sections, skip, "forward") + _pair_list(n_sections, skip, "backward")

    def run(pair):
        # Parallel results arrive in the order of completion
        return pair, _align_pair(coords, embeddings, posteriors, domain_frequencies, memberships, *pair, config, lattice, extent,
                                 spacing, backend)

    if n_jobs == 1:
        results = dict(run(pair) for pair in tqdm(jobs, desc="Registering pairs (both directions)", disable=not verbose))
    else:
        with Parallel(n_jobs=n_jobs, return_as="generator_unordered") as parallel:
            results = dict(
                tqdm(
                    parallel(delayed(run)(pair) for pair in jobs),
                    total=len(jobs),
                    desc="Registering pairs (both directions)",
                    disable=not verbose,
                )
            )

    for source, target in jobs:
        _warn(results[source, target].failures, f" of section {source} to section {target}")

    forward = {pair: results[pair] for pair in jobs if pair[0] < pair[1]}
    backward = {pair: results[pair] for pair in jobs if pair[0] > pair[1]}
    return forward, backward


def _constraint_from_result(result, mode: str, sign: float = 1.0) -> PairConstraint:
    """One-directional constraint; ``sign=-1`` turns a backward result into a constraint on the forward pair."""
    return PairConstraint(
        posterior_lattice=result.posterior_lattice,
        posterior_coefficients=sign * result.posterior_coefficients,
        information=result.information,
        prior_gradient=sign * result.prior_gradient,
        dof=float(result.dof),
        mode=mode,
    )


def _inverse_consistency(forward, backward) -> tuple[float, float]:
    """Rms of forward + backward displacement over the forward source cells: absolute, and relative to the forward one."""
    lattice = forward.posterior_lattice
    points = forward.source_coords
    forward_displacement = lattice.displacement(points, forward.posterior_coefficients)
    residual = forward_displacement + lattice.displacement(points, backward.posterior_coefficients)
    absolute = float(np.sqrt((residual ** 2).sum(1).mean()))
    scale = float(np.sqrt((forward_displacement ** 2).sum(1).mean()))
    return absolute, absolute / max(scale, 1e-12)


def _posterior_precision(result) -> np.ndarray:
    """Posterior precision I + Q of a pairwise result (inverse of its posterior covariance)."""
    factor = cho_factor(0.5 * (result.posterior_covariance + result.posterior_covariance.T), lower=True)
    precision = cho_solve(factor, np.eye(len(result.posterior_covariance)))
    return 0.5 * (precision + precision.T)


def _combine(forward, backward, weight: float, mode: str) -> PairConstraint:
    """
    Tempered product of the forward and the inverted backward Gaussian summaries of one section pair.

    With the information I (``information``), the mode theta (``stacked_coefficients``), the prior gradient g
    (``prior_gradient``), the linear term b = I theta + g and w = ``weight``, the data term seen by the stack is
    exact: I_c = w (I_f + I_b) and b_c = w (b_f - b_b). The combined mode is the precision-weighted average
    theta_c = (w (L_f + L_b))^-1 b_c, with L = I + Q the full posterior precision of each direction; including the
    pairwise prior Q keeps directions without data information (control points outside the tissue) well defined.
    The prior gradient is then g_c = b_c - I_c theta_c, so that I_c theta_c + g_c = b_c.
    """
    information = weight * (forward.information + backward.information)
    linear_forward = forward.information @ forward.stacked_coefficients + forward.prior_gradient
    linear_backward = backward.information @ backward.stacked_coefficients + backward.prior_gradient
    linear = weight * (linear_forward - linear_backward)

    # Mode from the combined posterior precision (full rank thanks to the pairwise priors)
    posterior_precision = weight * (_posterior_precision(forward) + _posterior_precision(backward))
    try:
        stacked_coefficients = cho_solve(cho_factor(posterior_precision, lower=True), linear)
    except LinAlgError:
        stacked_coefficients = np.linalg.lstsq(posterior_precision, linear, rcond=None)[0]

    absolute, relative = _inverse_consistency(forward, backward)
    return PairConstraint(
        posterior_lattice=forward.posterior_lattice,
        posterior_coefficients=_unstack_coefficients(stacked_coefficients),
        information=information,
        prior_gradient=linear - information @ stacked_coefficients,
        dof=float(weight * (forward.dof + backward.dof)),
        mode=mode,
        inverse_consistency=absolute,
        relative_inconsistency=relative,
        diagnostics=dict(forward_score=float(forward.score), backward_score=float(backward.score),
                         forward_outliers=float(forward.outlier_weight), backward_outliers=float(backward.outlier_weight)),
    )


def reconcile_pairs(forward: dict, backward: dict, mode: ReconciliationMode = "consensus") -> dict:
    """
    Merge forward and backward registrations into one constraint per section pair.

    Parameters
    ----------
    forward : dict
        ``{(source, target): NonRigidAlignment}`` with source < target.
    backward : dict
        ``{(source, target): NonRigidAlignment}`` with source > target.
    mode : {"consensus", "product", "forward", "backward"}
        "consensus" multiplies the two posteriors with weight 1/2 each, "product" with weight 1 each. "forward" and
        "backward" use one direction only. A pair that was registered in one direction only always uses that one.

    Returns
    -------
    dict
        ``{(source, target): PairConstraint}`` with source < target.

    Raises
    ------
    ValueError
        If the mode is unknown.
    """
    if mode not in ("consensus", "product", "forward", "backward"):
        raise ValueError(f"unknown mode {mode!r}")
    weight = 0.5 if mode == "consensus" else 1.0
    constraints = {}
    for source, target in sorted(set(forward) | {(target, source) for source, target in backward}):
        forward_result, backward_result = forward.get((source, target)), backward.get((target, source))

        # Single direction requested or available
        if mode == "forward" or backward_result is None:
            if forward_result is not None:
                constraints[(source, target)] = _constraint_from_result(forward_result, "forward")
                continue
        if mode == "backward" or forward_result is None:
            constraints[(source, target)] = _constraint_from_result(backward_result, "backward", sign=-1.0)
            continue

        # Both directions: tempered product
        constraints[(source, target)] = _combine(forward_result, backward_result, weight, mode)
    return constraints
