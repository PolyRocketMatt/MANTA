"""Reconstruction of a stack: representation, domains, pairwise registrations and assembly."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from tqdm import tqdm

from ..backend import Backend
from ..config import RepresentationConfig, DomainConfig, PairwiseConfig, StackConfig, config_to_dict
from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ..data import Slice
from ..domains import DomainModel
from ..metrics.stack_metrics import correction_smoothness, loso_divergence
from ..preprocessing import JointRepresentation, center, fit_joint_representation
from ..registration import NonRigidAlignment
from ..registration._checks import _warn

from .reconcile import ReconciliationMode, _align_pair, _common_frame, _pair_list, align_bidirectional, reconcile_pairs
from .stack import StackResult, assemble, chain_alignment

__all__ = ["PreparedStack", "Reconstruction", "prepare_stack", "reconstruct", "register_pair", "section_pairs"]


@dataclass
class Reconstruction:
    """
    Output of :func:`manta.reconstruct`.

    Attributes
    ----------
    slices : list of Slice
        The sections, centred unless the stack was prepared beforehand.
    representation : JointRepresentation
        Joint expression model of all sections.
    domains : DomainModel
        Shared domain model.
    pairs : dict
        ``{(source, target): result}`` with source < target, as used by the assembly:
        :class:`~manta.NonRigidAlignment`, or :class:`~manta.reconstruction.reconcile.PairConstraint` if the pairs
        were registered in both directions.
    stack : StackResult
        Posterior of the assembly.
    initial_lattice : Lattice
        Coarsest lattice, shared by all registrations.
    timings : dict
        Seconds spent in the steps ``prepare``, ``pairs`` and ``assemble``, and in ``total``. Steps whose results were
        given take next to no time.
    refined_posteriors : list of (n_cells, n_domains) arrays or None
        Domain posteriors smoothed on the 3D graph of the aligned stack (``refine_domains``).
    final_coords : list of (n_cells, 2) arrays or None
        Aligned positions, if they are not simply those of ``stack`` (``n_refine`` or ``safeguard``).
    stack_input_coords : list of (n_cells, 2) arrays or None
        Coordinates on which ``stack`` was fitted, if they are not those of the slices (``n_refine``).
    safeguard : dict or None
        ``scores`` and ``smooth_fraction`` of the candidates, the ``selected`` one and ``max_smooth_fraction``.
    registrations : dict or None
        The registrations of both directions, ``{"forward": ..., "backward": ...}`` (``bidirectional``).
    """

    slices: list
    representation: JointRepresentation
    domains: DomainModel
    pairs: dict
    stack: StackResult
    initial_lattice: Lattice
    timings: dict = field(default_factory=dict)
    refined_posteriors: list | None = None
    final_coords: list | None = None
    stack_input_coords: list | None = None
    safeguard: dict | None = None
    registrations: dict | None = None

    def aligned(self, section: int) -> np.ndarray:
        """
        Aligned 2D positions of the cells of a section.

        Parameters
        ----------
        section : int
            Index of the section.

        Returns
        -------
        (n_cells, 2) array
        """
        if self.final_coords is not None:
            return self.final_coords[section]
        return self.stack.aligned(section, self.slices[section].coords)

    def xyz(self, section: int) -> np.ndarray:
        """
        Aligned 3D positions of the cells of a section.

        Parameters
        ----------
        section : int
            Index of the section.

        Returns
        -------
        (n_cells, 3) array
        """
        aligned = self.aligned(section)
        return np.c_[aligned, np.full(len(aligned), self.stack.z[section])]

    def all_xyz(self) -> np.ndarray:
        """
        Aligned 3D positions of all cells, with the sections concatenated in order.

        Returns
        -------
        (n_cells_total, 3) array
        """
        return np.concatenate([self.xyz(k) for k in range(len(self.slices))], 0)

    def aligned_sd(self, section: int) -> np.ndarray:
        """
        Posterior standard deviation of the aligned positions of a section.

        Parameters
        ----------
        section : int
            Index of the section.

        Returns
        -------
        (n_cells,) array
            Rms of the two components, in the units of the coordinates. With ``n_refine`` this is the uncertainty of
            the last pass only. If the safeguard selected the input, it still describes the rejected reconstruction, not
            the positions of :meth:`aligned`.
        """
        coords = self.stack_input_coords[section] if self.stack_input_coords is not None else self.slices[section].coords
        return self.stack.aligned_sd(section, coords)

    def chain_aligned(self, section: int, anchor: int | None = None) -> np.ndarray:
        """
        Baseline: a section aligned by adding up the fields of adjacent pairs towards an anchor section.

        Parameters
        ----------
        section : int
            Index of the section.
        anchor : int, optional
            Index of the section that stays in place (default: the middle one).

        Returns
        -------
        (n_cells, 2) array
        """
        corrections = chain_alignment(self.pairs, len(self.slices), anchor)
        coords = self.slices[section].coords
        return coords - self.stack.lattice.displacement(coords, corrections[section])

    def pair_table(self) -> list:
        """
        Diagnostics of every section pair.

        Returns
        -------
        list of dict
            One row per pair, which can be passed to ``pandas.DataFrame``. If the pairs were registered in both
            directions, the rows describe the forward registrations, and ``inverse_consistency`` is the rms
            disagreement of the two directions (NaN otherwise).
        """
        forward = self.registrations["forward"] if self.registrations else self.pairs
        rows = []
        for (source, target), result in sorted(forward.items()):
            constraint = self.pairs.get((source, target))
            rows.append(dict(
                source=source, target=target, score=result.score, sigma=float(np.sqrt(result.kernel_variance)),
                outlier_weight=result.outlier_weight, label_noise=result.label_noise,
                pair_weight=self.stack.pair_weights.get((source, target), np.nan),
                mean_outlier_probability=float(result.outlier_probability.mean()),
                mean_sd=float(result.cell_displacement_sd.mean()), dof=result.dof, design_effect=result.design_effect,
                point_accepted=result.point_accepted,
                inverse_consistency=getattr(constraint, "inverse_consistency", np.nan),
            ))
        return rows


@dataclass
class PreparedStack:
    """
    What all registrations of a stack share: the output of :func:`manta.prepare_stack`.

    It can be pickled, so that the section pairs can be registered in separate processes or jobs.

    Attributes
    ----------
    representation : JointRepresentation
        Joint expression model of all sections.
    embeddings : list of (n_cells, n_features) arrays
        Joint embedding of the cells of every section: PCA, then NMF components.
    domains : DomainModel
        Shared domain model.
    """

    representation: JointRepresentation
    embeddings: list
    domains: DomainModel


def prepare_stack(
    slices: list[Slice],
    representation_config: RepresentationConfig | None = None,
    domain_config: DomainConfig | None = None,
    verbose: bool = True
) -> PreparedStack:
    """
    Centre the slices in place and fit the joint representation and the shared domains.

    Parameters
    ----------
    slices : list of Slice
        Sections ordered by z. Their ``coords`` are replaced by centred ones.
    representation_config : RepresentationConfig, optional
        Configuration of the joint representation.
    domain_config : DomainConfig, optional
        Configuration of the domain model.
    verbose : bool
        Show progress.

    Returns
    -------
    PreparedStack
    """
    center(slices, verbose=verbose)
    representation, embeddings = fit_joint_representation(
        slices, **config_to_dict(representation_config or RepresentationConfig()), verbose=verbose)
    domains = DomainModel(**config_to_dict(domain_config or DomainConfig())).fit(slices, embeddings, verbose=verbose)
    return PreparedStack(representation, [np.concatenate(embedding, axis=1) for embedding in embeddings], domains)


def section_pairs(n_sections: int, skip: int = 1, bidirectional: bool = False) -> list[tuple[int, int]]:
    """
    The (source, target) pairs that :func:`manta.reconstruct` registers.

    Parameters
    ----------
    n_sections : int
        Number of sections.
    skip : int
        Number of sections that a pair may skip.
    bidirectional : bool
        Also list every pair in the opposite direction, after all forward pairs.

    Returns
    -------
    list of (int, int)
    """
    pairs = _pair_list(n_sections, skip, "forward")
    return pairs + _pair_list(n_sections, skip, "backward") if bidirectional else pairs


def register_pair(
    slices: list[Slice],
    prepared: PreparedStack,
    source: int,
    target: int,
    pair_config: PairwiseConfig | None = None,
    backend: Backend | str | None = None,
) -> NonRigidAlignment:
    """
    Register one section pair of a stack, exactly as :func:`manta.reconstruct` does.

    The calls for different pairs do not depend on each other, so they can run in separate processes or jobs. The results
    are passed to :func:`manta.reconstruct` as ``pairs``.

    Parameters
    ----------
    slices : list of Slice
        All sections of the stack, because their common extent defines the lattice. They need the same ``coords`` for
        every pair and for the reconstruction.
    prepared : PreparedStack
        Output of :func:`manta.prepare_stack` for these sections.
    source, target : int
        Indices of the sections, see :func:`manta.section_pairs`.
    pair_config : PairwiseConfig, optional
        Configuration of the registration.
    backend : Backend or str, optional
        Compute backend (default: the global backend).

    Returns
    -------
    NonRigidAlignment
        Relative to a rigid alignment of the pair, which is not part of the result.

    Warns
    -----
    AlignmentWarning
        If the registration shows signs of a failure.
    """
    pair_config = pair_config or PairwiseConfig()
    _check_prepared(slices, prepared)
    coords = [s.coords for s in slices]
    lattice, extent = _common_frame(coords, pair_config)
    result = _align_pair(coords, prepared.embeddings, *_domain_arguments(prepared.domains, len(slices)), source, target,
                         pair_config, lattice, extent, _stack_spacing(coords), backend)
    _warn(result.failures, f" of section {source} to section {target}")
    return result


def _stack_spacing(coords: list) -> float:
    """Median over the sections of their cell spacing."""
    return float(np.median([median_spacing(section_coords) for section_coords in coords]))


def _domain_arguments(domains: DomainModel, n_sections: int) -> tuple:
    """Posteriors of all sections, pooled domain frequencies and merge matrices, as the registrations take them."""
    return ([domains.posteriors(k) for k in range(n_sections)], domains.prior(),
            [domains.membership(level) for level in domains.levels])


def _check_prepared(slices: list[Slice], prepared: PreparedStack) -> None:
    """Raise a ValueError if ``prepared`` belongs to other sections."""
    prepared_cells, n_cells = [len(embedding) for embedding in prepared.embeddings], [s.n_cells for s in slices]
    if prepared_cells != n_cells:
        raise ValueError(f"prepared belongs to other sections: it has {prepared_cells} cells, the slices {n_cells}")


def _check_pairs(pairs: dict, expected: list, coords: list, lattice: Lattice) -> None:
    """Raise a ValueError unless ``pairs`` holds a registration of every expected pair, made with these positions and lattice."""
    missing, unknown = [p for p in expected if p not in pairs], [p for p in pairs if p not in expected]
    if missing or unknown:
        raise ValueError(f"pairs does not fit skip and bidirectional: missing {missing}, not expected {unknown}")
    for (source, target), result in pairs.items():
        name = f"the registration of section {source} to section {target}"
        if result.posterior_lattice is None:
            raise ValueError(f"{name} has no posterior; the assembly needs one (max_posterior_points > 0)")
        if len(result.source_coords) != len(coords[source]) or not np.array_equal(result.target_coords, coords[target]):
            raise ValueError(f"{name} was made with other positions than those of the slices")
        refined = lattice
        while refined.n_control < result.posterior_lattice.n_control:
            refined = refined.refined()
        if refined.shape != result.posterior_lattice.shape or not (
                np.allclose(refined.origin, result.posterior_lattice.origin) and np.isclose(refined.spacing, result.posterior_lattice.spacing)):
            raise ValueError(f"{name} has another lattice than this stack; register all pairs with register_pair and the same pair_config")
    if len({result.posterior_lattice.shape for result in pairs.values()}) > 1:
        raise ValueError("the registrations have posterior lattices of different resolution; use the same pair_config for all pairs")


def reconstruct(
    slices: list[Slice],
    z: np.ndarray | None = None,
    skip: int = 1,
    representation_config: RepresentationConfig | None = None,
    domain_config: DomainConfig | None = None,
    pair_config: PairwiseConfig | None = None,
    stack_config: StackConfig | None = None,
    refine_domains: bool = True,
    verbose: bool = True,
    backend: Backend | str | None = None,
    bidirectional: bool = False,
    reconciliation_mode: ReconciliationMode = "consensus",
    n_jobs: int = 1,
    n_refine: int = 0,
    safeguard: bool = False,
    safeguard_max_smooth: float = 0.5,
    prepared: PreparedStack | None = None,
    pairs: dict | None = None,
) -> Reconstruction:
    """
    Reconstruct a stack of sections in 3D.

    Fits a joint representation and shared domains, registers neighbouring sections, and combines the pairwise
    displacement fields into one correction per section.

    The sections must already share one rigid frame, up to their centres. Every pair is aligned rigidly before the
    non-rigid registration, but this rigid transform is not passed on to the assembly.

    Parameters
    ----------
    slices : list of Slice
        At least two sections ordered by z, in one rigid frame. They are centred in place: the ``coords`` of the given
        slices change.
    z : (n_sections,) array, optional
        Section positions, strictly increasing (default: the ``z`` of the slices).
    skip : int
        Number of sections that a pair may skip: 0 registers adjacent sections only, 1 also next-but-one sections.
    representation_config : RepresentationConfig, optional
        Configuration of the joint representation.
    domain_config : DomainConfig, optional
        Configuration of the domain model.
    pair_config : PairwiseConfig, optional
        Configuration of the pairwise registrations.
    stack_config : StackConfig, optional
        Configuration of the assembly.
    refine_domains : bool
        Smooth the domains again on the 3D graph of the aligned stack.
    verbose : bool
        Show progress.
    backend : Backend or str, optional
        Compute backend of the registrations (default: the global backend).
    bidirectional : bool
        Register every pair in both directions and reconcile the two results, which reduces the bias of one-sided
        registrations.
    reconciliation_mode : {"consensus", "product", "forward", "backward"}
        How the two directions are combined, see :func:`~manta.reconstruction.reconcile.reconcile_pairs`. Only used
        with ``bidirectional``.
    n_jobs : int
        Number of parallel worker processes. Only used with ``bidirectional``.
    n_refine : int
        Number of extra passes that register the pairs again in the corrected frame and repeat the assembly.
    safeguard : bool
        Return either the input or the reconstructed positions, whichever has the lower leave-one-section-out
        divergence. The reconstruction is only eligible if its correction is not mostly smooth along z.
    safeguard_max_smooth : float
        Largest ``smooth_fraction`` of the correction that the safeguard accepts, see
        :func:`~manta.metrics.correction_smoothness`.
    prepared : PreparedStack, optional
        Output of :func:`manta.prepare_stack` for these slices. The representation and the domains are then not fitted
        again, and the slices are used at the positions they have, without centring them.
    pairs : dict, optional
        Registrations made beforehand with :func:`register_pair`, ``{(source, target): NonRigidAlignment}`` for all
        :func:`section_pairs` of this ``skip`` and ``bidirectional``. Needs ``prepared``. Passes added by ``n_refine``
        still register the pairs here.

    Returns
    -------
    Reconstruction

    Raises
    ------
    ValueError
        If z does not increase strictly, or if ``prepared`` or ``pairs`` do not belong to these slices and settings.

    Examples
    --------
    Register the pairs separately, for example one per cluster job:

    >>> prepared = manta.prepare_stack(slices)
    >>> pairs = {pair: manta.register_pair(slices, prepared, *pair) for pair in manta.section_pairs(len(slices))}
    >>> result = manta.reconstruct(slices, prepared=prepared, pairs=pairs)
    """
    t_start = time.time()
    pair_config = pair_config or PairwiseConfig()
    n_sections = len(slices)
    if pairs is not None and prepared is None:
        raise ValueError("pairs needs prepared, the output of prepare_stack with which the pairs were registered")

    # Section positions
    z = np.asarray([s.z for s in slices] if z is None else z, float)
    if n_sections > 1 and not np.all(np.diff(z) > 0):
        raise ValueError("sections must be ordered with strictly increasing z (sort the slices by z first)")

    # Representation and shared domains
    if prepared is None:
        prepared = prepare_stack(slices, representation_config, domain_config, verbose)
    else:
        _check_prepared(slices, prepared)
    representation, embeddings, domains = prepared.representation, prepared.embeddings, prepared.domains
    t_prepared = time.time()
    posteriors, domain_frequencies, memberships = _domain_arguments(domains, n_sections)
    spacing = _stack_spacing([s.coords for s in slices])

    def run_pairs(coords, given=None):
        """Pairwise registrations (one or both directions), new or given -> (constraints, registrations, lattice, extent)."""
        lattice, extent = _common_frame(coords, pair_config)
        if given is not None:
            _check_pairs(given, section_pairs(n_sections, skip, bidirectional), coords, lattice)
        if bidirectional:
            if given is None:
                forward, backward = align_bidirectional(coords, embeddings, posteriors, domain_frequencies,
                                                        memberships, skip, pair_config, backend, n_jobs, verbose)
            else:
                forward = {pair: result for pair, result in given.items() if pair[0] < pair[1]}
                backward = {pair: result for pair, result in given.items() if pair[0] > pair[1]}
            constraints = reconcile_pairs(forward, backward, reconciliation_mode)
            return constraints, dict(forward=forward, backward=backward), lattice, extent
        if given is not None:
            return {pair: given[pair] for pair in section_pairs(n_sections, skip)}, None, lattice, extent
        registered = {}
        for source, target in tqdm(section_pairs(n_sections, skip), desc="Registering pairs", disable=not verbose):
            registered[(source, target)] = _align_pair(coords, embeddings, posteriors, domain_frequencies, memberships,
                                                       source, target, pair_config, lattice, extent, spacing, backend)
            _warn(registered[(source, target)].failures, f" of section {source} to section {target}")
        return registered, None, lattice, extent

    # Align pairs
    coords = [s.coords for s in slices]
    pairs, registrations, initial_lattice, extent = run_pairs(coords, pairs)
    t_pairs = time.time()

    # Assembly (optionally repeated in the corrected frame)
    stack = assemble(coords, z, pairs, stack_config, extent=extent, verbose=verbose)
    for _ in range(int(n_refine)):
        coords = [stack.aligned(k, coords[k]) for k in range(n_sections)]
        pairs, registrations, initial_lattice, extent = run_pairs(coords)
        stack = assemble(coords, z, pairs, stack_config, extent=extent, verbose=verbose)
    t_assembled = time.time()

    result = Reconstruction(slices=slices, representation=representation, domains=domains, pairs=pairs, stack=stack,
                            initial_lattice=initial_lattice, registrations=registrations)
    if n_refine:
        result.stack_input_coords = coords
        result.final_coords = [stack.aligned(k, coords[k]) for k in range(n_sections)]

    # Optional safeguard: keep the most consistent candidate that does not remove smooth anatomy
    if safeguard:
        candidates = {"input": [s.coords for s in slices], "manta": [result.aligned(k) for k in range(n_sections)]}
        scores = {name: loso_divergence(candidates["input"], positions, posteriors, z)["mean_jsd"]
                  for name, positions in candidates.items()}
        smooth_fractions = {name: (correction_smoothness(candidates["input"], positions, z)["smooth_fraction"]
                                   if name != "input" else 0.0)
                            for name, positions in candidates.items()}
        allowed = {name: score for name, score in scores.items() if smooth_fractions[name] <= safeguard_max_smooth}
        best = min(allowed, key=allowed.get)  # type: ignore
        result.safeguard = dict(scores=scores, smooth_fraction=smooth_fractions, selected=best,
                                max_smooth_fraction=safeguard_max_smooth)
        result.final_coords = candidates[best]

    # 3D domain refinement
    if refine_domains:
        result.refined_posteriors = domains.refine_3d([result.xyz(k) for k in range(n_sections)], verbose=verbose)
    result.timings = dict(prepare=t_prepared - t_start, pairs=t_pairs - t_prepared, assemble=t_assembled - t_pairs,
                          total=time.time() - t_start)

    return result
