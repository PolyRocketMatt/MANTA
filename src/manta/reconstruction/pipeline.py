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
from ..registration import align_rigid, align_non_rigid
from ..registration._checks import _warn, _without_warnings

from .reconcile import ReconciliationMode, _common_frame, _pair_list, align_bidirectional, reconcile_pairs
from .stack import StackResult, assemble, chain_alignment

__all__ = ["Reconstruction", "reconstruct"]


@dataclass
class Reconstruction:
    """
    Output of :func:`manta.reconstruct`.

    Attributes
    ----------
    slices : list of Slice
        The sections, centred.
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
        Seconds spent in the steps ``prepare``, ``pairs`` and ``assemble``, and in ``total``.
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


def prepare(
    slices: list[Slice],
    representation_config: RepresentationConfig,
    domain_config: DomainConfig,
    verbose: bool = True
) -> tuple:
    """
    Centre the slices in place and fit the joint representation and the shared domains.

    Parameters
    ----------
    slices : list of Slice
        Sections ordered by z. Their ``coords`` are replaced by centred ones.
    representation_config : RepresentationConfig
        Configuration of the joint representation.
    domain_config : DomainConfig
        Configuration of the domain model.
    verbose : bool
        Show progress.

    Returns
    -------
    representation : JointRepresentation
    embeddings : list
        The PCA and the NMF embedding of every section.
    domains : DomainModel
    """
    center(slices, verbose=verbose)
    representation, embeddings = fit_joint_representation(slices, **(config_to_dict(representation_config)), verbose=verbose)
    domains = DomainModel(**(config_to_dict(domain_config))).fit(slices, embeddings, verbose=verbose)
    return representation, embeddings, domains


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

    Returns
    -------
    Reconstruction

    Raises
    ------
    ValueError
        If z does not increase strictly.
    """
    t_start = time.time()
    representation_config = representation_config or RepresentationConfig()
    domain_config = domain_config or DomainConfig()
    pair_config = pair_config or PairwiseConfig()
    n_sections = len(slices)

    # Section positions
    z = np.asarray([s.z for s in slices] if z is None else z, float)
    if n_sections > 1 and not np.all(np.diff(z) > 0):
        raise ValueError("sections must be ordered with strictly increasing z (sort the slices by z first)")

    # Representation and shared domains
    representation, embeddings, domains = prepare(slices, representation_config, domain_config, verbose)
    t_prepared = time.time()
    memberships = [domains.membership(level) for level in domains.levels]
    posteriors = [domains.posteriors(k) for k in range(n_sections)]
    spacing = float(np.median([median_spacing(s.coords) for s in slices]))

    # Concatenate PCA/NMF
    concatenated_embeddings = [np.concatenate(embedding, axis=1) for embedding in embeddings]

    def run_pairs(coords):
        """Pairwise registrations (one or both directions) -> (constraints, registrations, lattice, extent)."""
        lattice, extent = _common_frame(coords, pair_config)
        if bidirectional:
            forward, backward = align_bidirectional(coords, concatenated_embeddings, posteriors, domains.prior(),
                                                    memberships, skip, pair_config, backend, n_jobs, verbose)
            constraints = reconcile_pairs(forward, backward, reconciliation_mode)
            return constraints, dict(forward=forward, backward=backward), lattice, extent
        pairs = {}
        for source, target in tqdm(_pair_list(n_sections, skip, "forward"), desc="Registering pairs", disable=not verbose):
            # Rigid alignment
            with _without_warnings():
                rigid_alignment = align_rigid(coords[source], coords[target], concatenated_embeddings[source],
                                              concatenated_embeddings[target], pair_config, verbose=False)

            # Non-rigid alignment
            with _without_warnings():
                pairs[(source, target)] = align_non_rigid(
                    rigid_alignment.source_transformed, coords[target], posteriors[source], posteriors[target],
                    domains.prior(), memberships, pair_config, lattice=lattice, extent=extent,  # type: ignore
                    transform=None, spacing=spacing, backend=backend, verbose=False)
            pairs[(source, target)].failures[:0] = rigid_alignment.failures
            _warn(pairs[(source, target)].failures, f" of section {source} to section {target}")
        return pairs, None, lattice, extent

    # Align pairs
    coords = [s.coords for s in slices]
    pairs, registrations, initial_lattice, extent = run_pairs(coords)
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
