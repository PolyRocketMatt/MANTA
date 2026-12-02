"""High-level API: pairwise alignment and slice-to-3D reconstruction."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..backend import get_backend
from ..config import PairwiseConfig, StackConfig
from ..core.bspline import Lattice
from ..core.graph import median_spacing
from ..metrics.stack_metrics import correction_smoothness, loso_divergence
from ..data import Slice
from ..domains import DomainModel
from ..preprocessing import JointRepresentation, fit_joint_representation
from ..registration import RigidAlignment, NonRigidAlignment, align_rigid, align_non_rigid

from .reconcile import reconcile_pairs, align_bidirectional
from .stack import StackResult, assemble, chain_alignment

__all__ = ["Reconstruction", "reconstruct", "rigid_synchronisation"]


@dataclass
class Reconstruction:
    """
    Output of :func:`reconstruct`.

    Holds the slices, the joint representation, the domain model, the pair constraints used by the assembly
    (``pairs``; registrations or reconciled constraints), the raw registrations (``registrations``), the stack
    posterior and timings. Use :meth:`aligned`, :meth:`xyz`, :meth:`all_xyz`, :meth:`uncertainty` and
    :meth:`pair_table`.
    """

    slices: list
    representation: JointRepresentation
    domains: DomainModel
    pairs: dict
    stack: StackResult
    lattice0: Lattice
    timings: dict = field(default_factory=dict)
    refined_posteriors: list | None = None
    final_coords: list | None = None          # set when synchronisation / refinement / safeguard changed the output
    stack_input_coords: list | None = None    # coordinates the final stack model was fitted on
    safeguard: dict | None = None
    registrations: dict | None = None         # {"forward": ..., "backward": ...} when bidirectional

    def aligned(self, k: int) -> np.ndarray:
        """Aligned 2D positions of the cells of section k."""
        if self.final_coords is not None:
            return self.final_coords[k]
        return self.stack.aligned(k, self.slices[k].coords)

    def xyz(self, k: int) -> np.ndarray:
        """Aligned 3D positions of the cells of section k."""
        aligned = self.aligned(k)
        return np.c_[aligned, np.full(len(aligned), self.stack.z[k])]

    def all_xyz(self) -> np.ndarray:
        """Aligned 3D positions of all cells (sections concatenated in order)."""
        return np.concatenate([self.xyz(k) for k in range(len(self.slices))], 0)

    def uncertainty(self, k: int) -> np.ndarray:
        """Posterior sd (um) of the aligned positions of section k."""
        coords = self.stack_input_coords[k] if self.stack_input_coords is not None else self.slices[k].coords
        return self.stack.aligned_sd(k, coords)

    def chain_aligned(self, k: int, anchor: int | None = None) -> np.ndarray:
        """Baseline: section k aligned by chaining adjacent pair fields towards an anchor section."""
        corrections = chain_alignment(self.pairs, len(self.slices), anchor)
        coords = self.slices[k].coords
        return coords - self.stack.lattice.displacement(coords, corrections[k])

    def pair_table(self) -> list:
        """One row of diagnostics per section pair (forward registrations when available)."""
        forward = self.registrations["forward"] if self.registrations else self.pairs
        rows = []
        for (k, l), result in sorted(forward.items()):
            constraint = self.pairs.get((k, l))
            rows.append(dict(
                source=k, target=l, score=result.score, sigma=float(np.sqrt(result.sigma2)), w=result.w,
                nu=result.nu, tau=self.stack.tau.get((k, l), np.nan), mean_outlier=float(result.outlier_prob.mean()),
                mean_sd=float(result.disp_sd.mean()), dof=result.dof, deff=result.deff,
                point_accepted=result.point_accepted,
                inverse_consistency_um=getattr(constraint, "inverse_consistency_um", np.nan),
            ))
        return rows


def _common_frame(slices, pair_config: PairwiseConfig):
    pts = np.concatenate([s.coords for s in slices], 0)
    lo, hi = pts.min(0), pts.max(0)
    E = float((hi - lo).max())
    lat = Lattice.from_bounds(lo - 0.05 * E, hi + 0.05 * E, pair_config.lattice_start * E)
    return lat, E


def prepare(
    slices: list[Slice], 
    n_pcs: int = 30, 
    n_nmf: int = 12, 
    domain_kwargs: dict | None = None,
    normalized_input: bool = False, 
    seed: int = 0
) -> tuple:
    """Joint representation and shared domains."""
    rep, emb = fit_joint_representation(slices, n_pcs=n_pcs, n_nmf=n_nmf, normalized_input=normalized_input,
                                        seed=seed)
    dm = DomainModel(seed=seed, **(domain_kwargs or {})).fit(slices, emb)
    return rep, emb, dm


def align_pair_non_rigid(
    source: Slice, 
    target: Slice, 
    pair_config: PairwiseConfig | None = None, 
    domain_kwargs=None,
    seed: int = 0, 
    callback=None, 
    normalized_input: bool = False, 
    backend=None
):
    """Pairwise registration. Returns (PairResult, DomainModel)."""
    cfg = pair_config or PairwiseConfig()
    rep, emb, dm = prepare([source, target], domain_kwargs=domain_kwargs, normalized_input=normalized_input, seed=seed)
    mem = [dm.membership(l) for l in dm.levels]
    res = align_non_rigid(source.coords, target.coords, dm.posteriors(0), dm.posteriors(1), dm.prior(), mem, cfg, # type: ignore
                          callback=callback, backend=backend)
    return res, dm


def reconstruct(
    slices: list[Slice],
    z: np.ndarray | None = None,
    skip: int = 1,
    pair_config: PairwiseConfig | None = None,
    stack_config: StackConfig | None = None,
    domain_kwargs: dict | None = None,
    refine_domains: bool = True,
    seed: int = 0,
    verbose: bool = False,
    normalized_input: bool = False,
    backend=None,
    bidirectional: bool = False,
    reconciliation_mode: str = "consensus",
    n_jobs: int = 1,
    n_refine: int = 0,
    safeguard: bool = False,
    safeguard_max_smooth: float = 0.5,
) -> Reconstruction:
    """
    Reconstruction of slices into a 3D representation (``Reconstruction``).

    Parameters
    ----------
    slices : sections ordered by z (rigidly pre-aligned).
    z : section positions (default: ``slice.z``); must increase strictly.
    skip : neighbour distance beyond adjacent sections (1 = pairs k -> k+1 and k -> k+2).
    pair_config, stack_config : configurations of the registrations and of the assembly.
    domain_kwargs : arguments of :class:`DomainModel`.
    refine_domains : re-smooth the domains on the 3D graph of the aligned stack.
    seed, verbose, normalized_input, backend : reproducibility, progress output, input type, compute backend.
    bidirectional : register every pair in both directions and reconcile them (mitigates one-sided biases).
    reconcile_mode : "consensus" (default), "product", "forward" or "backward" (see
        :func:`~manta.reconstruction.reconcile.reconcile_pairs`).
    n_jobs : parallel workers for the bidirectional registrations.
    global_sync : None or "rigid" (toggle; see :func:`rigid_synchronisation`).
    n_refine : toggle: extra passes that re-register the pairs in the corrected frame and reassemble.
    safeguard : toggle: keep, among the input, the synchronised and the final stack, the one with the lowest
        leave-one-section-out divergence among those whose correction is not mostly smooth along z.
    safeguard_max_smooth : largest allowed smooth-along-z fraction of the correction for the safeguard.

    Returns
    -------
    Reconstruction
    """
    t_start = time.time()
    cfg = pair_config or PairwiseConfig()
    n_sections = len(slices)

    # Setup z coordinates
    z = np.asarray([s.z for s in slices] if z is None else z, float)
    if n_sections > 1 and not np.all(np.diff(z) > 0):
        raise ValueError("sections must be ordered with strictly increasing z (sort the slices by z first)")

    # Representation and shared domains
    representation, embeddings, domains = prepare(slices, domain_kwargs=domain_kwargs, 
                                                  normalized_input=normalized_input, seed=seed)
    t_prepared = time.time()
    memberships = [domains.membership(level) for level in domains.levels]
    posteriors = [domains.posteriors(k) for k in range(n_sections)]
    spacing = float(np.median([median_spacing(s.coords) for s in slices]))

    # Concatenate PCA/NMF
    concatenated_embeddings = [np.concatenate(embedding, axis=1) for embedding in embeddings]

    def run_pairs(coords, pair_embeddings):
        """Pairwise registrations (one or both directions) -> (constraints, registrations, lattice, extent)."""
        frame = [Slice(coords=c, X=s.X, z=s.z) for c, s in zip(coords, slices)]
        lattice, extent = _common_frame(frame, cfg)
        if bidirectional:
            forward, backward = align_bidirectional(coords, concatenated_embeddings, posteriors, domains.prior(), 
                                                    memberships, skip, cfg, backend, n_jobs, verbose)
            return reconcile_pairs(forward, backward, reconciliation_mode), dict(forward=forward, backward=backward), lattice, extent # type: ignore
        pairs = {}
        for k in range(n_sections):
            for step in range(1, skip + 2):
                l = k + step
                if l >= n_sections:
                    break

                # Rigid Alignment
                rigid_alignment = align_rigid(coords[k], coords[l], pair_embeddings[k], pair_embeddings[l], cfg)

                # Non-Rigid Alignment
                pairs[(k, l)] = align_non_rigid(rigid_alignment.source_transformed, coords[l], posteriors[k], posteriors[l], 
                                                domains.prior(), memberships, cfg, lattice=lattice, extent=extent, # type: ignore
                                                spacing=spacing, backend=backend)
                if verbose:
                    p = pairs[(k, l)]
                    print(f"Pair {k}->{l}: score {p.score:.2f} sigma {np.sqrt(p.sigma2):.1f} w {p.w:.3f}")
        return pairs, None, lattice, extent

    # Align pairs
    coords = [s.coords for s in slices]
    pairs, registrations, lattice0, extent = run_pairs(coords, concatenated_embeddings)
    t_pairs = time.time()

    # Assembly (optionally repeated in the corrected frame)
    stack = assemble(coords, z, pairs, stack_config, extent=extent, verbose=verbose)
    for _ in range(int(n_refine)):
        coords = [stack.aligned(k, coords[k]) for k in range(n_sections)]
        pairs, registrations, lattice0, extent = run_pairs(coords, concatenated_embeddings)
        stack = assemble(coords, z, pairs, stack_config, extent=extent, verbose=verbose)
    t_assembled = time.time()

    rec = Reconstruction(slices=slices, representation=representation, domains=domains, pairs=pairs, stack=stack,
                         lattice0=lattice0, registrations=registrations)
    if n_refine:
        rec.stack_input_coords = coords
        rec.final_coords = [stack.aligned(k, coords[k]) for k in range(n_sections)]

    # Optional safeguard: keep the most consistent candidate that does not remove smooth anatomy
    if safeguard:
        candidates = {"input": [s.coords for s in slices], "manta": [rec.aligned(k) for k in range(n_sections)]}
        scores = {name: loso_divergence(candidates["input"], P, posteriors, z)["mean_jsd"]
                  for name, P in candidates.items()}
        smooth = {name: (correction_smoothness(candidates["input"], P, z)["smooth_fraction"] if name != "input" else 0.0)
                  for name, P in candidates.items()}
        allowed = {name: score for name, score in scores.items() if smooth[name] <= safeguard_max_smooth}
        best = min(allowed, key=allowed.get) # type: ignore
        rec.safeguard = dict(scores=scores, smooth_fraction=smooth, selected=best,
                             max_smooth_fraction=safeguard_max_smooth)
        rec.final_coords = candidates[best]

    # 3D domain refinement
    if refine_domains:
        rec.refined_posteriors = domains.refine_3d([rec.xyz(k) for k in range(n_sections)])
    rec.timings = dict(prepare=t_prepared - t_start, pairs=t_pairs - t_prepared, assemble=t_assembled - t_pairs,
                       total=time.time() - t_start)
    
    # WE ARE DONE HERE =)
    return rec