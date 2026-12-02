"""High-level API: pairwise alignment and slice-to-3D reconstruction."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..backend import get_backend
from ..config import PairwiseConfig, StackConfig
from ..core.bspline import Lattice
from ..data import Slice
from ..domains import DomainModel
from ..preprocessing import JointRepresentation, fit_joint_representation
from ..registration import NonRigidAlignment, align_non_rigid
from .stack import StackResult, assemble, chain_alignment

__all__ = ["Reconstruction", "prepare", "align_pair", "reconstruct", "rigid_synchronisation"]


@dataclass
class Reconstruction:
    """Output of :func:`reconstruct`: the slices, the joint representation, the domain model, all pairwise
    results, the stack posterior and timings. Use :meth:`aligned`, :meth:`xyz`, :meth:`all_xyz`, :meth:`uncertainty`
    and :meth:`pair_table`."""

    slices: list
    representation: JointRepresentation
    domains: DomainModel
    pairs: dict
    stack: StackResult
    lattice0: Lattice
    timings: dict = field(default_factory=dict)
    refined_posteriors: list | None = None
    final_coords: list | None = None        # set when sync / refinement / safeguard changed the output
    stack_input_coords: list | None = None  # coordinates the final stack model was fitted on
    safeguard: dict | None = None

    def aligned(self, k: int) -> np.ndarray:
        if self.final_coords is not None:
            return self.final_coords[k]
        return self.stack.aligned(k, self.slices[k].coords)

    def xyz(self, k: int) -> np.ndarray:
        a = self.aligned(k)
        return np.c_[a, np.full(len(a), self.stack.z[k])]

    def all_xyz(self) -> np.ndarray:
        return np.concatenate([self.xyz(k) for k in range(len(self.slices))], 0)

    def uncertainty(self, k: int) -> np.ndarray:
        c = self.stack_input_coords[k] if self.stack_input_coords is not None else self.slices[k].coords
        return self.stack.aligned_sd(k, c)

    def chain_aligned(self, k: int, anchor: int | None = None) -> np.ndarray:
        c = chain_alignment(self.pairs, len(self.slices), anchor)
        return self.slices[k].coords - self.stack.lattice.displacement(self.slices[k].coords, c[k])

    def pair_table(self) -> list:
        rows = []
        for (k, l), p in sorted(self.pairs.items()):
            rows.append(dict(source=k, target=l, score=p.score, sigma=float(np.sqrt(p.sigma2)), w=p.w, nu=p.nu,
                             tau=self.stack.tau[(k, l)], mean_outlier=float(p.outlier_prob.mean()),
                             mean_sd=float(p.disp_sd.mean()), dof=p.dof, deff=p.deff,
                             point_accepted=p.point_accepted))
        return rows


def _common_frame(slices, pair_config: PairConfig):
    pts = np.concatenate([s.coords for s in slices], 0)
    lo, hi = pts.min(0), pts.max(0)
    E = float((hi - lo).max())
    lat = Lattice.from_bounds(lo - 0.05 * E, hi + 0.05 * E, pair_config.lattice_start * E)
    return lat, E


def prepare(slices: list[Slice], n_pcs: int = 30, n_nmf: int = 12, domain_kwargs: dict | None = None,
            normalized_input: bool = False, seed: int = 0):
    """Steps 1-2: joint representation and shared domains."""
    rep, emb = fit_joint_representation(slices, n_pcs=n_pcs, n_nmf=n_nmf, normalized_input=normalized_input,
                                        seed=seed)
    dm = DomainModel(seed=seed, **(domain_kwargs or {})).fit(slices, emb)
    return rep, emb, dm


def align_pair(source: Slice, target: Slice, pair_config: PairConfig | None = None, domain_kwargs=None,
               seed: int = 0, callback=None, normalized_input: bool = False, backend=None):
    """Pairwise mode: steps 1-3 for two sections. Returns (PairResult, DomainModel)."""
    cfg = pair_config or PairConfig()
    rep, emb, dm = prepare([source, target], domain_kwargs=domain_kwargs, normalized_input=normalized_input, seed=seed)
    mem = [dm.membership(l) for l in dm.levels]
    res = register_pair(source.coords, target.coords, dm.posteriors(0), dm.posteriors(1), dm.prior(), mem, cfg,
                        callback=callback, backend=backend)
    return res, dm


def _rigid_fit(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.eye(2); D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return float(np.arctan2(R[1, 0], R[0, 0])), cd - cs @ R.T


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def rigid_synchronisation(coords: list, pairs: dict, anchor: int | None = None):
    """REFINEMENT (``reconstruct(global_sync="rigid")``): rotation + translation per section from all pairwise maps.

    Every pair k -> l gives a rigid fit A_kl of its map (Kabsch). Section transforms G_k with G_k = G_l o A_kl are
    solved by least squares, first for the angles (phi_k - phi_l = a_kl) and then for the translations
    (t_k = R(phi_l) t_kl + t_l), with the anchor section fixed. Scale is deliberately not synchronised (scale errors
    compound along the chain). Returns a list of (angle, translation) per section."""
    K = len(coords)
    anchor = K // 2 if anchor is None else anchor
    fits = {kl: _rigid_fit(coords[kl[0]], p.transform()) for kl, p in pairs.items()}
    A = np.zeros((len(fits) + 1, K)); b = np.zeros(len(fits) + 1)
    for r, ((k, l), (a, _)) in enumerate(fits.items()):
        A[r, k], A[r, l], b[r] = 1.0, -1.0, a
    A[-1, anchor] = 1.0
    phi = np.linalg.lstsq(A, b, rcond=None)[0]
    A2 = np.zeros((2 * len(fits) + 2, 2 * K)); b2 = np.zeros(2 * len(fits) + 2)
    for r, ((k, l), (_, t)) in enumerate(fits.items()):
        rhs = _rot(phi[l]) @ t
        for c in range(2):
            A2[2 * r + c, 2 * k + c], A2[2 * r + c, 2 * l + c], b2[2 * r + c] = 1.0, -1.0, rhs[c]
    A2[-2, 2 * anchor], A2[-1, 2 * anchor + 1] = 1.0, 1.0
    t = np.linalg.lstsq(A2, b2, rcond=None)[0].reshape(K, 2)
    return [(float(phi[k]), t[k]) for k in range(K)]


def reconstruct(slices: list[Slice], z=None, skip: int = 1, pair_config: PairConfig | None = None,
                stack_config: StackConfig | None = None, domain_kwargs: dict | None = None,
                refine_domains: bool = True, seed: int = 0, verbose: bool = False,
                normalized_input: bool = False, backend=None, global_sync: str | None = None, n_refine: int = 0,
                safeguard: bool = False, safeguard_max_smooth: float = 0.5) -> Reconstruction:
    """Steps 1-5: representation, domains, one-sided pairs (k -> k+1, ..., k+1+skip), assembly, 3D domains.

    Toggleable refinements (all off by default):
    global_sync : None or "rigid"
        Pairwise rigid fits are synchronised over the stack (:func:`rigid_synchronisation`) before the non-rigid pass.
    n_refine : int
        Extra passes: pairs are re-registered in the corrected frame and the stack is re-assembled.
    safeguard : bool
        Keep, among the input, the synchronised and the final stack, the one with the lowest leave-one-section-out
        divergence (:func:`manta.metrics.loso_divergence`) among those whose correction is not mostly smooth along z
        (:func:`manta.metrics.correction_smoothness` <= ``safeguard_max_smooth``): LOSO alone rewards corrections
        that remove anatomy (e.g. straightening a bent specimen). Scores are stored in ``Reconstruction.safeguard``.
    """
    t0 = time.time()
    cfg = pair_config or PairConfig()
    z = np.asarray([s.z for s in slices] if z is None else z, float)
    rep, emb, dm = prepare(slices, domain_kwargs=domain_kwargs, normalized_input=normalized_input, seed=seed)
    t1 = time.time()
    mem = [dm.membership(l) for l in dm.levels]
    from ..core.graph import median_spacing
    spacing = float(np.median([median_spacing(s.coords) for s in slices]))

    def run_pairs(coords):
        frame = [Slice(coords=c, X=s.X, z=s.z) for c, s in zip(coords, slices)]
        lat0, E = _common_frame(frame, cfg)
        pairs = {}
        for k in range(len(slices)):
            for s_ in range(1, skip + 2):
                l = k + s_
                if l >= len(slices):
                    break
                pairs[(k, l)] = register_pair(coords[k], coords[l], dm.posteriors(k), dm.posteriors(l),
                                              dm.prior(), mem, cfg, lattice=lat0, extent=E,
                                              spacing=spacing, backend=backend)
                if verbose:
                    p = pairs[(k, l)]
                    print(f"pair {k}->{l}: score {p.score:.2f} sigma {np.sqrt(p.sigma2):.1f} w {p.w:.3f}")
        return pairs, lat0, E

    coords = [s.coords for s in slices]
    sync_coords = None
    if global_sync == "rigid":
        pairs0, _, _ = run_pairs(coords)
        G = rigid_synchronisation(coords, pairs0)
        coords = [c @ _rot(a).T + t for c, (a, t) in zip(coords, G)]
        sync_coords = coords
    pairs, lat0, E = run_pairs(coords)
    t2 = time.time()
    st = assemble(coords, z, pairs, stack_config, extent=E, verbose=verbose)
    for _ in range(int(n_refine)):
        coords = [st.aligned(k, coords[k]) for k in range(len(slices))]
        pairs, lat0, E = run_pairs(coords)
        st = assemble(coords, z, pairs, stack_config, extent=E, verbose=verbose)
    t3 = time.time()
    rec = Reconstruction(slices=slices, representation=rep, domains=dm, pairs=pairs, stack=st, lattice0=lat0)
    if global_sync is not None or n_refine:
        rec.stack_input_coords = coords
        rec.final_coords = [st.aligned(k, coords[k]) for k in range(len(slices))]
    if safeguard:
        from ..metrics import correction_smoothness, loso_divergence
        post = [dm.posteriors(k) for k in range(len(slices))]
        cands = {"input": [s.coords for s in slices], "manta": [rec.aligned(k) for k in range(len(slices))]}
        if sync_coords is not None:
            cands["rigid_sync"] = sync_coords
        scores = {nm: loso_divergence(cands["input"], P, post, z)["mean_jsd"] for nm, P in cands.items()}
        smooth = {nm: (correction_smoothness(cands["input"], P, z)["smooth_fraction"] if nm != "input" else 0.0)
                  for nm, P in cands.items()}
        # anatomy-preservation check: candidates whose correction is mostly smooth along z are rejected
        allowed = {nm: s for nm, s in scores.items() if smooth[nm] <= safeguard_max_smooth}
        best = min(allowed, key=allowed.get)
        rec.safeguard = dict(scores=scores, smooth_fraction=smooth, selected=best,
                             max_smooth_fraction=safeguard_max_smooth)
        rec.final_coords = cands[best]
    if refine_domains:
        xyz = [rec.xyz(k) for k in range(len(slices))]
        rec.refined_posteriors = dm.refine_3d(xyz)
    rec.timings = dict(prepare=t1 - t0, pairs=t2 - t1, assemble=t3 - t2, total=time.time() - t0)
    return rec
