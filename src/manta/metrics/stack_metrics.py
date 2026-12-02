import numpy as np

from scipy.spatial import cKDTree # type:ignore[import-not-found]

from ._common import _grid_for, _jsd, _spacing
from ..core.mesh import Mesh


def _pull_back(recon_k, orig_k, points, k_nn=8):
    """Map points given in the reconstructed frame of section k into section k's original frame, by inverse-
    distance interpolation of section k's own (reconstructed -> original) cell correspondences."""
    d, i = cKDTree(recon_k).query(points, k_nn)
    w = 1.0 / (d + 1e-9)
    return points + ((orig_k - recon_k)[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)

def loso_divergence(original: list, reconstructed: list, posteriors: list, z, sigma: float | None = None,
                    seed: int = 0) -> dict:
    """Leave-one-section-out predictive divergence of a 3D reconstruction (novel).

    For every interior section k the two neighbours k-1 and k+1 are mapped into section k's *original* frame
    through the reconstruction (``T_k^{-1} o T_j``, estimated from the cells themselves, so any method that outputs
    aligned cell coordinates can be scored), and their domain-density fields are interpolated linearly in z. The
    score is the JSD between this prediction and section k's own domain-density field (see
    :func:`domain_density_divergence`). Properties:

    * gauge invariant: applying one common transform to all sections does not change the score, and a deformation
      that is affine in z is predicted exactly by the interpolation -- the metric ignores exactly the components
      that are unidentifiable without an external reference;
    * cannot be gamed by collapsing or shrinking sections, because everything is evaluated in each section's
      native metric;
    * comes with a noise floor: the JSD between two random halves of section k (``floor``), so
      ``excess = jsd - floor`` measures misalignment plus genuine anatomical change beyond linear in z.

    Returns per-section arrays (``jsd``, ``floor``, ``excess``) and their means (``mean_jsd``, ``mean_excess``),
    plus per-section pixel maps (``maps``) for plotting.
    """
    z = np.asarray(z, float)
    K = len(original)
    rng = np.random.default_rng(seed)
    jsd, floor, maps = np.full(K, np.nan), np.full(K, np.nan), {}
    for k in range(1, K - 1):
        wl = (z[k + 1] - z[k]) / (z[k + 1] - z[k - 1])
        preds = []
        for j, wj in ((k - 1, wl), (k + 1, 1.0 - wl)):
            preds.append((_pull_back(reconstructed[k], original[k], reconstructed[j]), posteriors[j], wj))
        s = sigma or 4.0 * _spacing(original[k])
        step = s / 2.0
        lo, shape = _grid_for(original[k], step=step)
        lo = lo - 3 * s; shape = (shape[0] + int(6 * s / step), shape[1] + int(6 * s / step))
        mesh = Mesh(lo, step, shape)
        dens = lambda P, R: mesh.blur(mesh.splat(P, np.asarray(R, float)), s) / len(P)
        pred = sum(w * dens(P, R) for P, R, w in preds)
        obs = dens(original[k], posteriors[k])
        jsd[k] = _jsd((pred / pred.sum()).ravel(), (obs / obs.sum()).ravel())   # type: ignore
        perm = rng.permutation(len(original[k])); h1, h2 = perm[::2], perm[1::2]
        A, B = dens(original[k][h1], posteriors[k][h1]), dens(original[k][h2], posteriors[k][h2])

        # plug-in JSD is biased upwards by finite sampling roughly in proportion to 1/n_a + 1/n_b: rescale the
        # half-vs-half floor (4 / N_k) to the sample sizes of prediction vs observation
        n_pred = len(reconstructed[k - 1]) + len(reconstructed[k + 1]); n_k = len(original[k])
        floor[k] = _jsd((A / A.sum()).ravel(), (B / B.sum()).ravel()) * (1.0 / n_pred + 1.0 / n_k) / (4.0 / n_k)
        oa = pred.sum(2); ob = obs.sum(2) # type: ignore
        pix = _jsd(pred / np.maximum(oa[..., None], 1e-300), obs / np.maximum(ob[..., None], 1e-300), axis=2)
        maps[k] = dict(mesh=mesh, pixel_map=np.where(np.minimum(oa, ob) > 1e-3 * ob.max(), pix, np.nan))
    excess = jsd - floor
    return dict(jsd=jsd, floor=floor, excess=excess, mean_jsd=float(np.nanmean(jsd)),
                mean_excess=float(np.nanmean(excess)), maps=maps)



def correction_smoothness(original: list, corrected: list, z, degree: int = 2, grid: int = 40) -> dict:
    """How much of a reconstruction's correction is smooth along z (novel; anatomy-removal check).

    Artefacts are independent between sections, anatomy changes smoothly along z. Corrections c_k(x) =
    corrected - original are interpolated on a common grid; at every grid point the trajectory over sections is
    split into a polynomial in z (degrees 1..``degree``; the constant is a shared deformation and ignored) and a
    residual. Returns ``smooth_rms``, ``residual_rms`` and ``smooth_fraction`` = smooth energy / (smooth + residual).
    A high fraction means the reconstruction mostly bends, tilts or straightens the specimen along z, i.e. it removes
    anatomy rather than independent section artefacts (e.g. rigid synchronisation straightening a bent body)."""
    z = np.asarray(z, float)
    K = len(z)
    allp = np.concatenate(original)
    lo, hi = allp.min(0), allp.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid))
    G = np.c_[gx.ravel(), gy.ravel()]
    C, valid = [], []
    for k in range(K):
        d, i = cKDTree(original[k]).query(G, 8)
        w = 1 / (d + 1e-6)
        C.append(((corrected[k] - original[k])[i] * w[:, :, None]).sum(1) / w.sum(1)[:, None])
        valid.append(d[:, 0] < 3 * _spacing(original[k]))
    C = np.stack(C)                                   # (K, G, 2)
    ok = np.all(valid, 0)
    C = C[:, ok] - C[:, ok].mean(0, keepdims=True)    # remove the constant (shared deformation)
    t = (z - z.mean()) / max(np.ptp(z), 1e-9)
    V = np.stack([t ** p for p in range(1, degree + 1)], 1)
    V = V - V.mean(0)
    coef = np.linalg.lstsq(V, C.reshape(K, -1), rcond=None)[0]
    S = (V @ coef).reshape(C.shape)
    Rz = C - S
    s2, r2 = float((S ** 2).mean()), float((Rz ** 2).mean())
    return dict(smooth_rms=float(np.sqrt(s2)), residual_rms=float(np.sqrt(r2)), smooth_fraction=s2 / max(s2 + r2, 1e-300))