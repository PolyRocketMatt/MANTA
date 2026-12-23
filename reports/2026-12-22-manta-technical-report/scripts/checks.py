"""Numerical checks of the statements made in the report about the implementation -> checks.json."""
import json
import pickle

import numpy as np

import manta
from common import RAW, load_slice, pair_config
from manta.core.bspline import Lattice
from manta.core.mesh import Mesh, direct_kernel_sum
from manta.registration import pairwise_rigid
from manta.registration._common import _alpha_from_scale
from manta.registration._image import _image_stage

import scipy.sparse as sp

out = {}
rng = np.random.default_rng(0)

# 1. alpha(P, E, s) does not depend on the extent: 2 (P - 3) / ((4 pi)^4 s^2)
values = [_alpha_from_scale(529, extent, 0.01) for extent in (1.0, 1e3, 1e4)]
out["alpha"] = dict(code=values, closed_form=2 * 526 / ((4 * np.pi) ** 4 * 0.01 ** 2))

# 2. the RANSAC inlier threshold follows fold_threshold, not ransac_threshold
src = rng.uniform(0, 5000, (60, 2))
found = {}
for ransac_threshold, fold_threshold in ((0.5, 0.1), (0.05, 0.1), (0.5, 0.3)):
    cfg = pair_config(ransac_threshold=ransac_threshold, fold_threshold=fold_threshold, ransac_iter=50)
    found[f"ransac={ransac_threshold},fold={fold_threshold}"] = pairwise_rigid._ransac(src, src, 500.0, cfg).threshold
out["ransac_threshold_at_bin_500"] = found

# 3. particle-mesh kernel sums against the direct sum at two pixels per sigma
points, queries, weights = rng.uniform(0, 1000, (4000, 2)), rng.uniform(100, 900, (500, 2)), rng.uniform(0, 1, 4000)
exact = direct_kernel_sum(points, weights, queries, 40.0)
approx = Mesh.covering([points, queries], 20.0, 160.0).kernel_sum(points, weights, queries, 40.0)
out["mesh_relative_error"] = float(np.sqrt(((approx - exact) ** 2).mean() / (exact ** 2).mean()))

# 4. knot insertion represents the same field on the refined lattice
lattice = Lattice.from_bounds([0, 0], [1000, 1000], 250.0)
theta = rng.normal(0, 20, (lattice.P, 2))
fine, fine_theta = lattice.refine_theta(theta)
inside = rng.uniform(0, 1000, (2000, 2))
out["refinement_max_error"] = float(np.abs(lattice.displacement(inside, theta) - fine.displacement(inside, fine_theta)).max())

# 5. objective and gradient of the image stage with and without a prior centre (finite differences)
import manta.registration._image as image
captured = {}
original = image.minimize


def capture(fun, x0, **kwargs):
    captured.setdefault("fun", fun)
    captured.setdefault("x0", np.asarray(x0, float).copy())
    return original(fun, x0, **kwargs)


image.minimize = capture
A, B = rng.uniform(0, 1000, (1500, 2)), rng.uniform(0, 1000, (1500, 2))
D, _ = lattice.bending_stencils()
Q = (50.0 * D.T @ D + 1e-2 * sp.eye(lattice.P)).tocsr()
centre = rng.normal(0, 30, (lattice.P, 2))
for name, c in (("without_centre", None), ("with_centre", centre)):
    captured.clear()
    _image_stage(A, B, np.ones((1500, 1)), np.ones((1500, 1)), np.ones(1), 80.0, lattice, np.zeros((lattice.P, 2)), Q, c,
                 1e6, 1e6, pair_config(image_max_iter=1, image_outer=1, image_precondition=None))
    fun, x = captured["fun"], rng.normal(0, 10, 2 * lattice.P)
    _, gradient = fun(x)
    direction = rng.normal(size=x.size)
    direction /= np.linalg.norm(direction)
    numeric = (fun(x + 1e-4 * direction)[0] - fun(x - 1e-4 * direction)[0]) / 2e-4
    out[f"gradient_{name}"] = dict(analytic=float(gradient @ direction), numeric=float(numeric))
image.minimize = original
json.dump(out, open(RAW / "checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
