"""Does manta.reconstruct carry a section rotation into the stack? 75-76-77 (8,000 cells each), 76 rotated by 10 degrees."""
import json

import numpy as np

import manta
from common import RAW, load_slice, pair_config
from run_pair import rotate

rng = np.random.default_rng(0)
slices, original = [], []
for i, k in enumerate((75, 76, 77)):
    s = load_slice(k, 100.0 * i)
    keep = np.sort(rng.choice(s.n_cells, 8000, replace=False))
    xy = s.coords[keep] - s.coords[keep].mean(0)
    original.append(xy)
    slices.append(manta.Slice(coords=rotate(xy, 10.0, np.zeros(2)) if i == 1 else xy, X=s.X[keep], z=s.z, name=s.name))
rec = manta.reconstruct(slices, pair_config=pair_config(), stack_config=manta.StackConfig(artefact_scale=0.05), bidirectional=True,
                        n_jobs=6, refine_domains=False)
out = {}
for name, xy in (("input", slices[1].coords), ("reconstructed", rec.aligned(1))):
    a, b = original[1] - original[1].mean(0), xy - xy.mean(0)
    U, _, Vt = np.linalg.svd(b.T @ a)
    R = U @ Vt
    out[name] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
json.dump(out, open(RAW / "stack_frame_check.json", "w"))
print("rotation of section 76 relative to its original pose (degrees):", out)
