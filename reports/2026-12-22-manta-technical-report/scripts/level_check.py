"""Annealing levels of the benchmark pairs: why the image stage of the two largest pairs costs more."""
import json

import numpy as np

import manta
from common import RAW, load_slice, pair_config
from manta.core.bspline import Lattice
from manta.core.graph import median_spacing
from manta.registration._image import _auto_schedule

cfg, out = pair_config(), []
for a, b in ((9, 10), (59, 60), (83, 84), (78, 79)):
    s = [load_slice(k, 0.0) for k in (a, b)]
    manta.center(s, verbose=False)
    p = np.concatenate([x.coords for x in s])
    lo, hi = p.min(0), p.max(0)
    extent, spacing = float((hi - lo).max()), median_spacing(s[0].coords)
    lattice = Lattice.from_bounds(lo - 0.05 * extent, hi + 0.05 * extent, cfg.lattice_start * extent)
    sigmas = _auto_schedule(cfg, extent, spacing, lattice, 3)[0]
    out.append(dict(pair=[a, b], extent=extent, spacing=spacing, levels=len(sigmas), finest=sigmas[-1]))
    print(out[-1])
json.dump(out, open(RAW / "level_check.json", "w"))
