"""Cells x genes of every section of the dataset (metadata only) -> slice_sizes.json."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import h5py

from common import DATA, RAW


def size(path):
    k = int(re.search(r"slice_(\d+)", path.name).group(1))
    with h5py.File(path) as h:
        X = h["X"]
        shape = X.attrs["shape"] if "shape" in X.attrs else X.shape
        obs, obsm = list(h["obs"].keys()), list(h["obsm"].keys())
    return k, [int(s) for s in shape], obs, obsm


with ThreadPoolExecutor(24) as pool:
    rows = sorted(pool.map(size, DATA.glob("slice_*.h5ad")))
json.dump({k: s for k, s, _, _ in rows}, open(RAW / "slice_sizes.json", "w"))
print({k: s[0] for k, s, _, _ in rows})
print(rows[0][1:], len(rows))
