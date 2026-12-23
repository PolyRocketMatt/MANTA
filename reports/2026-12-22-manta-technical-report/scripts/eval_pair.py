"""Independent evaluation of the worked example with annotations MANTA never sees (CCF region, CCF coordinates),
and dependence of the final map on the rigid initialisation."""
import json
import pickle

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import manta
from common import DATA, RAW, pair_config

d = pickle.load(open(RAW / "pair_75_76.pkl", "rb"))
obs = []
for k in (75, 76):
    a = ad.read_h5ad(DATA / f"slice_{k}.h5ad", backed="r")
    obs.append(dict(region=a.obs["ccf_region_name"].astype(object).to_numpy(), subclass=a.obs["subclass_transfer"].astype(object).to_numpy(),
                    ccf=np.asarray(a.obsm["X_CCF"], float)))
    print(k, a.obsm["X_CCF"].shape, np.ptp(np.asarray(a.obsm["X_CCF"]), axis=0), np.asarray(a.obsm["X_CCF"]).mean(0),
          "missing region", pd.isna(obs[-1]["region"]).mean(), a.obs["brain_section_label"].iloc[0])
target = d["raw_coords"][1]
tree = cKDTree(target)


def agree(key, i, inside):
    """Share of cells whose nearest target cell has the same label, among pairs in which both cells are annotated."""
    a, b = obs[0][key], obs[1][key][i]
    known = inside & ~pd.isna(a) & ~pd.isna(b)
    return float((a == b)[known].mean())


def score(xy):
    distance, i = tree.query(xy)
    delta = np.linalg.norm((obs[0]["ccf"] - obs[1]["ccf"][i])[:, 1:], axis=1)        # in-plane CCF discrepancy
    inside = distance < 100
    ok = inside & np.isfinite(delta)
    return dict(region=agree("region", i, inside),
                subclass=agree("subclass", i, inside),
                ccf_median=float(np.median(delta[ok])), ccf_p25=float(np.percentile(delta[ok], 25)),
                ccf_p75=float(np.percentile(delta[ok], 75)), inside=float(inside.mean()),
                annotated=float((~pd.isna(obs[0]["region"])).mean()))


res, rigid = d["result"], d["rigid"]
base = rigid.source_transformed
last = {}
for stage, step, lattice, theta in d["snapshots"]:
    last[(stage, step)] = base + lattice.displacement(base, theta)
stages = {"centred input": d["raw_coords"][0], "perturbed input": d["perturbed"], "rigid": base,
          "affine": last[("affine", 0)], "stage A": [v for (s, _), v in last.items() if s == "image"][-1],
          "stage B": res.transform()}
out = {name: score(xy) for name, xy in stages.items()}

# same pipeline from two other rigid initialisations
features = [np.concatenate(e, 1) for e in d["embeddings"]]
dm, cfg = d["domains"], d["config"]
inits = {"unperturbed": d["reference"].source_transformed,
         "tolerance 0.5": manta.align_rigid(d["perturbed"], target, *features, pair_config(fold_threshold=0.5), verbose=False).source_transformed}
final = {"worked example": res.transform()}
for name, xy in inits.items():
    r = manta.align_non_rigid(xy, target, dm.posteriors(0), dm.posteriors(1), dm.prior(), [dm.membership(l) for l in dm.levels],
                              config=cfg, verbose=False)
    final[name] = r.transform()
    out[f"rigid ({name})"], out[f"final ({name})"] = score(xy), score(r.transform())
    delta = np.linalg.norm(final[name] - final["worked example"], axis=1)
    out[f"difference to {name}"] = dict(median=float(np.median(delta)), p95=float(np.percentile(delta, 95)), rms=float(np.sqrt((delta ** 2).mean())))
json.dump(out, open(RAW / "eval_pair.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: round(b, 3) for a, b in v.items()})
