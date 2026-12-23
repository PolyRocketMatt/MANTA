import pickle, numpy as np
from figstyle import *
from common import RAW
d = pickle.load(open(RAW / "pair_75_76.pkl", "rb"))
c, dm, emb = d["raw_coords"], d["domains"], d["embeddings"]
print({k: getattr(d["result"], k) for k in ("sigma2", "w", "nu", "alpha", "score", "deff", "dof")}, d["result"].lattice.shape, d["result"].lattice.h, d["result"].post_lattice.shape)
print("ptp", [np.ptp(x, axis=0) for x in c], "spacing", [manta.core.graph.median_spacing(x) for x in c])
fig, ax = plt.subplots(4, 6, figsize=(18, 12))
manta.plotting.plot_embedding_components(c[0], emb[0], "pca", range(6), ax[0]); manta.plotting.plot_embedding_components(c[0], emb[0], "nmf", range(6), ax[1])
manta.plotting.plot_embedding_components(c[0], emb[0], "nmf", range(6, 12), ax[2])
for i in (0, 1):
    for j, l in enumerate((4, 8, 16)):
        manta.plotting.plot_domains(c[i], dm.labels(i, l), ax=ax[3, 3 * i + j], n_domains=l)
fig.savefig("/tmp/look.png", dpi=70); import shutil; shutil.copy("/tmp/look.png", RAW / "logs/look.png")
