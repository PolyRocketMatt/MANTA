"""All data figures of the report. usage: make_figures.py [figure ...] (default: all, in parallel)"""
import json
import pickle
import sys

import numpy as np
from joblib import Parallel, delayed
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import manta
from common import RAW, pair_config
from figstyle import (ACCENT, GREEN, GREY, MID, RED, SOURCE, STAGES, TARGET, WIDTH, letters, plt, save, scalebar)
from manta.core.graph import random_walk
from manta.core.mesh import Mesh
from manta.plotting._style import _tissue_axes, add_colorbar, domain_palette
from manta.plotting.displacement import displacement_grid
from manta.registration import pairwise_rigid as pr
from manta.registration._common import _channels, _occupied_area


def pair():
    return pickle.load(open(RAW / "pair_75_76.pkl", "rb"))


def bare(ax):
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


# ---------------------------------------------------------------- thumbnails used inside the TikZ diagrams
def fig_thumbs():
    d = pair()
    dm, res = d["domains"], d["result"]
    src, tgt = d["raw_coords"]

    def thumb(name, draw, size=1.5):
        fig, ax = plt.subplots(figsize=(size, size))
        draw(ax)
        bare(ax)
        ax.set_title("")
        if ax.get_legend():
            ax.get_legend().remove()
        save(fig, f"thumb_{name}")

    thumb("cells_a", lambda ax: ax.scatter(*d["perturbed"].T, s=0.25, c=SOURCE, lw=0, rasterized=True))
    thumb("cells_b", lambda ax: ax.scatter(*tgt.T, s=0.25, c=TARGET, lw=0, rasterized=True))
    for i, name in ((0, "a"), (1, "b")):
        thumb(f"nmf_{name}", lambda ax: manta.plotting.plot_feature([src, tgt][i], d["embeddings"][i][1][:, 6], ax=ax, s=0.3, colorbar=False,
              vmin=0, vmax=np.percentile(d["embeddings"][i][1][:, 6], 99)))
        thumb(f"domains_{name}", lambda ax: manta.plotting.plot_domains([src, tgt][i], dm.labels(i, 16), ax=ax, n_domains=16, s=0.3))
    thumb("rigid", lambda ax: manta.plotting.plot_overlay(d["rigid"].source_transformed, tgt, ax=ax, s=0.25, max_points=None))
    thumb("final", lambda ax: manta.plotting.plot_overlay(res.transform(), tgt, ax=ax, s=0.25, max_points=None))
    grid = displacement_grid(res, resolution=150)
    thumb("field", lambda ax: manta.plotting.plot_displacement_quiver(None, ax=ax, grid=grid, every=11, background=None, color=ACCENT))
    pts = res.source_coords
    merge = dm.membership(8)
    channel = (dm.posteriors(0) @ merge)[:, structure_domain(dm, 8)]
    mesh = Mesh.covering([pts], 30.0, 240.0)
    image = mesh.blur(mesh.splat(pts, channel), 60.0)[..., 0]
    thumb("density", lambda ax: ax.imshow(image.T, origin="lower", cmap="viridis"))
    sd = displacement_grid(res, resolution=120)
    value = np.ma.array(res.displacement_sd(sd["points"]).reshape(sd["mask"].shape), mask=sd["mask"])
    thumb("sd", lambda ax: ax.imshow(value, origin="lower", cmap="cividis", vmax=np.percentile(value.compressed(), 99)))


def structure_domain(dm, level):
    """Domain (at ``level``) that contains the NMF-independent layer domain used in overlays: the coarse domain covering
    the smallest share of the section at level 4 above 10 %, and its largest child at finer levels."""
    share = dm.prior(4)
    parent = int(np.argmin(np.where(share > 0.10, share, np.inf)))
    if level == 4:
        return parent
    child_mass = np.array([dm.pi_[(dm.membership(level)[:, c] > 0) & (dm.membership(4)[:, parent] > 0)].sum() for c in range(level)])
    return int(child_mass.argmax())


# ---------------------------------------------------------------- representation and domains
def fig_representation():
    d = pair()
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.35), gridspec_kw=dict(wspace=0.12, hspace=0.12, left=0.03, right=0.99))
    for i, name in enumerate(("section 75", "section 76")):
        xy, (pca, nmf) = d["raw_coords"][i], d["embeddings"][i]
        limits = [np.percentile(np.abs(np.r_[d["embeddings"][0][0][:, c], d["embeddings"][1][0][:, c]]), 99) for c in (0, 1)]
        tops = [np.percentile(np.r_[d["embeddings"][0][1][:, c], d["embeddings"][1][1][:, c]], 99) for c in (0, 6)]
        for j, (values, kw, title) in enumerate((
                (pca[:, 0], dict(cmap="RdBu_r", vmin=-limits[0], vmax=limits[0]), "joint PC 1"),
                (pca[:, 1], dict(cmap="RdBu_r", vmin=-limits[1], vmax=limits[1]), "joint PC 2"),
                (nmf[:, 0], dict(cmap="viridis", vmin=0, vmax=tops[0]), "joint NMF factor 1"),
                (nmf[:, 6], dict(cmap="viridis", vmin=0, vmax=tops[1]), "joint NMF factor 7"))):
            manta.plotting.plot_feature(xy, values, ax=axes[i, j], s=0.35, title=title if i == 0 else None, **kw)
        axes[i, 0].set_ylabel(name)
    scalebar(axes[0, 0])
    letters(axes[0], dx=0)
    save(fig, "representation")


def fig_domains():
    d = pair()
    dm = d["domains"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.1), gridspec_kw=dict(wspace=0.06, hspace=0.06, left=0.03, right=0.99))
    for i in (0, 1):
        for j, level in enumerate(dm.levels):
            manta.plotting.plot_domains(d["raw_coords"][i], dm.labels(i, level), ax=axes[i, j], n_domains=level, s=0.5,
                                        title=f"$K_\\ell$ = {level} domains" if i == 0 else None)
        axes[i, 0].set_ylabel(f"section {75 + i}")
    scalebar(axes[0, 0])
    letters(axes[0], dx=0)
    save(fig, "domains")


def fig_potts():
    """Where the spatial coherence of the domains comes from: mixture without diffusion, with diffusion, and with Potts coupling."""
    from scipy.optimize import linear_sum_assignment
    d = pair()
    dm, xy = d["domains"], d["raw_coords"][0]
    slices = [manta.Slice(coords=c, X=np.zeros((len(c), 1))) for c in d["raw_coords"]]
    zero = lambda model: manta.domains.potts_mean_field(model.loglik_[0], np.log(model.gmm.weights_ + 1e-12), random_walk(model.graphs[0]), model.beta, 0)
    plain = manta.DomainModel(n_domains=16, levels=(4, 8), seed=42, n_diffusion=0).fit(slices, d["embeddings"], graphs=dm.graphs)
    labels = [zero(plain).argmax(1), zero(dm).argmax(1), dm.post_[0].argmax(1)]
    table = np.zeros((16, 16))
    np.add.at(table, (labels[0], labels[2]), 1)
    labels[0] = linear_sum_assignment(-table)[1][labels[0]]                          # same colours as the final domains
    W = random_walk(dm.graphs[0])
    rows = np.repeat(np.arange(len(xy)), np.diff(W.indptr))
    agreement = [float((l[rows] == l[W.indices]).mean()) for l in labels]
    json.dump(dict(agreement=agreement, changed=float((labels[1] != labels[2]).mean())), open(RAW / "potts.json", "w"))
    x0, y0, side = -1900.0, 500.0, 1300.0
    box = (xy[:, 0] > x0) & (xy[:, 0] < x0 + side) & (xy[:, 1] > y0) & (xy[:, 1] < y0 + side)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.75), gridspec_kw=dict(wspace=0.08, left=0.01, right=0.99))
    manta.plotting.plot_domains(xy, labels[2], ax=axes[0], n_domains=16, s=0.3, title="section 75")
    axes[0].add_patch(Rectangle((x0, y0), side, side, fill=False, ec=RED, lw=1.0))
    for ax, l, title in zip(axes[1:], labels, ("mixture, no diffusion", "+ diffusion", "+ Potts coupling")):
        manta.plotting.plot_domains(xy[box], l[box], ax=ax, n_domains=16, s=2.2, title=title)
        ax.set_xlim(x0, x0 + side), ax.set_ylim(y0, y0 + side)
    scalebar(axes[1], 200)
    letters(axes)
    save(fig, "potts")


# ---------------------------------------------------------------- rigid alignment
def rigid_stages(d, source, tolerance=None):
    """Replay of align_rigid that keeps every intermediate: pose before each stage, matched centroids and inliers."""
    cfg, tgt = d["config"], d["raw_coords"][1]
    if tolerance is not None:
        cfg = pair_config(fold_threshold=tolerance)
    features = [np.concatenate(e, 1) for e in d["embeddings"]]
    R, t, stages = np.eye(2), np.zeros(2), []
    for size in sorted(cfg.scales, reverse=True):
        moved = pr._apply_transform(source, R, t, 1.0)
        a, b = pr._aggregate(moved, features[0], size, cfg), pr._aggregate(tgt, features[1], size, cfg)
        i, j, _ = pr._match_voxels(a["X"], b["X"], cfg)
        p, q = a["centroid"][i], b["centroid"][j]
        fit = pr._ransac(p, q, size, cfg, np.minimum(a["counts"][i], b["counts"][j]))
        R, t = fit.R @ R, fit.R @ t + fit.t
        stages.append(dict(size=size, before=moved, after=pr._apply_transform(source, R, t, 1.0), p=p, q=q, inliers=fit.inliers, tolerance=fit.threshold,
                           residual=np.linalg.norm(p @ fit.R.T + fit.t - q, axis=1), n_source=len(a["X"]), n_target=len(b["X"]),
                           angle=float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))))
    return R, t, stages


def frame(ax, points, pad=250):
    lo, hi = points.min(0) - pad, points.max(0) + pad
    ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1])


def match_panel(ax, stage, keep, target, colour, everything):
    """Matches of one stage: source centroid (orange) joined to its target centroid (blue)."""
    ax.scatter(*target[::4].T, s=0.2, c=TARGET, alpha=0.18, lw=0, rasterized=True)
    ax.scatter(*stage["before"][::4].T, s=0.2, c=SOURCE, alpha=0.18, lw=0, rasterized=True)
    ax.add_collection(LineCollection(np.stack([stage["p"][keep], stage["q"][keep]], 1), colors=colour, lw=0.7, alpha=0.9))
    ax.scatter(*stage["p"][keep].T, s=5, c=SOURCE, ec="k", lw=0.25, zorder=5)
    ax.scatter(*stage["q"][keep].T, s=5, c=TARGET, ec="k", lw=0.25, zorder=5)
    _tissue_axes(ax)
    frame(ax, everything)


def match_legend(fig, y):
    handles = [Line2D([], [], marker="o", ls="", color=SOURCE, mec="k", mew=0.3, ms=3.5), Line2D([], [], marker="o", ls="", color=TARGET, mec="k", mew=0.3, ms=3.5),
               Line2D([], [], color=GREEN, lw=1.2), Line2D([], [], color=RED, lw=1.2)]
    fig.legend(handles, ["source bin centroid", "target bin centroid", "accepted match", "rejected match"], loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, y), handletextpad=0.4)


def fig_rigid_poses():
    d = pair()
    tgt = d["raw_coords"][1]
    R, t, stages = rigid_stages(d, d["perturbed"])
    assert np.allclose(R, d["rigid"].R) and np.allclose(t, d["rigid"].t)                # the replay reproduces align_rigid
    ideal = np.degrees(np.arctan2(d["reference"].R[1, 0], d["reference"].R[0, 0])) - d["angle"]
    everything = np.r_[tgt, *(s["before"] for s in stages)]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.85), gridspec_kw=dict(wspace=0.05, left=0.01, right=0.99))
    poses = [(stages[0]["before"], "input", -ideal)] + [(s["after"], f"after $b$ = {s['size']:.0f} µm", s["angle"] - ideal) for s in stages]
    for ax, (xy, title, error) in zip(axes, poses):
        manta.plotting.plot_overlay(xy, tgt, ax=ax, title=title, s=0.25, max_points=None, legend=False)
        frame(ax, everything)
        ax.text(0.97, 0.03, f"{error:+.1f}°", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=3.5) for c in (SOURCE, TARGET)]
    fig.legend(handles, ["source (75, rotated copy)", "target (76)"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07), handletextpad=0.2)
    scalebar(axes[0])
    letters(axes)
    save(fig, "rigid_poses")


def matches_figure(tolerance, name):
    d = pair()
    tgt = d["raw_coords"][1]
    _, _, stages = rigid_stages(d, d["perturbed"], tolerance)
    everything = np.r_[tgt, stages[0]["before"]]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.35), gridspec_kw=dict(wspace=0.05, hspace=0.13, left=0.04, right=0.99))
    for col, s in enumerate(stages):
        for row, (keep, colour, word) in enumerate(((s["inliers"], GREEN, "accepted"), (~s["inliers"], RED, "rejected"))):
            match_panel(axes[row, col], s, keep, tgt, colour, everything)
            axes[row, col].set_title(f"$b$ = {s['size']:.0f} µm: {keep.sum()} of {len(keep)} {word}")
    axes[0, 0].set_ylabel("accepted"), axes[1, 0].set_ylabel("rejected")
    scalebar(axes[0, 0])
    letters(axes)
    match_legend(fig, -0.01)
    save(fig, name)


def fig_rigid_matches():
    matches_figure(None, "rigid_matches")


def fig_rigid_matches_wide():
    matches_figure(0.5, "rigid_matches_wide")


def fig_rigid_residuals():
    """Residual of every match under the fitted transform of its stage, for the implemented and the intended tolerance."""
    d = pair()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), sharey=True, gridspec_kw=dict(wspace=0.08, left=0.09, right=0.99))
    out = {}
    for ax, tolerance, title in zip(axes, (None, 0.5), ("tolerance 0.1 $b$ (as implemented)", "tolerance 0.5 $b$ (value of ransac_threshold)")):
        _, _, stages = rigid_stages(d, d["perturbed"], tolerance)
        out[str(tolerance or 0.1)] = [dict(size=s["size"], matches=len(s["p"]), accepted=int(s["inliers"].sum()), angle=s["angle"], n_source=s["n_source"], n_target=s["n_target"],
                                           median_rejected=float(np.median(s["residual"][~s["inliers"]] / s["size"]))) for s in stages]
        rng = np.random.default_rng(0)
        for x, s in enumerate(stages):
            jitter = x + rng.uniform(-0.22, 0.22, len(s["p"]))
            for keep, colour in ((s["inliers"], GREEN), (~s["inliers"], RED)):
                ax.plot(jitter[keep], np.maximum(s["residual"][keep] / s["size"], 1e-2), "o", ms=2.6, color=colour, mew=0, alpha=0.8)
        ax.axhline(tolerance or 0.1, color="k", lw=0.8, ls="--")
        ax.set_yscale("log"), ax.set_xticks(range(3), [f"{s['size']:.0f}" for s in stages]), ax.set_xlabel("bin size $b$ (µm)"), ax.set_title(title)
    axes[0].set_ylabel("residual / bin size")
    fig.legend([Line2D([], [], marker="o", ls="", color=c, ms=3) for c in (GREEN, RED)] + [Line2D([], [], color="k", lw=0.8, ls="--")],
               ["accepted match", "rejected match", "tolerance"], frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.53, -0.24))
    json.dump(out, open(RAW / "rigid_stages.json", "w"), indent=1)
    letters(axes)
    save(fig, "rigid_residuals")


# ---------------------------------------------------------------- densities
def level_states(d):
    """(sigma, domain level, lattice, theta before, theta after) of every stage-A level of the worked example."""
    snap = [s for s in d["snapshots"] if s[0] in ("affine", "image")]
    sigmas = [h["sigma"] for h in d["result"].history_image]
    counts = [h["K"] for h in d["result"].history_image]
    return [(sig, K, s[2], s[3]) for sig, K, s in zip(sigmas, counts, snap)]


def fig_splat():
    d = pair()
    xy, dm = d["result"].source_coords, d["domains"]
    c = structure_domain(dm, 8)
    channel = (dm.posteriors(0) @ dm.membership(8))[:, c]
    sigma = d["result"].history_image[-1]["sigma"]
    h = sigma / 2
    x0, y0, side = -1650.0, 1000.0, 420.0
    inside = (xy[:, 0] > x0) & (xy[:, 0] < x0 + side) & (xy[:, 1] > y0) & (xy[:, 1] < y0 + side)
    mesh = Mesh.covering([xy], h, 4 * sigma)
    mass = mesh.splat(xy, channel)
    scale = _occupied_area(xy) / len(xy) / h ** 2
    images = [mass[..., 0] * scale, mesh.blur(mass, sigma)[..., 0] * scale]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05), gridspec_kw=dict(wspace=0.32, left=0.01, right=0.95))
    sc = axes[0].scatter(*xy[inside].T, c=channel[inside], cmap="viridis", s=7, lw=0.2, ec="0.3", vmin=0, vmax=1)
    add_colorbar(sc, axes[0], "$r^A_{ic}$")
    extent = (mesh.origin[0] - h / 2, mesh.origin[0] + (mesh.shape[0] - 0.5) * h, mesh.origin[1] - h / 2, mesh.origin[1] + (mesh.shape[1] - 0.5) * h)
    for ax, image, label in zip(axes[1:], images, ("mass / $h^2$ (scaled)", "density $I_c$")):
        window = image[(int((x0 - mesh.origin[0]) / h)):(int((x0 + side - mesh.origin[0]) / h)), (int((y0 - mesh.origin[1]) / h)):(int((y0 + side - mesh.origin[1]) / h))]
        im = ax.imshow(image.T, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=np.percentile(window, 99.5))
        add_colorbar(im, ax, label)
    for ax, title in zip(axes, ("cells with soft label", "bilinear deposit", "Gaussian blur")):
        _tissue_axes(ax, title)
        ax.set_xlim(x0, x0 + side), ax.set_ylim(y0, y0 + side)
        ax.set_xticks(np.arange(axes[0].get_xlim()[0], x0 + side, h), minor=True)
    for x in mesh.origin[0] + h * np.arange(mesh.shape[0]):
        axes[0].axvline(x, color="0.85", lw=0.35, zorder=0)
    for y in mesh.origin[1] + h * np.arange(mesh.shape[1]):
        axes[0].axhline(y, color="0.85", lw=0.35, zorder=0)
    for ax in axes:
        ax.tick_params(which="both", length=0)
    scalebar(axes[0], 100)
    letters(axes, dx=0)
    save(fig, "splat")


def fig_density():
    d = pair()
    dm, xy, tgt = d["domains"], d["result"].source_coords, d["raw_coords"][1]
    states = level_states(d)
    areas = [_occupied_area(xy), _occupied_area(tgt)]
    fig, axes = plt.subplots(3, len(states), figsize=(WIDTH, 3.95), gridspec_kw=dict(wspace=0.06, hspace=0.06, left=0.05, right=0.93))
    for col, (sigma, K, lattice, theta) in enumerate(states):
        warped = xy + lattice.displacement(xy, theta)
        h = sigma / 2
        merge = dm.membership(K)
        ca, cb, weights = _channels(dm.posteriors(0) @ merge, dm.posteriors(1) @ merge, dm.prior() @ merge)
        mesh = Mesh.covering([warped, tgt], h, 4 * sigma)
        A = mesh.blur(mesh.splat(warped, ca), sigma) / h ** 2 * areas[0] / len(xy)
        B = mesh.blur(mesh.splat(tgt, cb), sigma) / h ** 2 * areas[1] / len(tgt)
        c = 1 + structure_domain(dm, K)
        extent = (mesh.origin[0], mesh.origin[0] + mesh.shape[0] * h, mesh.origin[1], mesh.origin[1] + mesh.shape[1] * h)
        for row, (image, kw) in enumerate(((A[..., c], dict(cmap="viridis", vmin=0, vmax=1)), (B[..., c], dict(cmap="viridis", vmin=0, vmax=1)),
                                           (A[..., c] - B[..., c], dict(cmap="RdBu_r", vmin=-0.5, vmax=0.5)))):
            im = axes[row, col].imshow(image.T, origin="lower", extent=extent, **kw)
            _tissue_axes(axes[row, col])
            axes[row, col].set_facecolor(plt.get_cmap("viridis")(0.0) if row < 2 else plt.get_cmap("RdBu_r")(0.5))
            axes[row, col].set_xlim(tgt[:, 0].min() - 350, tgt[:, 0].max() + 350)
            axes[row, col].set_ylim(tgt[:, 1].min() - 350, tgt[:, 1].max() + 350)
            if col == len(states) - 1:
                box = axes[row, col].get_position()
                cax = fig.add_axes([box.x1 + 0.008, box.y0 + 0.01, 0.010, box.height - 0.02])
                fig.colorbar(im, cax=cax)
        axes[0, col].set_title(f"$\\sigma$ = {sigma:.0f} µm\n{K} domains", fontsize=7.5)
    for row, name in enumerate(("source $I^A_c$", "target $I^B_c$", "$I^A_c - I^B_c$")):
        axes[row, 0].set_ylabel(name)
    save(fig, "density")


def fig_levels():
    d = pair()
    xy = d["result"].source_coords
    states = level_states(d)
    names = ["affine"] + [f"level {i}" for i in range(2, len(states) + 1)] + ["point stage"]
    fields = [(s[2], s[3]) for s in states] + [(d["result"].lattice, d["result"].theta)]
    fig, axes = plt.subplots(2, 6, figsize=(WIDTH, 2.4), gridspec_kw=dict(wspace=0.05, hspace=0.08, left=0.05, right=0.93))
    affine_grid = displacement_grid(None, coords=xy, lattice=fields[0][0], theta=fields[0][1], resolution=140, mask_factor=9)
    grids = [displacement_grid(None, coords=xy, lattice=l, theta=t, resolution=140, mask_factor=9) for l, t in fields]
    top = np.percentile(np.linalg.norm(grids[-1]["disp"], axis=2)[~grids[-1]["mask"]], 99)
    increments = [g["disp"] - (grids[i - 1]["disp"] if i else 0) for i, g in enumerate(grids)]
    step_top = np.percentile([np.linalg.norm(i, axis=2)[~affine_grid["mask"]] for i in increments[1:]], 99.5)
    for col, (g, name) in enumerate(zip(grids, names)):
        manta.plotting.plot_displacement_heatmap(ax=axes[0, col], grid=g, vmax=top, colorbar=False, title=name)
        manta.plotting.plot_displacement_quiver(None, ax=axes[0, col], grid=g, every=20, background=None, color="w", scale=3)
        axes[0, col].set_title(name)
        lattice = fields[col][0]
        if col:
            nodes = lattice.nodes
            axes[1, col].scatter(*nodes.T, s=0.6, c="0.45", lw=0, zorder=0)
            values = np.ma.array(np.linalg.norm(increments[col], axis=2), mask=g["mask"])
            im1 = axes[1, col].imshow(values, origin="lower", extent=g["extent"], cmap="viridis", vmin=0, vmax=step_top, alpha=0.95)
            _tissue_axes(axes[1, col])
            axes[1, col].set_xlim(g["extent"][0] - 250, g["extent"][1] + 250), axes[1, col].set_ylim(g["extent"][2] - 250, g["extent"][3] + 250)
        else:
            axes[1, col].axis("off")
    for row, im in ((0, axes[0, -1].images[0]), (1, im1)):
        box = axes[row, -1].get_position()
        cb = fig.colorbar(im, cax=fig.add_axes([box.x1 + 0.008, box.y0 + 0.01, 0.010, box.height - 0.02]))
        cb.set_label(("|d| (µm)", "|Δd| (µm)")[row])
    axes[0, 0].set_ylabel("total field")
    axes[1, 1].set_ylabel("increment")
    save(fig, "levels")


# ---------------------------------------------------------------- point stage and result
def fig_convergence():
    d = pair()
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.55), gridspec_kw=dict(wspace=0.52, left=0.07, right=0.99))
    manta.plotting.plot_convergence(d["result"], axes=axes)
    h = [x for x in d["result"].history_point if "iter" in x]
    axes[3].semilogy([x["iter"] for x in h], [x["change"] for x in h], "o-", ms=2)
    axes[3].axhline(0.01 * manta.core.graph.median_spacing(d["result"].source_coords), color="0.4", ls="--", lw=0.8)
    axes[3].set_ylabel("largest step (µm)"), axes[3].set_xlabel("iteration")
    axes[2].set_ylabel(r"$\alpha\,/\,\alpha^{(1)}$"), axes[1].set_ylabel("$w$, $\\nu$"), axes[0].set_ylabel("$\\sigma$ (µm)")
    for ax in axes:
        for line in ax.lines:
            line.set_markersize(2), line.set_linewidth(1)
    for line in [axes[0].lines[0], axes[1].lines[0], axes[2].lines[0], axes[3].lines[0]]:
        line.set_color(MID)
    axes[1].lines[1].set_color(GREEN), axes[1].legend(["$w$", "$\\nu$"], frameon=False)
    letters(axes, dx=-24)
    save(fig, "convergence")


def fig_overlay():
    d = pair()
    dm, res, tgt = d["domains"], d["result"], d["raw_coords"][1]
    keep = [dm.labels(i, 8) == 1 for i in (0, 1)]                                       # thin layer of the hippocampal formation
    stages = [("input", d["perturbed"]), ("rigid", d["rigid"].source_transformed), ("affine", None), ("final", res.transform())]
    affine = d["snapshots"][0]
    base = d["rigid"].source_transformed
    stages[2] = ("affine", base + affine[2].displacement(base, affine[3]))
    layer = tgt[keep[1]]
    layer = layer[np.abs(layer - np.median(layer, 0)).max(1) < 1200]                    # leave out isolated cells elsewhere
    lo, hi = np.percentile(layer, [1, 99], axis=0)
    side = float((hi - lo).max()) + 250.0
    x0, y0 = (lo + hi) / 2 - side / 2
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.45), gridspec_kw=dict(wspace=0.05, hspace=0.06, left=0.04, right=0.99))
    for col, (name, xy) in enumerate(stages):
        manta.plotting.plot_overlay(xy, tgt, ax=axes[0, col], title=name, s=0.25, max_points=None, legend=False)
        manta.plotting.plot_overlay(xy[keep[0]], tgt[keep[1]], ax=axes[1, col], s=1.6, max_points=None, legend=False, alpha=0.7)
        lo, hi = tgt.min(0) - 300, tgt.max(0) + 300
        axes[0, col].set_xlim(lo[0], hi[0]), axes[0, col].set_ylim(lo[1], hi[1])
        if col:
            axes[1, col].set_xlim(x0, x0 + side), axes[1, col].set_ylim(y0, y0 + side)
            axes[0, col].add_patch(Rectangle((x0, y0), side, side, fill=False, ec=RED, lw=0.9))
        else:
            axes[1, col].set_xlim(lo[0], hi[0]), axes[1, col].set_ylim(lo[1], hi[1])
            for collection in axes[1, col].collections:
                collection.set_sizes([0.5])
    axes[0, 0].set_ylabel("all cells"), axes[1, 0].set_ylabel("one domain")
    scalebar(axes[0, 0]), scalebar(axes[1, 1], 500)
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=3.5) for c in (SOURCE, TARGET)]
    fig.legend(handles, ["source (75)", "target (76)"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2)
    letters(axes[0], dx=0)
    save(fig, "overlay")


def fig_field():
    d = pair()
    res = d["result"]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.65), gridspec_kw=dict(wspace=0.34, left=0.01, right=0.96))
    g = displacement_grid(res, resolution=220, mask_factor=9)
    manta.plotting.plot_displacement_heatmap(component="x", ax=axes[0], grid=g, title="$d_x$ (µm)")
    manta.plotting.plot_displacement_heatmap(component="y", ax=axes[1], grid=g, title="$d_y$ (µm)")
    manta.plotting.plot_jacobian(res, ax=axes[2], title="det $\\nabla\\varphi$", vrange=0.25)
    manta.plotting.plot_displacement_sd(res, ax=axes[3], title="posterior sd (µm)")
    for cax in fig.axes[4:]:
        cax.set_ylabel("")
    letters(axes, dx=0)
    save(fig, "field")


def fig_diagnostics():
    res = pair()["result"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0), gridspec_kw=dict(wspace=0.32, left=0.01, right=0.95))
    manta.plotting.plot_support(res, ax=axes[0], title="support (source)")
    manta.plotting.plot_entropy(res, ax=axes[1], title="match entropy (target)")
    manta.plotting.plot_outlier_probability(res, ax=axes[2], title="outlier probability (target)")
    for ax in axes:
        ax.collections[0].set_sizes([0.7])
    letters(axes, dx=0)
    save(fig, "diagnostics")


# ---------------------------------------------------------------- evaluation
def fig_evaluation():
    e = json.load(open(RAW / "eval_pair.json"))
    sweep = json.load(open(RAW / "rigid_sweep.json"))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.95), gridspec_kw=dict(wspace=0.5, left=0.07, right=0.99, width_ratios=(1, 1, 1.1)))
    names, labels = ["perturbed input", "rigid", "affine", "stage A", "stage B"], ["rotated input", "rigid", "affine", "image", "point"]
    x = np.arange(len(names))
    axes[0].plot(x, [100 * e[n]["region"] for n in names], "o-", ms=4, color=MID)
    axes[0].set_ylabel("same CCF region (%)"), axes[0].set_ylim(0, 85)
    axes[0].axhline(100 * e["centred input"]["region"], color="0.45", ls="--", lw=0.8), axes[0].text(4.1, 100 * e["centred input"]["region"] - 2, "original pose", ha="right", va="top", fontsize=6, color="0.35")
    mid = [e[n]["ccf_median"] for n in names]
    axes[1].fill_between(x, [e[n]["ccf_p25"] for n in names], [e[n]["ccf_p75"] for n in names], color=MID, alpha=0.18, lw=0, label="IQR")
    axes[1].plot(x, mid, "o-", ms=4, color=MID, label="median")
    axes[1].set_ylabel("in-plane CCF distance (µm)"), axes[1].set_yscale("log"), axes[1].set_ylim(40, 2500)
    axes[1].axhline(e["centred input"]["ccf_median"], color="0.45", ls="--", lw=0.8, label="original pose"), axes[1].legend(frameon=False, fontsize=6)
    for ax in axes[:2]:
        ax.set_xticks(x, labels, rotation=35, ha="right", rotation_mode="anchor")
    rows = [r for r in sweep if r["tolerance"] == 0.1]
    axes[2].axhline(0, color="0.6", lw=0.7)
    axes[2].plot([r["angle"] for r in rows], [r["net_angle"] for r in rows], "o", ms=2.6, color=SOURCE, alpha=0.7, mew=0)
    axes[2].set_xlabel("rotation applied to section 75 (°)"), axes[2].set_ylabel("net angle after rigid (°)")
    axes[2].set_xticks([-180, -90, 0, 90, 180]), axes[2].set_ylim(-20, 20)
    letters(axes, dx=-24)
    save(fig, "evaluation")


def fig_known_warp():
    rows = [r for s in (0, 1, 2) for r in json.load(open(RAW / f"known_warp_{s}.json"))]
    ex = np.load(RAW / "known_warp_example.npz")
    amps = sorted({r["amplitude"] for r in rows})
    mean = lambda key: np.array([np.mean([r[key] for r in rows if r["amplitude"] == a]) for a in amps])
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.85), gridspec_kw=dict(wspace=0.5, left=0.06, right=0.99, width_ratios=(1.1, 0.9, 1.25, 1.25)))
    for key, colour, label in (("before", "0.55", "before"), ("manta", MID, "MANTA")):
        axes[0].fill_between(amps, mean(f"{key}_25"), mean(f"{key}_75"), color=colour, alpha=0.18, lw=0)
        axes[0].plot(amps, mean(f"{key}_50"), "o-", ms=3, color=colour, label=label)
    axes[0].set_xlabel("rms displacement (µm)"), axes[0].set_ylabel("cell error (µm)"), axes[0].legend(frameon=False)
    axes[1].axhline(95.4, color="0.4", ls="--", lw=0.8)
    for s in (0, 1, 2):
        own = [r for r in rows if r["seed"] == s]
        axes[1].plot([r["amplitude"] for r in own], [100 * r["within_2sd"] for r in own], "o", ms=2.6, color=SOURCE, mew=0)
    axes[1].plot(amps, 100 * mean("within_2sd"), "-", color=SOURCE)
    axes[1].set_ylim(40, 100), axes[1].set_xlabel("rms displacement (µm)"), axes[1].set_ylabel("within 2 sd (%)")
    error = [np.linalg.norm(ex[k] - ex["truth"], axis=1) for k in ("displaced", "mapped")]
    for ax, e, title in zip(axes[2:], error, ("before", "after")):
        manta.plotting.plot_error_map(ex["truth"], e, ax=ax, vmax=np.percentile(error[0], 99), title=title)
        ax.collections[0].set_sizes([0.6])
    letters(axes[:2], dx=-24), letters(axes[2:], start=2)
    save(fig, "known_warp")


# ---------------------------------------------------------------- stack
def fig_stack():
    s = pickle.load(open(RAW / "stack_common_frame.pkl", "rb"))
    fig = plt.figure(figsize=(WIDTH, 2.6))
    for i, (xy, title) in enumerate(((s["centred"], "centred sections"), (s["aligned"], "assembled stack"))):
        ax = fig.add_axes([-0.02 + 0.5 * i, -0.04, 0.52, 1.06], projection="3d")
        manta.plotting.plot_stack_3d(xy, s["z"], labels=s["refined"], ax=ax, n_domains=16, per_section=6000, azim=-52, elev=16, z_exaggeration=6, s=0.5)
        for c in ax.collections:
            c.set_rasterized(True), c.set_linewidth(0)
        ax.set_title(title, y=0.97), ax.set_xticks([]), ax.set_zticks([]), ax.set_yticks([0, 400, 900])
        ax.set_ylabel("z (µm)", labelpad=-2), ax.tick_params(pad=-3), ax.set_xlabel("x", labelpad=-12), ax.set_zlabel("y", labelpad=-12)
    save(fig, "stack")


def fig_stack_fields():
    s = pickle.load(open(RAW / "stack_common_frame.pkl", "rb"))
    lattice, k = s["lattice"], s["sections"].index(75)
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH, 2.65), gridspec_kw=dict(wspace=0.05, hspace=0.06, left=0.05, right=0.93))
    show = [k - 2, k - 1, k, k + 1, k + 2]
    grids = {(f, j): displacement_grid(None, coords=s["start"][j], lattice=lattice, theta=s[f][j], resolution=130, mask_factor=9) for f in "uM" for j in show}
    top = {f: np.percentile(np.concatenate([np.linalg.norm(grids[f, j]["disp"], axis=2)[~grids[f, j]["mask"]] for j in show]), 99) for f in "uM"}
    for row, f in enumerate("uM"):
        for col, j in enumerate(show):
            manta.plotting.plot_displacement_heatmap(ax=axes[row, col], grid=grids[f, j], vmax=top[f], colorbar=False, title=" ")
            manta.plotting.plot_displacement_quiver(None, ax=axes[row, col], grid=grids[f, j], every=18, background=None, color="w", scale=(6 if f == "u" else 6))
            axes[row, col].set_title(f"section {s['sections'][j]}" if row == 0 else "")
        box = axes[row, -1].get_position()
        cb = fig.colorbar(axes[row, -1].images[0], cax=fig.add_axes([box.x1 + 0.008, box.y0 + 0.01, 0.010, box.height - 0.02]))
        cb.set_label(("|u| (µm)", "|M| (µm)")[row])
        axes[row, 0].set_ylabel(("artefact $u_a$", "anatomy $M_a$")[row])
    save(fig, "stack_fields")


def fig_stack_diagnostics():
    s = pickle.load(open(RAW / "stack_common_frame.pkl", "rb"))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), gridspec_kw=dict(wspace=0.24, left=0.07, right=0.99, width_ratios=(1.5, 1)))
    items = sorted(s["tau"].items())
    step = [b - a for (a, b), _ in items]
    axes[0].bar(np.arange(len(items)), [t for _, t in items], color=[MID if v == 1 else "#9CC3E0" for v in step])
    axes[0].set_xticks(np.arange(len(items)), [f"{s['sections'][a]}–{s['sections'][b]}" for (a, b), _ in items], rotation=60, ha="right", rotation_mode="anchor", fontsize=6)
    axes[0].set_ylabel("pair weight $\\tau_e$"), axes[0].set_ylim(0, 1.05)
    axes[0].legend([Rectangle((0, 0), 1, 1, color=MID), Rectangle((0, 0), 1, 1, color="#9CC3E0")], ["adjacent pair", "next-but-one pair"], frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2)
    inner = np.arange(1, len(s["z"]) - 1)
    for key, colour, label, marker in (("centred", "0.55", "centred", "s"), ("start", SOURCE, "rigid chain", "^"), ("aligned", MID, "assembled", "o")):
        axes[1].plot(inner, 1e3 * s[f"loso_{key}"]["excess"][inner], marker + "-", ms=3, color=colour, label=label)
    axes[1].set_xticks(inner, [s["sections"][i] for i in inner]), axes[1].set_xlabel("held-out section")
    axes[1].set_ylabel("excess divergence\n($10^{-3}$ bit)"), axes[1].legend(frameon=False), axes[1].set_ylim(0, None)
    letters(axes, dx=-24)
    save(fig, "stack_diagnostics")


# ---------------------------------------------------------------- benchmarks
def bench(backend):
    rows = [json.load(open(p)) for p in sorted((RAW / "bench").glob(f"{backend}_*.json"))]
    return sorted(rows, key=lambda r: r["n_source"] + r["n_target"])


def stage_times(row):
    """Median and range over the repeats of every stage (s); the non-rigid step is split into its three parts."""
    out = {}
    for stage in STAGES:
        v = [r["split"][stage] if stage in r["split"] else r["stages"][stage]["wall"] for r in row["runs"]]
        out[stage] = (np.median(v), min(v), max(v))
    total = [sum(r["stages"][s]["wall"] for s in ("representation", "domains", "rigid", "nonrigid")) for r in row["runs"]]
    out["total"] = (np.median(total), min(total), max(total))
    return out


STAGE_NAMES = {"representation": "representation", "domains": "domains", "rigid": "rigid", "image": "image stage", "point": "point stage", "posterior": "posterior"}


def fig_runtime():
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.0), gridspec_kw=dict(wspace=0.38, left=0.06, right=0.99))
    data = {b: bench(b) for b in ("numpy", "torch")}
    names = {"numpy": "CPU (8 cores)", "torch": "GPU + 8 cores"}
    for b, colour, marker in (("numpy", ACCENT, "o"), ("torch", GREEN, "s")):
        n = [(r["n_source"] + r["n_target"]) / 1e3 for r in data[b]]
        t = np.array([stage_times(r)["total"] for r in data[b]])
        axes[0].fill_between(n, t[:, 1], t[:, 2], color=colour, alpha=0.18, lw=0)
        axes[0].plot(n, t[:, 0], marker + "-", ms=3, color=colour, label=names[b])
        peak = [max(s["peak_rss"] for run in r["runs"] for s in run["stages"].values()) for r in data[b]]
        axes[3].plot(n, peak, marker + "-", ms=3, color=colour, label=names[b])
    vram = [max(m for _, _, m in r["gpu_trace"]) for r in data["torch"]]
    axes[3].plot([(r["n_source"] + r["n_target"]) / 1e3 for r in data["torch"]], vram, "s--", ms=3, color=GREEN, mfc="w", label="GPU memory")
    for ax, b in zip(axes[1:3], ("numpy", "torch")):
        n = [(r["n_source"] + r["n_target"]) / 1e3 for r in data[b]]
        v = np.array([[stage_times(r)[s][0] for s in STAGES] for r in data[b]]).T
        ax.stackplot(n, v, colors=list(STAGES.values()), lw=0, alpha=0.9)
        ax.set_title(names[b])
        ax.set_xlim(min(n), max(n))
    top = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes[:3]:
        ax.set_ylim(0, top)
    axes[0].set_title("total"), axes[3].set_title("peak memory")
    axes[0].set_ylabel("wall time (s)"), axes[3].set_ylabel("GiB")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6), axes[3].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 1.0)), axes[3].set_ylim(0, 9)
    for ax in axes:
        ax.set_xlabel("cells in pair (10³)"), ax.set_xticks([40, 60, 80, 100])
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in STAGES.values()]
    fig.legend(handles, [STAGE_NAMES[s] for s in STAGES], loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.24), handlelength=1, columnspacing=1.2)
    letters(axes, dx=-24)
    save(fig, "runtime")


def fig_traces():
    rows = {b: bench(b)[-1] for b in ("numpy", "torch")}
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 3.3), sharex="col", gridspec_kw=dict(wspace=0.2, hspace=0.18, left=0.08, right=0.99))
    for col, (b, title) in enumerate((("numpy", "CPU backend"), ("torch", "GPU backend"))):
        row = rows[b]
        trace, last = np.array(row["trace"]), row["runs"][-1]
        gpu = np.array(row["gpu_trace"]) if row["gpu_trace"] else None
        spans = [(n, a, e) for n, a, e in last["marks"] if n != "nonrigid"]
        start = next(a for n, a, _ in last["marks"] if n == "nonrigid")
        for part in ("image", "point", "posterior"):
            spans.append((part, start, start + last["split"][part]))
            start += last["split"][part]
        kernel = np.ones(5) / 5
        axes[0, col].plot(trace[:, 0], np.convolve(trace[:, 1], kernel, "same"), color=ACCENT, lw=0.8)
        axes[1, col].plot(trace[:, 0], trace[:, 2], color=ACCENT, lw=1.1, label="host")
        if gpu is not None:
            axes[1, col].plot(gpu[:, 0], gpu[:, 2], color=GREEN, lw=1.1, label="GPU")
            axes[2, col].plot(gpu[:, 0], gpu[:, 1], color=GREEN, lw=0.8)
            axes[1, col].legend(frameon=False, loc="upper right", ncol=2)
        else:
            axes[2, col].text(0.5, 0.5, "no GPU used", transform=axes[2, col].transAxes, ha="center", color=GREY)
        for ax in axes[:, col]:
            for name, a, e in spans:
                ax.axvspan(a, e, color=STAGES[name], alpha=0.22, lw=0)
            ax.set_xlim(0, max(e for _, _, e in spans))
        axes[0, col].set_title(title), axes[0, col].set_ylim(0, 9), axes[1, col].set_ylim(0, 7), axes[2, col].set_ylim(0, 105)
        axes[2, col].set_xlabel("time (s)")
    for ax, label in zip(axes[:, 0], ("CPU cores", "memory (GiB)", "GPU use (%)")):
        ax.set_ylabel(label)
    handles = [Rectangle((0, 0), 1, 1, color=c, alpha=0.35) for c in STAGES.values()]
    fig.legend(handles, [STAGE_NAMES[s] for s in STAGES], loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.11), handlelength=1, columnspacing=1.2)
    letters(axes[0], dx=-24)
    save(fig, "traces")


FIGURES = {k[4:]: v for k, v in dict(globals()).items() if k.startswith("fig_")}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)

    def run(name):
        try:
            FIGURES[name]()
        except Exception:
            import traceback
            print("FAILED", name, traceback.format_exc(), flush=True)
    Parallel(n_jobs=min(8, len(names)))(delayed(run)(n) for n in names)
