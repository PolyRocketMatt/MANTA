"""Plotting: every function in both backends, agreement between the backends, layout and compatibility."""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sp

import manta
from manta import plotting as mp

pytest.importorskip("plotly")


# ---------------------------------------------------------------- a small registration with all intermediate results
def _section(rng, n):
    """Cells of an ellipse with three bands of different expression."""
    xy = rng.uniform(-1, 1, (3 * n, 2))
    xy = xy[(xy ** 2).sum(1) < 1][:n] * [1500.0, 1100.0]
    band = np.digitize(xy[:, 1] + 200 * np.sin(xy[:, 0] / 500), [-350, 350])
    rate = np.full((3, 24), 0.4)
    for k in range(3):
        rate[k, 8 * k:8 * k + 8] = 5.0
    return xy, sp.csr_matrix(rng.poisson(rate[band]).astype(float))


@pytest.fixture(scope="session")
def pair():
    rng = np.random.default_rng(0)
    slices = [manta.Slice(*_section(rng, 1500), z=100.0 * k, name=f"s{k}") for k in range(2)]
    angle = np.deg2rad(8)
    slices[0].coords = slices[0].coords @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]).T + [120, -60]
    model, embeddings = manta.fit_joint_representation(slices, n_pcs=5, n_nmf=3, nmf_solver="sklearn", verbose=False)
    domains = manta.DomainModel(n_domains=6, levels=(2, 3), n_features=8, seed=0).fit(slices, embeddings)
    config = manta.PairwiseConfig(scales=(800.0, 400.0), min_bin_points=5, point_max_iter=4, max_control_points=200, ransac_threshold=0.4)
    features = [np.concatenate(e, 1) for e in embeddings]
    rigid = manta.align_rigid(slices[0].coords, slices[1].coords, *features, config, verbose=False)
    snapshots = []
    result = manta.align_non_rigid(rigid.source_transformed, slices[1].coords, domains.posteriors(0), domains.posteriors(1), domains.prior(),
                                   [domains.membership(level) for level in domains.levels], config=config, backend="numpy", verbose=False,
                                   callback=lambda stage, step, lattice, coefficients: snapshots.append((stage, step, lattice, coefficients.copy())))
    passes = mp.rigid_trace(slices[0].coords, slices[1].coords, *features, config)
    return dict(slices=slices, model=model, embeddings=embeddings, domains=domains, config=config, rigid=rigid, result=result,
                snapshots=snapshots, passes=passes, target=slices[1].coords, mapped=result.transform())


HISTORY = [dict(iteration=i, artefact_precision=30.0 + i, artefact_ridge=1.0, anatomy_precision_mean=2.0 + i, pair_weight_min=0.2, pair_weight_mean=0.9)
           for i in range(4)]

def jittered(d, shift=150.0):
    """Six copies of a section, the third one displaced, and their jitter."""
    coords = [d["target"] + [shift * (k == 2), 0.0] for k in range(6)]
    return coords, manta.metrics.surface_jitter(coords, 100.0 * np.arange(6), threshold=20.0)


# one call per plotting function; test_every_function_has_a_case fails if a function is missing
CASES = {
    "plot_slices": lambda d: dict(slices=[*d["slices"], d["mapped"]], ncols=2),
    "plot_overlay": lambda d: dict(source=d["mapped"], target=d["target"]),
    "plot_pairwise": lambda d: dict(source=d["result"].source_coords, target=d["target"], result=d["result"]),
    "plot_alignment_steps": lambda d: dict(steps={"input": d["slices"][0].coords, "final": d["mapped"]}, target=d["target"], region=(-500, 500, -500, 500)),
    "plot_density_overlay": lambda d: dict(source=d["mapped"], target=d["target"]),
    "plot_error_map": lambda d: dict(coords=d["target"], errors=np.abs(d["target"][:, 0]), seam=((0, 0), (1, 0)), circle=((0, 0), 300)),
    "plot_feature": lambda d: dict(coords=d["target"], values=d["embeddings"][1][1][:, 0]),
    "plot_embedding_components": lambda d: dict(coords=d["target"], embedding=d["embeddings"][1], kind="pca"),
    "plot_explained_variance": lambda d: dict(representation=d["model"]),
    "plot_gene_loadings": lambda d: dict(representation=d["model"], components=(0, 1)),
    "plot_section_mixing": lambda d: dict(embeddings=d["embeddings"]),
    "plot_domains": lambda d: dict(coords=d["target"], labels=d["domains"].labels(1), n_domains=6, domain_model=d["domains"], legend=True),
    "plot_domain_posterior": lambda d: dict(coords=d["target"], posteriors=d["domains"].posteriors(1), domain=0),
    "plot_domain_hierarchy": lambda d: dict(domain_model=d["domains"], section=1, coords=d["target"]),
    "plot_domain_tree": lambda d: dict(domain_model=d["domains"]),
    "plot_domain_shares": lambda d: dict(domain_model=d["domains"]),
    "plot_domain_profiles": lambda d: dict(domain_model=d["domains"], embeddings=d["embeddings"]),
    "plot_domain_confidence": lambda d: dict(coords=d["target"], posteriors=d["domains"].posteriors(1)),
    "plot_potts_effect": lambda d: dict(domain_model=d["domains"], section=1, coords=d["target"]),
    "plot_rigid_matches": lambda d: dict(passes=d["passes"], target=d["target"]),
    "plot_rigid_poses": lambda d: dict(passes=d["passes"], target=d["target"]),
    "plot_rigid_residuals": lambda d: dict(passes=d["passes"]),
    "plot_rigid_summary": lambda d: dict(rigid=d["rigid"]),
    "plot_displacement_heatmap": lambda d: dict(result=d["result"], component="x", resolution=60),
    "plot_displacement_quiver": lambda d: dict(result=d["result"], resolution=60, reference=lambda p: 0.1 * p),
    "plot_jacobian": lambda d: dict(result=d["result"], resolution=60),
    "plot_displacement_sd": lambda d: dict(result=d["result"], resolution=60),
    "plot_control_points": lambda d: dict(result=d["result"]),
    "plot_deformed_grid": lambda d: dict(result=d["result"]),
    "plot_affine_split": lambda d: dict(result=d["result"], resolution=60),
    "plot_displacement_distribution": lambda d: dict(result=d["result"]),
    "plot_field_levels": lambda d: dict(snapshots=d["snapshots"], result=d["result"], resolution=60),
    "plot_density_levels": lambda d: dict(result=d["result"], domain_model=d["domains"], snapshots=d["snapshots"], config=d["config"]),
    "plot_robust_weights": lambda d: dict(result=d["result"], domain_model=d["domains"], snapshots=d["snapshots"], config=d["config"]),
    "plot_schedule": lambda d: dict(result=d["result"]),
    "plot_outlier_probability": lambda d: dict(result=d["result"]),
    "plot_support": lambda d: dict(result=d["result"]),
    "plot_entropy": lambda d: dict(result=d["result"]),
    "plot_tear_map": lambda d: dict(result=d["result"]),
    "plot_convergence": lambda d: dict(result=d["result"]),
    "plot_acceptance_test": lambda d: dict(result=d["result"]),
    "plot_match_residuals": lambda d: dict(result=d["result"]),
    "plot_correspondence": lambda d: dict(result=d["result"], domain_model=d["domains"], config=d["config"]),
    "plot_calibration": lambda d: dict(mapped=d["mapped"], truth=d["mapped"] + np.random.default_rng(0).normal(size=d["mapped"].shape), sd=np.ones(len(d["mapped"]))),
    "plot_information_spectrum": lambda d: dict(result=d["result"]),
    "plot_posterior_correlation": lambda d: dict(result=d["result"], resolution=50),
    "plot_posterior_samples": lambda d: dict(result=d["result"], n_samples=2, resolution=50),
    "plot_prior_samples": lambda d: dict(lattice=d["result"].lattice, coords=d["result"].source_coords),
    "plot_learned_parameters": lambda d: dict(result=d["result"], config=d["config"]),
    "plot_config": lambda d: dict(config=d["config"]),
    "plot_sweep": lambda d: dict(results={"alpha": {"1": [3.0, 4.0], "2": [5.0]}, "beta": {"off": [2.0, 2.5]}}, baseline=3.0, band=(2.5, 3.5), band_label="seed"),
    "plot_stack_3d": lambda d: dict(coords_per_section=[d["mapped"], d["target"]], z=[0, 100], labels=[d["domains"].labels(k) for k in (0, 1)], per_section=200),
    "plot_tissue_3d": lambda d: dict(tissue=mp.Tissue3D.from_sections([s.coords for s in d["slices"]], [0.0, 100.0]),
                                     labels=np.concatenate([d["domains"].labels(k) for k in range(2)]), pixels=160),
    "plot_tissue_sections": lambda d: dict(tissue=mp.Tissue3D.from_sections([s.coords for s in d["slices"]], [0.0, 100.0]), pixels=120,
                                           planes=[mp.Plane.across("x", 0.0, toward=-1), mp.Plane.across("y", 0.0)], titles=["sagittal", "horizontal"],
                                           values=np.concatenate([s.coords[:, 1] for s in d["slices"]]), scale=mp.ColorScale("viridis", -500, 500, "y (µm)")),
    "plot_section_errors": lambda d: dict(errors={"a": np.arange(5.0) + 1, "b": np.arange(5.0) + 2}, band=np.ones(5)),
    "plot_pair_weights": lambda d: dict(reconstruction_or_stack={(0, 1): 1.0, (1, 2): 0.2}),
    "plot_trajectories": lambda d: dict(z=np.arange(4.0), trajectories={"truth": np.random.rand(4, 2), "MANTA": np.random.rand(4, 2)}),
    "plot_stack_fields": lambda d: dict(lattice=d["result"].lattice, artefact_fields=[d["result"].coefficients] * 2,
                                        anatomy_fields=[d["result"].coefficients / 2] * 2, coords_per_section=[d["target"]] * 2, sections=(0, 1), resolution=50),
    "plot_stack_traces": lambda d: dict(history=HISTORY),
    "plot_anatomy_precision": lambda d: dict(lattice=d["result"].lattice, anatomy_precision=np.linspace(1, 100, d["result"].lattice.n_control),
                                             coords=d["target"]),
    "plot_stack_sd": lambda d: dict(coords=d["target"], sd=np.abs(d["target"][:, 1])),
    "plot_jitter": lambda d: dict(jitter={"before": jittered(d)[1], "after": jittered(d, 0.0)[1]}, section_names=range(71, 77)),
    "plot_jitter_3d": lambda d: dict(tissue=mp.Tissue3D.from_sections(jittered(d)[0], 100.0 * np.arange(6)), jitter=jittered(d)[1],
                                     coords_per_section=jittered(d)[0], pixels=160),
}


def figure(name, d) -> mp.Figure:
    panels = getattr(mp, name).panel(**CASES[name](d))
    return mp.Figure(panels, width=mp.SINGLE if isinstance(panels, mp.Panel) else mp.DOUBLE)


@pytest.fixture(autouse=True)
def clean():
    theme = mp.get_theme()
    yield
    plt.close("all")
    mp.set_theme(theme)
    mp.set_plot_backend("matplotlib")


def test_every_function_has_a_case():
    functions = {n for n in mp.__all__ if n.startswith("plot_")} - {"plot_function", "plot_summary"}
    assert functions == set(CASES)


# ---------------------------------------------------------------- both backends
def _values(x):
    return np.asarray(x if x is not None else [], float)


@pytest.mark.parametrize("name", sorted(CASES))
def test_backends_show_the_same(name, pair):
    """Same limits, number of points, images and colour limits in Matplotlib and Plotly."""
    fig = figure(name, pair)
    native, axes = fig.render("matplotlib", scale=1.0)
    other, names = fig.render("plotly", scale=1.0)
    assert len(axes) == len(names) == sum(p is not None for row in fig.rows for p in row)
    layout = other.to_dict()["layout"]
    for ax, key in zip(axes, names):
        if key.startswith("scene"):
            drawn = sum(len(c._offsets3d[0]) for c in ax.collections)
            assert drawn == sum(len(t.x) for t in other.data if t.type == "scatter3d" and t.scene == key)
            continue
        x, y = re.match(r"(x\d*)(y\d*)", key).groups()
        for limits, axis in ((ax.get_xlim(), layout["xaxis" + x[1:]]), (ax.get_ylim(), layout["yaxis" + y[1:]])):
            expected = np.log10(limits) if axis["type"] == "log" else limits
            np.testing.assert_allclose(axis["range"], expected, rtol=1e-6, atol=1e-6 * np.ptp(expected))
        traces = [t for t in other.data if (t.xaxis or "x") == x]
        points = np.concatenate([np.asarray(c.get_offsets()) for c in ax.collections if isinstance(c, matplotlib.collections.PathCollection)] or [np.zeros((0, 2))])
        markers = [t for t in traces if t.type in ("scatter", "scattergl") and t.mode == "markers"
                   and not (isinstance(t.marker.color, str) and t.marker.color == "rgba(0,0,0,0)")]
        both = np.concatenate([np.c_[_values(t.x), _values(t.y)] for t in markers] or [np.zeros((0, 2))])
        assert len(points) == len(both)
        if len(points):
            np.testing.assert_allclose(np.sort(points, 0), np.sort(both, 0), rtol=1e-5, atol=1e-2)
        images = [im.get_array() for im in ax.images if np.ndim(im.get_array()) == 2]
        heat = [t for t in traces if t.type == "heatmap"]
        assert len(images) == len(heat)
        for image, trace in zip(images, heat):
            np.testing.assert_allclose(np.ma.filled(image.astype(float), np.nan), np.asarray(trace.z, float), rtol=1e-5, atol=1e-5)
            axis = layout[trace.coloraxis]
            norm = next(im.norm for im in ax.images if im.get_array() is image)
            np.testing.assert_allclose([axis["cmin"], axis["cmax"]], [norm.vmin, norm.vmax], rtol=1e-6)


@pytest.mark.parametrize("name", sorted(CASES))
def test_nothing_is_cut_off(name, pair):
    """All text and axes lie inside the page, and the page has the requested width."""
    fig = figure(name, pair)
    native, axes = fig.render("matplotlib")
    with matplotlib.rc_context(mp.get_theme().rc()):        # as in Figure.save: fonts are resolved when the figure is drawn
        native.canvas.draw()
        box = native.get_tightbbox()
    width, height = native.get_size_inches() * 25.4
    assert width == pytest.approx(fig.width)
    if any(ax.name == "3d" for ax in axes):
        return
    edges = np.array([box.x0, box.y0, width / 25.4 - box.x1, height / 25.4 - box.y1]) * 25.4
    assert edges.min() > -0.35, dict(zip(("left", "bottom", "right", "top"), edges.round(2)))


# ---------------------------------------------------------------- honesty of the encoding
def test_overlay_mixes_both_sections(pair):
    """Neither section is drawn on top of the other."""
    ax = mp.plot_overlay(pair["mapped"], pair["target"])
    colors = ax.collections[0].get_facecolors()[:, :3]
    source = np.isclose(colors, matplotlib.colors.to_rgb(mp.get_theme().source)).all(1)
    for part in np.array_split(source, 5):
        assert 0.4 < part.mean() < 0.6
    traces = mp.plot_overlay(pair["mapped"], pair["target"], backend="plotly").data
    order = [t.name for t in traces if t.name in ("source", "target")]
    assert order[:4] == ["source", "target", "source", "target"]


def test_slices_get_one_panel_and_colour_each(pair):
    """Three slices at distant positions: one colour per panel, the names as titles, and the same scale everywhere."""
    first, second = pair["slices"]
    slices = [first, second.coords + [9000.0, -4000.0], 0.5 * second.coords]
    rows = mp.plot_slices.panel(slices, ncols=2)
    assert [[panel.title for panel in row] for row in rows] == [["s0", "slice 2"], ["slice 3"]]
    axes = mp.plot_slices(slices, ncols=2)
    colors = [{matplotlib.colors.to_hex(c) for c in ax.collections[0].get_facecolors()} for ax in axes]
    assert colors == [{"#1f77b4"}, {"#ff7f0e"}, {"#279e68"}]                             # blue, orange and green of scanpy
    for ax, coords in zip(axes, [first.coords, *slices[1:]]):
        assert len(ax.collections[0].get_offsets()) == len(coords)
        for limits, values in ((ax.get_xlim(), coords[:, 0]), (ax.get_ylim(), coords[:, 1])):
            assert limits[0] < values.min() and values.max() < limits[1]
        np.testing.assert_allclose([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())], [np.ptp(axes[0].get_xlim()), np.ptp(axes[0].get_ylim())])


def test_slice_colors_are_those_of_scanpy():
    from manta.plotting._theme import slice_colors
    for n in (1, 11, 20, 21, 28, 29, 102):
        assert len(set(slice_colors(n))) == n
    assert slice_colors(103)[-1] == slice_colors(102)[0]
    palettes = pytest.importorskip("scanpy.plotting.palettes")
    for n, palette in ((20, palettes.default_20), (28, palettes.default_28), (102, palettes.default_102)):
        assert slice_colors(n) == [matplotlib.colors.to_hex(color) for color in palette]


@pytest.mark.parametrize("arguments, message", [(dict(slices=[]), "no slices"), (dict(slices=np.zeros((5, 2))), "Slice or an"),
                                                (dict(slices=[np.zeros((0, 2))]), "at least one cell"),
                                                (dict(slices=[np.eye(2)], names=["a", "b"]), "2 names for 1 slices")])
def test_wrong_slices_are_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        mp.plot_slices(**arguments)


@pytest.mark.parametrize("values, vmin, vmax, extend", [([0, 1, 2], 0, 2, "neither"), ([0, 1, 3], 0, 2, "max"), ([-1, 1, 2], 0, 2, "min"), ([-1, 5], 0, 2, "both")])
def test_clipping_is_marked(values, vmin, vmax, extend):
    scale = mp.ColorScale.of(np.array(values, float), "viridis", vmin=vmin, vmax=vmax)
    assert scale.extend == extend
    coords = np.random.default_rng(0).uniform(0, 100, (len(values), 2))
    fig = mp.plot_feature(coords, values, scale=scale, backend="plotly")
    assert sum(s.type == "path" for s in fig.layout.shapes) == {"neither": 0, "min": 1, "max": 1, "both": 2}[extend]


def test_automatic_limits_record_outliers():
    values = np.r_[np.linspace(0, 1, 1000), 50.0]
    assert mp.ColorScale.of(values, "viridis", vmin=0).extend == "max"


def test_missing_values_are_shown_as_missing():
    coords, values = np.random.default_rng(0).uniform(0, 100, (50, 2)), np.arange(50.0)
    values[:5] = np.nan
    ax = mp.plot_feature(coords, values)
    assert sorted(len(c.get_offsets()) for c in ax.collections) == [5, 45]


def test_domain_colors_are_those_of_scanpy(pair):
    """A merged domain has the colour of its largest part, so no two domains of a level share a colour."""
    from manta.plotting._theme import slice_colors
    model = pair["domains"]
    fine = mp.domain_colors(6, model)
    assert fine == mp.domain_colors(6) == slice_colors(6) and mp.domain_colors(22) == slice_colors(22)
    for level in model.levels[:-1]:
        coarse = mp.domain_colors(level, model, level)
        assert len(set(coarse)) == level
        for k, color in enumerate(coarse):
            parts = np.flatnonzero(model.membership(level)[:, k])
            assert color == fine[parts[model.frequencies_[parts].argmax()]]


def test_spectrum_gives_the_colours_of_the_theme():
    assert mp.SPECTRUM == dict(blue="#2176c9", magenta="#b52f87", green="#0d7b3f", orange="#ea782a", violet="#5a31a1", cyan="#37aac1", red="#cc3525", gold="#d3b431")
    assert mp.Theme().categories == tuple(mp.SPECTRUM.values())[:4]


def test_gradients_join_every_colour_to_one_grey():
    maps, low = matplotlib.colormaps, matplotlib.colors.to_hex(matplotlib.colormaps["manta_blue"](0.0))
    for hue, color in mp.SPECTRUM.items():
        steps = mp.shades(hue, 5)
        assert steps[0] == color and len(set(steps)) == 5 and low not in steps
        assert [matplotlib.colors.to_hex(maps[f"manta_{hue}"](x)) for x in (0.0, 1.0)] == [low, color]
    assert np.ptp(matplotlib.colors.to_rgb(low)) < 0.02                                 # a grey
    assert matplotlib.colors.to_hex(maps["manta_spectrum"](0.0)) == mp.SPECTRUM["violet"]
    with pytest.raises(ValueError, match="unknown colour 'pink'"):
        mp.shades("pink", 3)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_gradients_can_be_named_in_both_backends(backend):
    coords, values = np.random.default_rng(0).uniform(0, 100, (50, 2)), np.arange(50.0)
    drawn = mp.plot_feature(coords, values, cmap="manta_green", backend=backend)
    if backend == "matplotlib":
        strongest = matplotlib.colors.to_hex(drawn.collections[0].get_facecolors()[values.argmax()])
    else:
        strongest = drawn.layout.coloraxis.colorscale[-1][1]
    assert strongest == mp.SPECTRUM["green"]


# ---------------------------------------------------------------- recomputed quantities
def test_rigid_trace_reproduces_the_alignment(pair):
    """The trace ends before the refinement: the last pass has the inliers that the alignment accepted."""
    np.testing.assert_array_equal(pair["passes"][-1]["source"][pair["passes"][-1]["accepted"]], pair["rigid"].inlier_matches[0])
    assert [int(p["accepted"].sum()) for p in pair["passes"]] == [h["n_inliers"] for h in pair["rigid"].history if h["status"] == "ok"]


def test_correspondences_reproduce_the_result(pair):
    matches, result = mp.correspondences(pair["result"], pair["domains"], (0, 1), pair["config"]), pair["result"]
    np.testing.assert_allclose(matches["mass"], result.matched_mass, rtol=1e-10)
    np.testing.assert_allclose(matches["outlier"], result.outlier_probability, rtol=1e-10)
    np.testing.assert_allclose(matches["responsibility"].sum(1) + matches["outlier"], 1.0)


# ---------------------------------------------------------------- existing calls of the notebooks
def test_notebook_calls(pair, tmp_path):
    result, coords, target = pair["result"], pair["result"].source_coords, pair["target"]
    fig, axes = mp.compose([(mp.plot_overlay, dict(source=coords, target=target, s=1.0, max_points=None, seed=42))], ncols=1, panel_size=(12, 12))
    assert fig.get_size_inches()[0] == pytest.approx(12) and axes.shape == (1, 1)
    fig, axes = mp.compose([(mp.plot_support, dict(result=result)), (mp.plot_entropy, dict(result=result)), (mp.plot_outlier_probability, dict(result=result))],
                           ncols=3, panel_size=(5, 5))
    assert fig.get_size_inches()[0] == pytest.approx(15) and axes.shape == (1, 3)
    axes = mp.plot_pairwise(source=coords, target=target, result=result, max_points=None)
    mp.save_figure(axes[0].figure, tmp_path / "comparison.png", dpi=100)
    assert plt.imread(tmp_path / "comparison.png").shape[1] == pytest.approx(180 / 25.4 * 100, abs=1)
    fig, axes = mp.plot_summary(result=result, source_labels=pair["domains"].labels(0), n_domains=6, panel_size=(10, 10), max_points=None, resolution=60)
    assert axes.shape == (2, 4)
    mp.plot_convergence(result)


def test_drawing_into_given_axes(pair):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4))
    assert mp.plot_overlay(pair["mapped"], pair["target"], ax=left) is left
    assert mp.plot_jacobian(pair["result"], right, resolution=50) is right               # axes passed by position
    assert len(left.collections) == 1 and len(right.images) == 1 and len(fig.axes) == 3
    with pytest.raises(ValueError, match="Matplotlib axes"):
        mp.plot_overlay(pair["mapped"], pair["target"], ax=left, backend="plotly")


def test_compose_accepts_plain_callables():
    fig, axes = mp.compose([lambda ax: ax.plot([0, 1], [0, 1]), None], ncols=2)
    assert len(axes[0, 0].lines) == 1 and axes[0, 1] is None


# ---------------------------------------------------------------- backends and files
def test_plot_backend_does_not_touch_the_compute_backend():
    assert mp.set_plot_backend("plotly").name == "plotly"
    assert manta.get_backend().name == "numpy" and manta.set_backend is not mp.set_plot_backend
    with pytest.raises(ValueError, match="unknown plotting backend"):
        mp.set_plot_backend("bokeh")


def test_files_of_a_figure(pair, tmp_path):
    fig = mp.Figure([mp.plot_overlay.panel(pair["mapped"], pair["target"]), mp.plot_jacobian.panel(pair["result"], resolution=50)], width=120)
    written = fig.save(tmp_path / "fig", dpi=100, include_plotlyjs="directory")
    assert [f.suffix for f in written] == [".pdf", ".svg", ".png", ".html"] and all(f.stat().st_size > 1000 for f in written)
    box = re.search(rb"/MediaBox \[ ?0 0 ([\d.]+) ([\d.]+)", (tmp_path / "fig.pdf").read_bytes())
    assert float(box[1]) == pytest.approx(120 / 25.4 * 72, abs=0.1)
    assert b"/Type3" not in (tmp_path / "fig.pdf").read_bytes()
    with pytest.raises(ValueError, match="cannot be saved"):
        mp.save_figure(plt.figure(), tmp_path / "wrong.html")


def test_shared_scales_get_one_bar(pair):
    result = pair["result"]
    scale = mp.ColorScale("viridis", 0, 300, "|d|")
    shared = mp.Figure([mp.plot_displacement_heatmap.panel(result, scale=scale, resolution=40) for _ in range(3)])
    assert [len(c.colorbars) for c in shared.layout().cells] == [0, 0, 1]
    widths = {round(c.rect[2], 6) for c in shared.layout().cells}
    assert len(widths) == 1


def test_animation_has_one_frame_per_section(pair, tmp_path):
    from PIL import Image
    path = mp.animate_stack([pair["mapped"], pair["target"], pair["mapped"]], [0, 100, 200], tmp_path / "stack.gif", per_section=100, section_points=100, dpi=40)
    with Image.open(path) as image:
        assert image.n_frames == 3


def test_label_markup():
    from manta.plotting._text import to_mathtext
    assert to_mathtext("<i>d</i><sub>x</sub> (µm)") == r"$\mathit{d}$$_{\mathrm{x}}$ (µm)"
    for wrong in ("<i>d", "d</i>", "<i><b>d</b></i>"):
        with pytest.raises(ValueError):
            to_mathtext(wrong)


def test_dense_panels_use_one_drawing_layer():
    """WebGL traces always cover SVG traces, so a frame around dense points has to be a WebGL trace as well."""
    from manta.plotting._marks import Line, Points
    points = np.random.default_rng(0).uniform(0, 1, (4000, 2))
    panel = mp.Panel([Points(points[:, 0], points[:, 1], dense=True), Line([0, 1], [0, 1])])
    fig, _ = mp.Figure(panel).render("plotly")
    assert {t.type for t in fig.data} == {"scattergl"}


def test_marks_can_be_added_to_a_panel(pair):
    from manta.plotting._marks import Line
    panel = mp.plot_overlay.panel(pair["mapped"], pair["target"])
    assert panel.add(Line([0, 1], [0, 1])) is panel
    assert len(mp.Figure(panel).render("matplotlib")[1][0].lines) == 2                  # the added line and the scale bar


@pytest.mark.parametrize("low, high", [(33.0, 41.0), (0.9, 1.3), (3.0, 700.0), (1e-3, 20.0)])
def test_log_axes_always_have_ticks(low, high):
    from manta.plotting._text import nice_ticks
    ticks = nice_ticks(low, high, 5, log=True)
    assert len(ticks) >= 2 and low <= ticks.min() and ticks.max() <= high


def test_prior_draws_have_the_covariance_of_the_prior():
    from manta.core.bspline import Lattice
    from manta.plotting.posterior import _prior_draw
    stencils, _ = Lattice((0, 0), 1.0, (6, 6)).bending_stencils()
    rng = np.random.default_rng(0)
    draws = np.concatenate([_prior_draw(stencils, rng) for _ in range(20000)], axis=1)
    expected = np.linalg.pinv((stencils.T @ stencils).toarray(), rcond=1e-9, hermitian=True)
    assert np.abs(draws @ draws.T / draws.shape[1] - expected).max() < 0.04 * np.abs(expected).max()


def test_affine_part_is_removed_on_the_tissue(pair):
    from manta.plotting.posterior import without_affine
    lattice, coords = pair["result"].lattice, pair["result"].source_coords
    affine = lattice.nodes @ np.array([[0.02, -0.01], [0.03, 0.01]]) + [40.0, -25.0]
    np.testing.assert_allclose(without_affine(lattice, affine, coords), 0.0, atol=1e-8)
    rest = lattice.displacement(coords, without_affine(lattice, pair["result"].coefficients, coords))
    np.testing.assert_allclose(np.c_[coords, np.ones(len(coords))].T @ rest / len(coords), 0.0, atol=1e-6)
