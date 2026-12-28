"""Report of a pipeline: complete, self-contained, free of biological content, and consistent with the run."""
import base64
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import make_slices, rotation
from matplotlib import font_manager

import manta
from manta import pipeline as mp
from manta import plotting
from manta.core.bspline import Lattice
from manta.pipeline import report
from manta.pipeline.report._animation import _lens_centre
from manta.plotting._marks import Arrows

get_plotlyjs = pytest.importorskip("plotly.offline").get_plotlyjs

NAMES = ("first </script><b>section", "second & last")


def decode(text, dtype=np.float32):
    return np.frombuffer(base64.b64decode(text), dtype)


@pytest.fixture(scope="module")
def run():
    source, target = make_slices([1500, 1600])
    source.coords = source.coords @ rotation(35).T + [5000.0, -800.0]
    source.obs["region"] = np.repeat("secretregion", source.n_cells)
    given = dict(max_control_points=150, point_max_iter=4, image_max_iter=20, image_outer=1, ransac_iter=300,
                 auto_deformation_scale=(0.01, 0.02))
    return mp.align(source, target, names=NAMES, verbose=False, representation=dict(nmf_solver="sklearn"), pairwise=given)


@pytest.fixture(scope="module")
def page(run, tmp_path_factory):
    path = run.report(tmp_path_factory.mktemp("report") / "new folder" / "report.html", max_points=500)
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def content(page):
    return json.loads(re.search(r'<script type="application/json" id="content">(.*?)</script>', page, re.S)[1])


def test_page_contains_everything_that_was_recorded(run, content):
    assert content["verdict"] == run.verdict and content["reasons"] == run.reasons
    assert [record["name"] for record in content["records"]] == [step.name for step in run.steps]
    assert [check["message"] for record in content["records"] for check in record["checks"]] == [check.message for check in run.checks]
    assert sum(len(record["decisions"]) for record in content["records"]) == len(run.decisions) > 90
    assert content["environment"]["MANTA"] == manta.__version__


def test_every_figure_is_embedded(run, page, content):
    figures = [figure for record in content["records"] for figure in record["figures"]]
    assert len(figures) == sum(len(step.exhibits(run.state)) for step in run.steps) >= 12
    for figure in figures:
        data = json.loads(re.search(rf'id="{figure["id"]}">(.*?)</script>', page, re.S)[1])
        assert data["data"] and data["layout"]["width"] == figure["width"]
        assert figure["explanation"]


def test_page_works_offline(page):
    """Nothing is loaded from elsewhere. The library of Plotly mentions addresses, so it is left out."""
    own = page.replace(get_plotlyjs(), "")
    assert not re.search(r"""(?:src|href)\s*=\s*["'](?!data:|#|%)""", own)
    assert not re.search(r"\bfetch\(|XMLHttpRequest|@import|url\(.?http", own)
    assert "%%" not in re.sub(r"<script.*?</script>", "", own, flags=re.S)


def figure_of(page, content, title):
    number = next(figure["id"] for record in content["records"] for figure in record["figures"] if figure["title"] == title)
    return json.loads(re.search(rf'id="{number}">(.*?)</script>', page, re.S)[1])


def test_font_is_part_of_the_page(page, content):
    embedded = re.search(r'font-family: Inter; src: url\("data:font/ttf;base64,([^"]+)"\)', page)[1]
    assert base64.b64decode(embedded) == (Path(report.__file__).parent / "assets" / "inter.ttf").read_bytes()
    assert figure_of(page, content, "Length of the displacement")["layout"]["font"]["family"].startswith("Inter, ")


def test_curves_are_blue_and_gray(page, content):
    figure = figure_of(page, content, "Length of the displacement")
    colors = {trace["name"]: trace["line"]["color"] for trace in figure["data"]}
    assert colors == {"whole field": "#1A5FA3", "local part": "#949494"}


def test_report_leaves_theme_and_fonts_as_they_were(page):
    """Neither the colours of the report nor its font reach figures that the user makes; the user's own theme reaches the report."""
    fonts = list(font_manager.fontManager.ttflist)
    assert plotting.get_theme() == plotting.Theme()
    try:
        given = plotting.set_theme(primary="#123456")
        with report.figure_theme() as theme:
            assert (theme.primary, theme.accent) == ("#123456", "#949494") and theme.fonts[0] == "Inter"
        assert plotting.get_theme() == given
        with pytest.raises(RuntimeError), report.figure_theme():
            raise RuntimeError
        assert plotting.get_theme() == given and font_manager.fontManager.ttflist == fonts
    finally:
        plotting.set_theme(plotting.Theme())


def test_run_time_and_usage_are_in_the_page(run, content):
    assert [sum(seconds for _, seconds in record["parts"]) for record in content["records"]][-1] == pytest.approx(run.records[-1].seconds, rel=0.02, abs=0.02)
    usage = content["usage"]
    assert usage["interval"] * len(usage["cpu"]) == pytest.approx(run.seconds) and usage["cores"] >= 1 and max(usage["cpu"]) > 0.2


def test_provenance_is_in_the_page(run, content):
    assert content["provenance"] == json.loads(json.dumps(run.provenance()))
    assert "secretregion" not in json.dumps(content["provenance"])


def test_every_definition_has_its_own_line(content):
    """A term with its meaning ("Support: ...") starts a line, in all explanations of figures."""
    texts = [figure["explanation"] for record in content["records"] for figure in record["figures"]]
    defined = [line for text in texts for line in text.split("\n") if re.match(r"[^:.]{2,40}: ", line)]
    assert len(defined) >= 10
    assert not [text for text in texts if re.search(r"\. [A-Z][a-z ]+: ", text)]


def test_every_step_has_a_picture(content):
    pictures = [record["icon"] for record in content["records"]] + [content["icon"]]
    assert all(picture.startswith("<svg") for picture in pictures) and len(set(pictures)) == len(pictures)


def test_page_can_be_exported(page):
    """The page keeps its own source before anything is filled in, and brings the code that packs it."""
    start = page.index("const PAGE = ")
    assert start < page.index('id="content"') and page.index("const createExport") > start and 'id="export"' in page[:start]


def test_names_cannot_break_the_page(page, content):
    assert content["title"] == f"{NAMES[0]} → {NAMES[1]}"
    assert NAMES[0] not in page                                                         # only in its escaped form


def test_page_has_no_biological_content(run, content):
    """Neither genes nor annotations nor maps of the domains; the domains appear as numbers only."""
    text = json.dumps(content)
    assert "secretregion" not in text
    titles = " ".join(figure["title"].lower() for record in content["records"] for figure in record["figures"])
    assert not re.search(r"gene|cell type|region|marker|loading|domain map|cluster", titles)


# ---------------------------------------------------------------- animation
def test_animation_ends_at_the_result(run):
    """The key frames of the player, evaluated here with the package's own splines, give the positions of the result."""
    data = run.animation()
    source, pose, field = data["cells"][0], data["poses"][-1], data["fields"][-1]
    order = np.random.default_rng(0).permutation(source["total"])
    base = decode(source["positions"]).reshape(-1, 2).astype(float)
    np.testing.assert_allclose(base, run.source.coords[order], rtol=1e-6, atol=1e-3)
    turned = pose["scale"] * base @ np.array([[np.cos(pose["angle"]), np.sin(pose["angle"])],
                                              [-np.sin(pose["angle"]), np.cos(pose["angle"])]]) + [pose["x"], pose["y"]]
    np.testing.assert_allclose(turned, run.rigid.source_transformed[order], atol=1e-2)
    lattice = Lattice(field["origin"], field["spacing"], field["shape"])
    final = turned + lattice.displacement(turned, decode(field["coefficients"]).reshape(-1, 2))
    np.testing.assert_allclose(final, run.nonrigid.transform()[order], atol=1e-2)
    assert data["scenes"][-1]["field"] == [len(data["fields"]) - 1] and data["scenes"][-1]["pose"] == [len(data["poses"]) - 1]


def test_animation_shows_every_step_but_the_domains_without_jumps(run):
    data = run.animation()
    scenes = data["scenes"]
    shown = list(dict.fromkeys(scene["step"] for scene in scenes))                       # in order, every step once
    assert shown == [record.name for record in run.records if record.name != "domains"]
    for before, after in zip(scenes, scenes[1:]):
        assert all(before[key][-1] == after[key][0] for key in ("pose", "field", "centred")), (before["title"], after["title"])
    shown = {frame for scene in scenes for frame in scene["field"]}
    assert shown == set(range(len(run.state["snapshots"]) + 1 + (not run.nonrigid.point_accepted)))            # every update of the field
    assert {scene["matches"] for scene in scenes if "matches" in scene} == set(range(len(run.state["passes"])))
    lens = [scene["lens"] for scene in scenes]
    assert lens == sorted(lens) and not lens[0] and lens[-1]                             # it appears once, after the sections were centred, and stays
    turns = np.diff([pose["angle"] for pose in data["poses"]])
    assert np.abs(turns).max() <= np.pi + 1e-9                                          # the shorter way round


def test_scenes_belong_to_parts_of_the_progress_bar(run):
    stages = {(record.name, stage.title): stage for record in run.records for stage in record.stages}
    linked = [scene for scene in run.animation()["scenes"] if "stage" in scene]
    assert {"Overlap", "Flexibility", "Image stage", "Point stage"} <= {scene["stage"] for scene in linked}
    for scene in linked:
        assert 0 <= scene["option"] < len(stages[scene["step"], scene["stage"]].options)


def test_only_the_best_pose_of_the_search_is_shown(run):
    data = run.animation()
    found = [scene for scene in data["scenes"] if scene.get("stage") == "Pose search"]
    assert len(found) == 1 and found[0]["option"] == 0
    best, shown = run.rigid.search["poses"][0], data["poses"][found[0]["pose"][-1]]
    np.testing.assert_allclose([np.cos(shown["angle"]), np.sin(shown["angle"])], best["rotation"][:, 0], atol=1e-9)


def test_enlarged_region_has_varying_density_and_moving_cells():
    """A dense band in even tissue, and a second one in which no cell moves: the region lies on the first."""
    rng = np.random.default_rng(0)
    even = rng.uniform(0, 4000, (12000, 2))
    bands = [np.c_[rng.uniform(x - 40, x + 40, 900), rng.uniform(800, 3200, 900)] for x in (1000, 3000)]
    target = np.concatenate([even, *bands])
    move = np.where(target[:, :1] < 2000, 60.0, 0.0) * [1.0, 0.0]
    field = SimpleNamespace(target_coords=target, transform=lambda: target, displacement=lambda: move)
    centre = _lens_centre(field, 4000 / 9)
    assert abs(centre[0] - 1000) < 4000 / 18 and 700 < centre[1] < 3300


def test_matches_are_arrows_from_the_source_to_the_target(run):
    entry = run.state["passes"][0]
    panels = plotting.plot_rigid_matches.panel(run.state["passes"], run.target.coords, arrows=True)
    arrows = next(mark for mark in panels[0][0].marks if isinstance(mark, Arrows))
    np.testing.assert_allclose(np.c_[arrows.x, arrows.y], entry["source"][entry["accepted"]])
    np.testing.assert_allclose(np.c_[arrows.x, arrows.y] + np.c_[arrows.u, arrows.v], entry["target"][entry["accepted"]])
    assert not any(isinstance(mark, Arrows) for row in plotting.plot_rigid_matches.panel(run.state["passes"], run.target.coords) for panel in row for mark in panel.marks)


def test_matches_follow_the_source(run):
    """The ends of a match are stored in the frame of the source, so that they move with it; at the start of the pass they are at the bins."""
    data = run.animation()
    for entry, matches, scene in zip(run.state["passes"], data["matches"], [scene for scene in data["scenes"] if "matches" in scene]):
        pose = data["poses"][scene["pose"][0]]
        turn = np.array([[np.cos(pose["angle"]), -np.sin(pose["angle"])], [np.sin(pose["angle"]), np.cos(pose["angle"])]])
        ends = pose["scale"] * decode(matches["source"]).reshape(-1, 2) @ turn.T + [pose["x"], pose["y"]]
        np.testing.assert_allclose(ends, entry["source"], atol=1e-2)


# ---------------------------------------------------------------- other pipelines
def test_report_of_a_pipeline_without_an_animation(tmp_path):
    pipeline = mp.Pipeline([mp.InspectInput(), mp.CenterSections()], inputs=("inputs", "names"))
    state = dict(inputs=[manta.Slice(np.random.default_rng(k).uniform(0, 100, (80, 2)), sp.eye(80, format="csr")) for k in range(3)],
                 names=["a", "b", "c"])
    records = pipeline.execute(state, verbose=False)
    page = mp.PipelineRun(pipeline.steps, state, records, title="Three sections").report(tmp_path / "report.html").read_text(encoding="utf-8")
    content = json.loads(re.search(r'id="content">(.*?)</script>', page, re.S)[1])
    assert content["animation"] is None and content["title"] == "Three sections" and content["verdict"] == "passed"
