"""Rendering of tissue in three dimensions: compositing, camera, hull, planes, surfaces, cell styles and animations."""
import shutil

import numpy as np
import pytest

from PIL import Image

import manta
from manta import plotting as mp
from manta.plotting import _render3d as render

from conftest import make_slices


@pytest.fixture(scope="module")
def sphere():
    """20 sections through a ball of radius 1000 with evenly spread cells; cells left of the centre have label 0."""
    rng = np.random.default_rng(0)
    z = np.linspace(-950, 950, 20)
    coords = []
    for position in z:
        points = rng.uniform(-1000, 1000, (3000, 2))
        coords.append(points[(points ** 2).sum(1) < 1000 ** 2 - position ** 2])
    return mp.Tissue3D.from_sections(coords, z, cell_radius=25.0, voxel_size=50.0), coords, z


def _reference(x, y, colors, opacity, radius, height, width):
    """Compositing cell by cell, from front to back."""
    image, passed = np.zeros((height, width, 4)), np.ones((height, width))
    rows, columns = np.mgrid[:height, :width] + 0.5
    for k in range(len(x)):
        distance = ((columns - x[k]) ** 2 + (rows - y[k]) ** 2) / radius[k] ** 2
        alpha = np.where(distance < 1, np.minimum(opacity[k] * np.minimum(1, 2.2 * (1 - distance)), 0.999), 0)
        image[..., :3] += (passed * alpha)[..., None] * colors[k]
        image[..., 3] += passed * alpha
        passed *= 1 - alpha
    return image


@pytest.mark.parametrize("fragments, n_jobs", [(5_000_000, 1), (400, 3)])
def test_compositing_equals_the_definition(monkeypatch, fragments, n_jobs):
    """The vectorised compositing gives the sum over the cells, however the image is split."""
    monkeypatch.setattr(render, "MAX_FRAGMENTS", fragments)
    rng = np.random.default_rng(1)
    points = rng.uniform(-100, 100, (150, 3))
    colors, opacity, radius = rng.uniform(0, 1, (150, 3)), rng.uniform(0.1, 1, 150), rng.uniform(5, 25, 150)
    camera = render.Camera(points, (0.3, 0.2, 1.0), width=60, perspective=0)
    image = render.composite_cells(camera, points, colors, opacity, radius, supersampling=1, n_jobs=n_jobs)
    x, y, near = camera.project(points)
    order = np.argsort(-near)
    expected = _reference(x[order], y[order], colors[order], opacity[order], radius[order] / camera.pixel_size, camera.height, camera.width)
    assert expected[..., 3].max() > 0.9
    np.testing.assert_allclose(image, expected, atol=1e-6)                              # single precision; measured: 6e-8


def test_near_cells_hide_far_ones():
    points = np.array([[0.0, 0, 0], [0, 0, 10], [-50, -50, 0], [50, 50, 0]])
    camera = render.Camera(points, (0, 0, 1), width=100)
    colors = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
    x, y, _ = camera.project(points[:1])
    image = render.composite_cells(camera, points, colors, np.full(4, 0.99), np.full(4, 8.0))
    red, green, _, alpha = image[int(y[0]), int(x[0])]
    assert green > 0.95 and red < 0.05 and alpha > 0.98


@pytest.mark.parametrize("perspective", [0.0, 0.3])
@pytest.mark.parametrize("view", [(-1, 0.3, -0.4), (0, 1, 0), (0, -1, 0)])
def test_camera_is_invertible_and_keeps_all_points_in_the_image(perspective, view):
    points = np.random.default_rng(2).uniform(-500, 800, (200, 3))
    camera = render.Camera(points, view, 300, perspective)
    x, y, near = camera.project(points)
    np.testing.assert_allclose(camera.unproject(x, y, near), points, atol=1e-6)
    assert 0 < x.min() and x.max() < camera.width and 0 < y.min() and y.max() < camera.height
    np.testing.assert_allclose(camera.right @ camera.up, 0, atol=1e-12)
    origin, direction = camera.rays()
    column, row, depth = camera.project((origin + 150.0 * direction)[[3, 40], [7, 90]])
    np.testing.assert_allclose([column, row, depth], [[7.5, 90.5], [3.5, 40.5], [150, 150]], atol=1e-6)


def test_y_points_up_and_positions_match_the_picture():
    points = np.array([[0.0, 0, 0], [0, 100, 0], [100, 0, 0]])
    x, y, _ = render.Camera(points, (0, 0, 1), 200, perspective=0).project(points)
    assert y[1] < y[0] and x[2] > x[0]
    np.testing.assert_allclose(x[2] - x[0], y[0] - y[1])


def test_hull_encloses_a_ball(sphere):
    """The outline of the hull is a circle around the tissue, and its normals point outwards."""
    tissue, _, _ = sphere
    camera = tissue.camera((0.4, 0.3, 1.0), 200, perspective=0)
    hull = render.Hull(camera, tissue.volume)
    rows, columns = np.nonzero(hull.coverage > 0.5)
    radius = np.sqrt(hull.coverage.sum() / np.pi) * camera.pixel_size
    assert 1000 < radius < 1000 + 5 * tissue.volume.voxel_size
    front = hull.normals[0][rows, columns]
    assert (front @ camera.view > -0.2).mean() > 0.99
    centre = hull.normals[0][camera.height // 2, camera.width // 2]
    assert centre @ camera.view > 0.95


@pytest.mark.parametrize("perspective", [0.0, 0.2])
def test_hull_covers_the_pixels_whose_ray_meets_it(sphere, perspective):
    """Same outline as with a dense search along every ray."""
    tissue, _, _ = sphere
    camera, volume = tissue.camera((-1, 0.4, 0.5), 90, perspective), tissue.volume
    y, x, near = np.meshgrid(np.arange(camera.height) + 0.5, np.arange(90) + 0.5, np.linspace(-camera.reach, camera.reach, 1500) * 0.6, indexing="ij")
    highest = volume.sample(volume.hull, camera.unproject(x, y, near)).max(-1)
    coverage = render.Hull(camera, volume, n_jobs=2).coverage
    clear = np.abs(highest) > 1.5 * camera.pixel_size
    assert clear.mean() > 0.8 and 0.3 < (highest > 0).mean() < 0.95
    np.testing.assert_array_equal(coverage[clear], (highest > 0)[clear])


def test_light_reaches_the_side_that_faces_it(sphere):
    volume = sphere[0].volume
    brightness = volume.brightness((0, 1, 0), absorption=8.0, darkest=0.2)
    top, bottom = volume.sample(brightness, np.array([[0.0, 800, 0], [0, -800, 0]]))
    assert top > bottom + 0.3
    assert brightness.min() >= 0.2 - 1e-5 and brightness.max() <= 1 + 1e-5


def test_picture_is_transparent_outside_and_does_not_depend_on_threads(sphere):
    tissue, _, _ = sphere
    colors, opacity = mp.cell_style(labels=(tissue.points[:, 0] > 0).astype(int))
    one, many = (np.asarray(tissue.render(colors, opacity, width=120, n_jobs=n)) for n in (1, 4))
    np.testing.assert_array_equal(one, many)
    assert one.shape[2] == 4 and one[0, 0, 3] == 0 and one[one.shape[0] // 2, 60, 3] > 200
    on_white = tissue.render(colors, opacity, width=120, background="white")
    assert on_white.mode == "RGB"
    alpha = one[..., 3:] / 255
    np.testing.assert_allclose(one[..., :3] * alpha + 255 * (1 - alpha), np.asarray(on_white), atol=2)      # rounding; measured: 1.3


def test_pictures_do_not_depend_on_those_drawn_before(sphere):
    """The light and the hull of the last view are kept."""
    tissue, coords, z = sphere
    fresh = mp.Tissue3D.from_sections(coords, z, cell_radius=25.0, voxel_size=50.0)
    expected = np.asarray(fresh.render("#336699", width=80))
    for change in (dict(view=(0, 1, 0)), dict(hull=False), dict(perspective=0.0), {}):
        tissue.render("#336699", width=80, **change)
        np.testing.assert_array_equal(np.asarray(tissue.render("#336699", width=80)), expected)


# ---------------------------------------------------------------- planes and cuts
FLAT = dict(hull=False, shading=0, grain=0, background="white")


def _pixels(image):
    return np.asarray(image).astype(int)


def test_plane_measures_distances_and_positions():
    plane = mp.Plane((0, 0, 2), (5, 5, 10))
    np.testing.assert_allclose(plane.distance([[0, 0, 13], [9, 9, 4]]), [3, -6])
    np.testing.assert_allclose(plane.coordinates([5 + 2, 5 + 3, 99]), [2, 3])
    assert plane == mp.Plane((0, 0, 1), (5, 5, 10)) and hash(plane) == hash(mp.Plane((0, 0, 1), (5, 5, 10)))
    np.testing.assert_allclose(mp.Plane.across("y", 7.0, toward=-1).distance([0, 5, 0]), 2)
    for angle, normal in ((0, (0, 1, 0)), (90, (0, 0, 1)), (45, (0, np.sqrt(0.5), np.sqrt(0.5)))):
        plane = mp.Plane.tilted(angle, (1, 2, 3))
        np.testing.assert_allclose(plane.normal, normal, atol=1e-12)
        right, up = plane.axes
        np.testing.assert_allclose(np.cross(right, up), plane.normal, atol=1e-12)
        np.testing.assert_allclose(right, (1, 0, 0), atol=1e-12)
    for wrong in (dict(normal=(0, 0, 0)), dict(normal=(1, 0)), dict(normal=(0, 0, 1), point=(0, 0, np.nan))):
        with pytest.raises(ValueError):
            mp.Plane(**wrong)
    with pytest.raises(ValueError, match="axis"):
        mp.Plane.across("w", 0.0)


def test_cut_shows_the_cells_at_the_plane(sphere):
    """Seen from +x, a cut at x = 0 shows the cells behind it, which the uncut ball hides."""
    tissue, _, _ = sphere
    x = tissue.points[:, 0]
    colors = np.where((x > 0)[:, None], [1.0, 0.0, 0.0], np.where((x > -150)[:, None], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]))
    view = dict(view=(1, 0, 0), width=100, show_planes=False, muted=0, **FLAT)
    whole, cut = (_pixels(tissue.render(colors, 0.95, cut=c, **view)) for c in (None, mp.Plane.across("x", 0.0)))
    middle = (whole.shape[0] // 2, 50)
    assert whole[middle].argmax() == 0 and whole[middle][2] < 100
    assert cut[middle].argmax() == 2 and cut[middle][0] < 100
    assert not ((cut[..., 0] > 200) & (cut[..., 1] < 100)).any()


def test_several_planes_remove_only_the_corner_in_front_of_all_of_them(sphere):
    tissue, _, _ = sphere
    camera = tissue.camera((0, 0, 1), 100, perspective=0)
    planes = [mp.Plane.across("x", 0.0), mp.Plane.across("y", 0.0), mp.Plane.across("z", 0.0)]
    depth = render.Hull(camera, tissue.volume, cut=planes).depth
    row, column = camera.height // 2, camera.width // 2
    np.testing.assert_allclose(depth[row - 15, column + 15], -camera.centre[2], atol=tissue.volume.voxel_size / 2)
    for down, right in ((15, 15), (15, -15), (-15, -15)):
        assert depth[row + down, column + right] > 500


def test_cells_away_from_the_cut_are_muted(sphere):
    tissue, _, _ = sphere
    view = dict(view=(1, 0.8, 0), width=100, show_planes=False, cut=mp.Plane.across("x", 0.0), **FLAT)
    strong, pale = (_pixels(tissue.render("#ff0000", 0.95, muted=m, **view)) for m in (0.0, 0.8))
    x, y, _ = tissue.camera((1, 0.8, 0), 100).project([[0, 0, 0], [-500, 860, 0]])
    face, outside = ((int(v), int(u)) for u, v in zip(x, y))
    np.testing.assert_allclose(strong[face], pale[face], atol=8)
    assert pale[outside][1] > strong[outside][1] + 80


@pytest.mark.parametrize("toward", [1, -1])
def test_plane_is_hidden_behind_the_tissue(sphere, toward):
    """A plane through the centre is painted beside the ball, but not on the cut face or behind the ball."""
    tissue, _, _ = sphere
    plane = mp.Plane.across("z", 0.0, toward)
    view = dict(view=(0, 0, 1), width=140, perspective=0.0, cut=plane, **FLAT)
    camera = tissue.camera((0, 0, 1), 140, 0.0, [plane])
    with_plane, without = (_pixels(tissue.render("#ff0000", 0.95, camera=camera, show_planes=s, **view)) for s in (True, False))
    change = np.abs(with_plane - without).max(-1)
    x, y, _ = camera.project([[0, 0, 0], [0, 1230, 0], [300, 200, 0]])
    centre, beside, inside = ((int(v), int(u)) for u, v in zip(x, y))
    assert change[centre] == 0 and change[inside] == 0
    assert change[beside] > 10


def test_planes_beside_the_corner_meet_the_surface_in_one_line(sphere):
    tissue, _, _ = sphere
    planes = [mp.Plane.across("x", 0.0), mp.Plane.across("y", 0.0)]
    camera = tissue.camera((0.5, 0.2, 1), 160, planes=planes)
    surface = render.Hull(camera, tissue.volume, cut=planes)
    frames = [tissue._plane_frame(plane) for plane in planes]
    front, _ = render.plane_layers(camera, planes, frames, surface, tissue.volume.voxel_size, (0, 0, 0), (1, 0, 0))
    x, y, _ = camera.project([[0, -500, 900]])
    line = front[int(y[0]), int(x[0]) - 20:int(x[0]) + 20, 0] > 0.3
    assert 1 <= line.sum() <= 5 and np.abs(np.diff(line.astype(int))).sum() == 2
    on_faces = [[0, 400, 400], [400, 0, 400]]
    x, y, _ = camera.project(on_faces)
    assert not front[y.astype(int), x.astype(int), 3].any()


def test_section_is_a_true_picture_of_the_plane(sphere):
    """Cells appear at their coordinates in the plane, on the scale given by the camera."""
    tissue, _, _ = sphere
    plane = mp.Plane.tilted(30, (0, 100, 200))
    position = plane.coordinates(tissue.points)
    marked = (np.abs(position - [300, -200]) < 60).all(1)
    colors = np.where(marked[:, None], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
    camera = tissue.section_camera(plane, 200, 150.0)
    image = _pixels(tissue.render_section(plane, colors, 1.0, thickness=150.0, camera=camera, background="white"))
    rows, columns = np.nonzero(image[..., 0] < 100)
    centre = np.array(camera.project([np.asarray(plane.point)])[:2]).ravel()
    found = (np.array([columns.mean(), rows.mean()]) + 0.5 - centre) * camera.pixel_size * [1, -1]
    expected = position[marked & (np.abs(plane.distance(tissue.points)) <= 75)].mean(0)
    np.testing.assert_allclose(found, expected, atol=camera.pixel_size)


def test_section_only_contains_near_cells(sphere):
    tissue, _, _ = sphere
    plane = mp.Plane.across("z", 0.0)
    distance = np.abs(plane.distance(tissue.points))
    colors = np.where((distance < 50)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    sharp, soft = (_pixels(tissue.render_section(plane, colors, 0.9, thickness=100.0, soft=s, width=100, background="white")) for s in (False, True))
    assert not (sharp[..., 0] > sharp[..., 2]).any() and (soft[..., 0] > soft[..., 2]).any()
    with pytest.raises(ValueError, match="does not meet"):
        tissue.render_section(mp.Plane.across("z", 5000.0), colors)


# ---------------------------------------------------------------- derived tissues and quantities
def test_mirrored_tissue_uses_the_values_of_the_original_cells(sphere):
    tissue, _, _ = sphere
    whole = tissue.mirrored(mp.Plane.across("x", 100.0))
    half = len(whole.points) // 2
    np.testing.assert_allclose(whole.points[half:], whole.points[:half] * [-1, 1, 1] + [200, 0, 0])
    np.testing.assert_array_equal(whole.points[:half], tissue.points[whole.cells[:half]])
    assert whole.points[:half, 0].max() <= 100 < whole.points[half:, 0].min() + 1e-9
    colors, opacity = mp.cell_style(labels=(tissue.points[:, 1] > 0).astype(int))
    image = _pixels(whole.render(colors, opacity, view=(0, 0, 1), width=100, perspective=0.0, **FLAT))
    np.testing.assert_array_equal(image, image[:, ::-1])
    with pytest.raises(ValueError, match="entries for"):
        whole.render(colors[:-1])


def test_values_are_always_given_per_cell():
    """A mirrored half has as many points as the tissue has cells; the values must still be those of the cells."""
    points = np.random.default_rng(6).uniform(0, 100, (200, 3)) * [-1, 1, 1]
    tissue = mp.Tissue3D(np.concatenate([points, points * [-1, 1, 1]]), voxel_size=20.0)
    whole = tissue.mirrored()
    assert len(whole.points) == len(tissue.points)
    side = np.repeat([1.0, 0.0], 200)
    assert whole.field(side).sum() == pytest.approx(400, rel=1e-3)


def test_slabs_are_equally_thick_and_keep_their_order(sphere):
    tissue, _, _ = sphere
    offsets = tissue.slab_offsets(4, gap=300.0)
    assert not offsets[:, :2].any()
    np.testing.assert_allclose(np.unique(offsets[:, 2]), [-450, -150, 150, 450])
    z, moved = tissue.points[:, 2], tissue.points[:, 2] + offsets[:, 2]
    np.testing.assert_array_equal(np.argsort(z, kind="stable"), np.argsort(moved, kind="stable"))
    thickness = [np.ptp(z[offsets[:, 2] == value]) for value in np.unique(offsets[:, 2])]
    np.testing.assert_allclose(thickness, np.ptp(z) / 4, rtol=0.02)
    assert tissue.render("#336699", offsets=offsets, view=(1, 0, 0), width=100).size[1] < tissue.render("#336699", view=(1, 0, 0), width=100).size[1]
    with pytest.raises(ValueError, match="shape"):
        tissue.render("#336699", offsets=offsets[:-1])
    with pytest.raises(ValueError, match="combined"):
        tissue.render("#336699", offsets=offsets, cut=mp.Plane.across("z", 0.0))


def test_field_keeps_the_weight_and_smoothing_a_linear_value(sphere):
    tissue, _, _ = sphere
    weights = np.random.default_rng(4).uniform(0, 2, len(tissue.points))
    assert tissue.field(weights).sum() == pytest.approx(weights.sum(), rel=1e-3)
    x = tissue.points[:, 0].copy()
    deep = np.linalg.norm(tissue.points, axis=1) < 600
    noisy = x + np.random.default_rng(5).normal(0, 200, len(x))
    noisy[::7] = np.nan
    smooth = tissue.smooth(noisy, smoothness=2.0)
    assert np.abs(smooth - x)[deep].std() < 50 and np.isfinite(smooth[::7][deep[::7]]).all()
    left = tissue.smooth(np.ones(len(x)), smoothness=1.0, where=x < -300)
    assert np.isnan(left[x > 300]).all() and np.allclose(left[x < -400], 1)


def test_missing_weights_are_left_out(sphere):
    tissue, _, _ = sphere
    weights = np.where(tissue.points[:, 1] > 0, 1.0, 0.0)
    missing = np.arange(len(weights)) % 3 == 0
    known = np.where(missing, np.nan, weights)
    assert tissue.field(known).sum() == pytest.approx(weights[~missing].sum(), rel=1e-3)
    surface, expected = (tissue.surface(w, enclose=0.8).distance for w in (known, np.where(missing, 0.0, weights)))
    np.testing.assert_array_equal(surface, expected)


def test_surface_encloses_the_chosen_cells(sphere):
    """A surface around an inner ball holds the requested share of its cells and has about its size."""
    tissue, _, _ = sphere
    inner = np.linalg.norm(tissue.points, axis=1) < 500
    surface = tissue.surface(inner, "#0000ff", enclose=0.9, solid=True)
    within = tissue.volume.sample(surface.distance, tissue.points) > 0
    assert within[inner].mean() == pytest.approx(0.9, abs=0.06) and within[~inner].mean() < 0.05    # measured: 0.86
    assert (surface.distance > 0).sum() * tissue.volume.voxel_size ** 3 == pytest.approx(0.9 * 4 / 3 * np.pi * 500 ** 3, rel=0.08)  # measured: 0.96
    image = _pixels(tissue.render("#ff0000", 0.01, surfaces=[surface], width=100, view=(0, 0, 1), **FLAT))
    middle = image[image.shape[0] // 2, 50]
    assert middle[2] > middle[0] + 50


def test_surface_closes_a_cavity(sphere):
    tissue, _, _ = sphere
    radius = np.linalg.norm(tissue.points, axis=1)
    shell = (radius > 350) & (radius < 550)
    centre = np.zeros((1, 3))
    open_, closed = (tissue.surface(shell, closing=c) for c in (0, 4))
    assert tissue.volume.sample(open_.distance, centre) < 0 < tissue.volume.sample(closed.distance, centre)
    with pytest.raises(ValueError, match="min_size"):
        tissue.surface(shell, min_size=10 ** 6)
    with pytest.raises(ValueError, match="positive"):
        tissue.surface(np.zeros(len(radius)))


def test_tissue_of_a_reconstruction(fast_config):
    result = manta.reconstruct(make_slices([400, 380, 360]), skip=0, pair_config=fast_config(), verbose=False,
                               representation_config=manta.RepresentationConfig(n_pcs=4, n_nmf=3),
                               domain_config=manta.DomainConfig(n_domains=4, levels=(2,), n_features=6),
                               stack_config=manta.StackConfig(n_iter=1, n_samples=2))
    tissue = mp.Tissue3D.from_reconstruction(result, seed=3)
    np.testing.assert_array_equal(tissue.points[:, :2], result.all_xyz()[:, :2])
    assert np.abs(tissue.points[:, 2] - result.all_xyz()[:, 2]).max() <= 50


# ---------------------------------------------------------------- series of pictures
def test_turntable_keeps_the_scale_and_closes_the_circle(sphere):
    tissue, _, _ = sphere
    frames = [np.asarray(f) for f in mp.turntable(tissue, "#336699", 0.9, n_frames=4, view=(0, 0.3, 1), width=80)]
    assert len(frames) == 4 and len({f.shape for f in frames}) == 1
    area = [(f[..., 3] > 128).sum() for f in frames]
    assert np.ptp(area) < 0.03 * np.mean(area)                                           # rows of pixels at the edge; measured: 0.019
    x = tissue.points[:, 0]
    colors = np.where((x > 0)[:, None], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    front, _, back, _ = (_pixels(f) for f in mp.turntable(tissue, colors, 0.95, n_frames=4, view=(0, 0, 1), width=80, **FLAT))
    row = front.shape[0] // 2
    assert front[row, 55].argmax() == 0 and back[row, 55].argmax() == 2
    _, quarter, _, _ = (_pixels(f) for f in mp.turntable(tissue, colors, 0.95, n_frames=4, view=(1, 0, 0), width=80, **FLAT))
    assert quarter[row, 25].argmax() == 0 and quarter[row, 55].argmax() == 2


@pytest.mark.parametrize("flat", [False, True])
def test_sweep_starts_at_the_viewer_and_has_one_size(sphere, flat):
    tissue, _, _ = sphere
    frames = [_pixels(f) for f in mp.sweep(tissue, "#ff0000", 0.9, axis="z", n_frames=3, start=600.0, stop=-600.0, flat=flat, view=(0.3, 0.2, 1),
                                           width=80, background="white")]
    assert len(frames) == 3 and len({f.shape for f in frames}) == 1
    red = [((f[..., 0] - f[..., 2]) > 60).sum() for f in frames]
    assert red[1] > red[0] and red[1] > red[2] if flat else red[2] < red[1]
    with pytest.raises(ValueError, match="parallel"):
        next(mp.sweep(tissue, "#ff0000", axis="x", view=(0, 0, 1)))


@pytest.mark.parametrize("side", [1, -1])
def test_sweep_runs_through_the_whole_tissue_away_from_the_viewer(sphere, side):
    tissue, _, _ = sphere
    frames = mp.sweep(tissue, "#ff0000", 0.9, axis="z", n_frames=2, view=(0.3, 0.2, side), width=80, show_planes=False, **FLAT)
    first, last = (_pixels(frame) for frame in frames)
    left = [(f[..., 0] - f[..., 2] > 60).sum() for f in (first, last)]
    assert left[0] > 20 * max(left[1], 1)


def test_animations_are_written(tmp_path):
    frames = [Image.new("RGBA", (31, 20), (255, 0, 0, a)) for a in (0, 128, 255)]
    with Image.open(mp.save_animation(iter(frames), tmp_path / "a.gif", fps=20)) as image:
        assert image.n_frames == 3 and image.info["duration"] == 50 and image.convert("RGB").getpixel((5, 5)) == (255, 255, 255)
    with pytest.raises(ValueError, match="at least one"):
        mp.save_animation([], tmp_path / "b.gif")
    with pytest.raises(ValueError, match="use .gif or .mp4"):
        mp.save_animation(frames, tmp_path / "c.avi")


@pytest.mark.parametrize("name", ["a.gif", "a.mp4"])
def test_a_failed_animation_leaves_the_old_file(tmp_path, monkeypatch, name):
    def frames():
        yield Image.new("RGB", (8, 8))
        raise KeyError("no more pictures")

    program = tmp_path / "ffmpeg"
    program.write_text('#!/bin/sh\nfor last; do :; done\ncat > "$last"\n')
    program.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda name: str(program))
    path = tmp_path / name
    path.write_text("old")
    with pytest.raises(KeyError):
        mp.save_animation(frames(), path)
    with pytest.raises(ValueError, match="same size"):
        mp.save_animation([Image.new("RGB", (8, 8)), Image.new("RGB", (8, 9))], path)
    assert path.read_text() == "old" and sorted(p.name for p in tmp_path.iterdir()) == sorted([name, "ffmpeg"])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_mp4_with_ffmpeg(tmp_path):
    path = mp.save_animation([Image.new("RGB", (31, 21), (k, 0, 0)) for k in range(3)], tmp_path / "a.mp4")
    assert path.read_bytes()[4:8] == b"ftyp"


def test_arguments_of_ffmpeg(tmp_path, monkeypatch):
    program = tmp_path / "ffmpeg"
    program.write_text(f"#!/bin/sh\necho \"$@\" > {tmp_path}/arguments\ncat > {tmp_path}/pixels\nfor last; do :; done\n: > \"$last\"\n")
    program.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda name: str(program))
    frames = [Image.new("RGB", (31, 20), (k, 0, 0)) for k in range(3)]
    mp.save_animation(frames, tmp_path / "a.mp4", fps=60)
    assert (tmp_path / "pixels").read_bytes() == b"".join(f.tobytes() for f in frames)
    assert "-s 31x20 -r 60" in (tmp_path / "arguments").read_text()
    program.write_text("#!/bin/sh\nexit 3\n")
    larger_than_a_pipe = Image.new("RGB", (400, 400))
    with pytest.raises(RuntimeError, match="status 3"):
        mp.save_animation([larger_than_a_pipe] * 3, tmp_path / "a.mp4")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        mp.save_animation(frames, tmp_path / "a.mp4")


# ---------------------------------------------------------------- sections as input
def test_sections_fill_the_space_between_them(sphere):
    tissue, coords, z = sphere
    section = np.repeat(np.arange(len(z)), [len(c) for c in coords])
    np.testing.assert_array_equal(tissue.points[:, :2], np.concatenate(coords))
    offset = tissue.points[:, 2] - z[section]
    assert np.abs(offset).max() <= 50 + 1e-9 and offset.std() == pytest.approx(100 / np.sqrt(12), rel=0.02)


def test_cells_move_towards_their_place_in_the_neighbour():
    """Half way between two sections, both give the same position; uneven gaps are filled completely."""
    rng, z = np.random.default_rng(3), np.array([0.0, 100, 300])
    base = rng.uniform(-500, 500, (4000, 2))
    coords = [base + [20 * k, 0] for k in range(3)]
    after, before = [base + [20 * min(k + 1, 2), 0] for k in range(3)], [base + [20 * max(k - 1, 0), 0] for k in range(3)]
    points = mp.Tissue3D.from_sections(coords, z, after, before, voxel_size=50.0).points.reshape(3, -1, 3)
    shift = points[..., 0] - base[:, 0]
    expected = np.interp(points[..., 2], z, [0, 20, 40])
    np.testing.assert_allclose(shift, expected, atol=1e-9)
    assert points[1, :, 2].min() < 55 and points[1, :, 2].max() > 195


def test_wrong_input_is_rejected():
    coords = [np.random.default_rng(k).uniform(0, 100, (50, 2)) for k in range(2)]
    with pytest.raises(ValueError, match="increase"):
        mp.Tissue3D.from_sections(coords, [100.0, 0.0])
    with pytest.raises(ValueError, match="2 sections"):
        mp.Tissue3D.from_sections(coords, [0.0])
    with pytest.raises(ValueError, match="one position for every cell"):
        mp.Tissue3D.from_sections(coords, [0.0, 1.0], next_coords=[coords[0], coords[1][:-1]])
    with pytest.raises(ValueError, match="finite"):
        mp.Tissue3D(np.full((20, 3), np.nan))


def test_opacity_grows_with_the_value():
    values = np.array([0.0, np.nan, 1.0, 2.0, 3.0])
    colors, opacity = mp.cell_style(values=values, colors="#ff0000", opacity=0.5, context_opacity=0.01, high=100)
    assert np.all(np.diff(opacity[2:]) > 0) and opacity[-1] == pytest.approx(0.51)
    assert opacity[0] == pytest.approx(0.01) and opacity[1] == 0
    np.testing.assert_allclose(colors[-1], [1, 0, 0])
    colors, opacity = mp.cell_style(values=np.zeros(4))
    assert np.ptp(opacity) == 0
    with pytest.raises(ValueError, match="negative"):
        mp.cell_style(values=[-1.0, 1.0])
    with pytest.raises(ValueError, match="either"):
        mp.cell_style()
    with pytest.raises(ValueError, match="highlight"):
        mp.cell_style(values=values, highlight=["a"])


def test_highlighted_categories_keep_their_colour():
    labels = np.array(["a", "b", "c", "a"])
    everything, _ = mp.cell_style(labels=labels)
    colors, opacity = mp.cell_style(labels=labels, highlight=["b"])
    np.testing.assert_allclose(colors[1], everything[1])
    assert opacity[1] > 5 * opacity[0] and opacity[0] == opacity[2]
    np.testing.assert_allclose(mp.cell_style(labels=labels, colors="Spectral")[0][0], [0x9e / 255, 0x01 / 255, 0x42 / 255], atol=0.005)
    with pytest.raises(ValueError, match="unknown"):
        mp.cell_style(labels=labels, highlight=["d"])
    with pytest.raises(ValueError, match="3 categories"):
        mp.cell_style(labels=labels, colors=["#000000"])


def test_categories_missing_from_a_mapping_are_context():
    colors, opacity = mp.cell_style(labels=["a", "b"], colors={"a": "#ff0000"})
    assert opacity[0] == 0.8 and opacity[1] < 0.05 and np.ptp(colors[1]) < 0.1


def test_legend_names_the_shown_categories(sphere):
    tissue, _, _ = sphere
    labels = np.where(tissue.points[:, 0] > 0, "right", "left")
    panel = mp.plot_tissue_3d.panel(tissue, labels=labels, highlight=["left"], pixels=80)
    assert [mark.label for mark in panel.marks[1:]] == ["left"]
    assert mp.plot_tissue_3d.panel(tissue, values=tissue.points[:, 1].clip(0), pixels=80).marks[1:] == []


def test_values_on_a_colour_scale():
    scale = mp.ColorScale("viridis", -1.0, 1.0)
    colors, opacity = mp.cell_style(values=[-5.0, -1.0, 1.0, np.nan], scale=scale)
    np.testing.assert_allclose(colors[0], colors[1])
    np.testing.assert_allclose(colors[2], [0.993248, 0.906157, 0.143936], atol=1e-5)
    np.testing.assert_allclose(opacity, [0.8, 0.8, 0.8, 0.016])
    with pytest.raises(ValueError, match="needs values"):
        mp.cell_style(labels=["a"], scale=scale)
    with pytest.raises(ValueError, match="replaces colors"):
        mp.cell_style(values=[1.0], colors="#ff0000", scale=scale)


def test_figure_of_sections_has_true_units(sphere):
    tissue, _, _ = sphere
    planes = [mp.Plane.tilted(angle) for angle in (0, 45, 90)]
    rows = mp.plot_tissue_sections.panel(tissue, planes, labels=(tissue.points[:, 0] > 0).astype(int), view=(0.3, 1, 1), pixels=80)
    assert [len(row) for row in rows] == [3, 3]
    for panel in rows[1]:
        margins = 2 * 0.03
        assert panel.marks[0].extent[1] * (1 - margins) == pytest.approx(2000, rel=0.01)       # measured: 0.995
    assert [mark.label for mark in rows[1][-1].marks[1:]] == ["0", "1"]
    with pytest.raises(ValueError, match="2 titles"):
        mp.plot_tissue_sections.panel(tissue, planes, values=tissue.points[:, 0].clip(0), titles=["a", "b"])
