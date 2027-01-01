"""Sections that stick out of a stack are found, a bent stack is not blamed."""
import numpy as np
import pytest

from manta import plotting as mp
from manta.metrics import surface_jitter
from manta.plotting.tissue_figures import CONTEXT_OPACITY, cell_style

from conftest import tissue

Z = 100.0 * np.arange(9)
BAD, SHIFT = 4, 80.0


def stack(bend=0.0, growth=0.0, shift=(0.0, 0.0), size=1.0):
    """Ellipses of 3000 x 2200 um along a parabola, every one larger than the last; section BAD is displaced or enlarged."""
    rng, t = np.random.default_rng(0), np.linspace(-1, 1, len(Z))
    coords = [tissue(rng, 12000) * (1 + growth * t[k]) + [0.0, bend * t[k] ** 2] for k in range(len(Z))]
    coords[BAD] = coords[BAD] * size + shift
    return coords


def test_a_bent_stack_has_no_jitter():
    """300 um of bend, up to 130 um between neighbours, change nothing: the banana may stay a banana."""
    straight, bent = surface_jitter(stack(), Z), surface_jitter(stack(bend=300.0, growth=0.1), Z)
    assert len(straight.flagged) == len(bent.flagged) == 0
    assert np.nanmax(bent.rms) < 1.5 * np.nanmax(straight.rms) < 0.3 * SHIFT


@pytest.mark.parametrize("bend", [0.0, 300.0])
def test_a_displaced_section_is_found(bend):
    """Its outline deviates by the shift times the cosine to the normal; the neighbours are not blamed."""
    coords = stack(bend=bend, shift=(SHIFT, 0.0))
    jitter = surface_jitter(coords, Z)
    assert jitter.flagged.tolist() == [BAD]
    outline = jitter.outlines[BAD] - [SHIFT, bend * np.linspace(-1, 1, len(Z))[BAD] ** 2]
    normal = outline / np.array([1500.0, 1100.0]) ** 2
    expected = SHIFT * normal[:, 0] / np.linalg.norm(normal, axis=1)
    noise = np.nanmedian(np.delete(jitter.rms, BAD))
    assert np.sqrt(np.mean((jitter.deviations[BAD] - expected) ** 2)) < 2.5 * noise < 0.5 * SHIFT


@pytest.mark.parametrize("size, sign", [(1.06, 1), (0.94, -1)])
def test_sign_of_the_deviation(size, sign):
    """Positive where a section is larger than its neighbours let expect."""
    jitter = surface_jitter(stack(size=size), Z)
    assert jitter.flagged.tolist() == [BAD] and sign * np.median(jitter.deviations[BAD]) > 40.0


def test_ends_are_not_judged():
    coords = stack()
    coords[0] = coords[0] + [300.0, 0.0]
    jitter = surface_jitter(coords, Z)
    assert jitter.reliable.tolist() == [False] + [True] * 7 + [False]
    assert np.isnan(jitter.rms[[0, -1]]).all() and np.isnan(jitter.deviations[0]).all() and 0 not in jitter.flagged


def test_uneven_distances():
    """The course along z uses the positions: the same parabola sampled unevenly is still no jitter."""
    rng, z = np.random.default_rng(1), np.array([0.0, 100, 200, 400, 500, 700, 800, 900])
    coords = [tissue(rng, 4000) + [0.0, 600.0 * (value / 450 - 1) ** 2] for value in z]
    assert len(surface_jitter(coords, z).flagged) == 0
    assert np.nanmax(surface_jitter(coords, 100.0 * np.arange(8)).rms) > 1.5 * np.nanmax(surface_jitter(coords, z).rms)


@pytest.mark.parametrize("coords, z, options, message", [
    (stack()[:4], Z[:4], {}, "five sections"), (stack(), Z[:-1], {}, "one strictly increasing"), (stack(), Z[::-1], {}, "one strictly increasing"),
    (stack(), Z, dict(wavelength=2.0), "larger than 2")])
def test_wrong_input_is_refused(coords, z, options, message):
    with pytest.raises(ValueError, match=message):
        surface_jitter(coords, z, **options)


def test_line_plot_circles_the_flagged_section():
    before, after = surface_jitter(stack(shift=(SHIFT, 0.0)), Z), surface_jitter(stack(), Z)
    panel = mp.plot_jitter.panel({"before": before, "after": after})
    circles = panel.marks[0]
    assert np.ravel(circles.x).tolist() == [BAD] and np.ravel(circles.y).tolist() == [before.rms[BAD]]
    assert not any(getattr(mark, "label", "") == "sticks out" for mark in mp.plot_jitter.panel(after).marks)
    with pytest.raises(ValueError, match="same sections"):
        mp.plot_jitter.panel({"a": before, "b": surface_jitter(stack()[:-1], Z[:-1])})


def test_3d_plot_colours_the_surface_only(monkeypatch):
    """Cells next to the outline get their deviation, all others stay grey; with flagged_only only those of the flagged section."""
    coords = stack(shift=(SHIFT, 0.0))
    jitter, tissue_3d = surface_jitter(coords, Z), mp.Tissue3D.from_sections(coords, Z)
    drawn = {}
    render = mp.Tissue3D.render
    monkeypatch.setattr(mp.Tissue3D, "render", lambda self, colors, opacity, **options: drawn.update(opacity=opacity) or render(self, colors, opacity, **options))
    section = np.repeat(np.arange(len(Z)), [len(c) for c in coords])
    mp.plot_jitter_3d.panel(tissue_3d, jitter, coords, pixels=160, depth=100.0)
    colored = drawn["opacity"] > CONTEXT_OPACITY
    assert set(section[colored]) == set(range(1, len(Z) - 1)) and 0.05 < colored.mean() < 0.4
    mp.plot_jitter_3d.panel(tissue_3d, jitter, coords, pixels=160, depth=100.0, flagged_only=True)
    assert set(section[drawn["opacity"] > CONTEXT_OPACITY]) == {BAD}
    with pytest.raises(ValueError, match="same sections and cells"):
        mp.plot_jitter_3d.panel(tissue_3d, jitter, coords[:-1])
    assert cell_style(values=np.array([np.nan, 1.0]), scale=mp.ColorScale("viridis", 0, 1))[1][0] == CONTEXT_OPACITY
