"""Rigid and non-rigid registration of two sections."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import manta
from manta.plotting import rigid_trace
from manta.registration import _image, pairwise_non_rigid
from manta.registration._common import _channels, _occupied_area
from manta.core.bspline import Lattice
from manta.core.graph import median_spacing

from conftest import make_sections, rotation, wave

ANGLE, SHIFT = 25.0, np.array([9000.0, -4000.0])


@pytest.fixture(scope="module")
def moved():
    """Two undeformed sections, the source rotated and far away from the target."""
    source, target = make_sections([4500, 5000])
    return source.points @ rotation(ANGLE).T + SHIFT, target.points, source.embedding, target.embedding, source.points


@pytest.fixture(scope="module")
def sections():
    return make_sections([700, 600])


# ---------------------------------------------------------------- rigid
def test_rigid_recovers_a_known_transform_with_default_settings(moved):
    *arguments, truth = moved
    result = manta.align_rigid(*arguments, verbose=False)
    extent = max(np.ptp(arguments[0], 0).max(), np.ptp(arguments[1], 0).max())
    np.testing.assert_allclose([h["bin_size"] for h in result.history], [extent / 4, extent / 8, extent / 16])
    angle = np.rad2deg(np.arctan2(result.rotation[1, 0], result.rotation[0, 0]))
    assert angle == pytest.approx(-ANGLE, abs=4)
    assert np.sqrt(((result.source_transformed - truth) ** 2).sum(1).mean()) < 0.025 * extent
    np.testing.assert_array_equal(result.transform(), result.source_transformed)


@pytest.mark.parametrize("unit", [1e-3, 1e4])
def test_rigid_does_not_depend_on_the_unit(moved, unit):
    source, target, *embeddings, _ = moved
    reference = manta.align_rigid(source, target, *embeddings, verbose=False)
    scaled = manta.align_rigid(source * unit, target * unit, *embeddings, verbose=False)
    np.testing.assert_allclose(scaled.rotation, reference.rotation, atol=1e-9)
    np.testing.assert_allclose(scaled.translation / unit, reference.translation, atol=1e-5)


def test_rigid_uses_the_ransac_threshold(moved):
    *arguments, _ = moved
    config = manta.PairwiseConfig(ransac_iter=300)
    run = lambda **changes: manta.align_rigid(*arguments, replace(config, **changes), verbose=False)
    reference = run()
    np.testing.assert_array_equal(run(fold_threshold=0.9).rotation, reference.rotation)
    assert run(ransac_threshold=0.2).history[0]["n_inliers"] < reference.history[0]["n_inliers"]
    trace = rigid_trace(*arguments, config)
    assert [p["tolerance"] for p in trace] == [config.ransac_threshold * p["bin_size"] for p in trace]
    np.testing.assert_array_equal(trace[-1]["after"], reference.source_transformed)


def test_rigid_skips_passes_without_filled_bins(sections):
    a, b = sections
    result = manta.align_rigid(a.coords, b.coords, a.embedding, b.embedding, manta.PairwiseConfig(min_bin_points=10_000), verbose=False)
    assert all(h["status"].startswith("skipped") for h in result.history)
    np.testing.assert_array_equal(result.rotation, np.eye(2))


# ---------------------------------------------------------------- image objective
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("centred", [False, True])
def test_gradient_of_the_image_objective(sections, monkeypatch, affine, centred):
    """Analytic gradient against central differences, with and without a centre of the prior."""
    a, b = sections
    captured = []

    def minimize(objective, start, **kwargs):
        captured.append((objective, np.asarray(start)))
        return SimpleNamespace(x=start, nfev=1, fun=0.0)

    monkeypatch.setattr(_image, "minimize", minimize)
    rng = np.random.default_rng(0)
    points = np.r_[a.coords, b.coords]
    lattice = Lattice.from_bounds(points.min(0) - 100, points.max(0) + 100, 700.0)
    coefficients = rng.normal(0, 20, (lattice.n_control, 2))
    centre = rng.normal(0, 100, (lattice.n_control, 2)) if centred else None
    stencils, _ = lattice.bending_stencils()
    precision = (10 * stencils.T @ stencils + 1e-2 * sp.eye(lattice.n_control)).tocsr()
    channels = _channels(a.posterior, b.posterior, a.posterior.mean(0))
    config = manta.PairwiseConfig(image_precondition=None, image_outer=1, pixels_per_sigma=4.0)
    _image._image_stage(a.coords, b.coords, *channels, 250.0, lattice, coefficients, precision, centre, _occupied_area(a.coords),
                        _occupied_area(b.coords), config, affine=affine, backend="numpy")
    objective, start = captured[0]
    start = start + rng.normal(0, 5, start.shape)
    gradient, step = objective(start)[1], 0.5
    for _ in range(5):
        direction = rng.normal(size=start.shape)
        numeric = (objective(start + step * direction)[0] - objective(start - step * direction)[0]) / (2 * step)
        assert numeric == pytest.approx(gradient @ direction, abs=0.01 * np.linalg.norm(gradient) * np.linalg.norm(direction))


# ---------------------------------------------------------------- non-rigid
def test_non_rigid_recovers_a_deformation(domain_arguments, fast_config):
    """
    A wave of 120 um along both axes. The sections are independent samples of the tissue, which alone gives an error of
    9 to 15 um (five seeds without deformation); with the wave it is 18 to 21 um, and the limit is 34 um.
    """
    a, b = make_sections([6000, 6000])
    posteriors, frequencies, memberships = domain_arguments([a, b])
    result = manta.align_non_rigid(a.points, b.points + wave(b.points, 120.0), *posteriors, frequencies, memberships, fast_config(), verbose=False)
    truth = wave(a.points, 120.0)
    error = np.linalg.norm(result.displacement() - truth, axis=1).mean()
    assert error < 0.3 * np.linalg.norm(truth, axis=1).mean()


@pytest.mark.parametrize("domains", [True, False])
def test_backends_agree(sections, domain_arguments, fast_config, domains):
    a, b = sections
    posteriors, frequencies, memberships = domain_arguments(sections)
    arguments = (*posteriors, frequencies, memberships) if domains else (None,) * 4
    results = [manta.align_non_rigid(a.coords, b.coords, *arguments, fast_config(), backend=backend, verbose=False) for backend in ("numpy", "torch")]
    np.testing.assert_allclose(results[0].displacement(), results[1].displacement(), atol=0.1)          # um; the field is 40 um
    np.testing.assert_allclose(results[0].cell_displacement_sd, results[1].cell_displacement_sd, rtol=1e-2)


@pytest.mark.parametrize("domains, block, backend", [(True, 0.08, "numpy"), (True, None, "torch"), (False, 0.08, "torch"), (False, None, "numpy"), (False, 0.08, None)])
def test_automatic_deformation_scale(sections, domain_arguments, fast_config, domains, block, backend):
    """The selection returns exactly the registration with the chosen scale, and passes every argument on."""
    a, b = sections
    posteriors, frequencies, memberships = domain_arguments(sections)
    arguments = (*posteriors, frequencies, memberships) if domains else (None,) * 4
    turned = a.coords @ rotation(12).T + [300, 100]
    transform = (rotation(-12), -rotation(-12) @ [300, 100])
    config, stages = fast_config(auto_deformation_scale=(0.001, 0.02), auto_holdout_block=block), []
    result = manta.align_non_rigid(turned, b.coords, *arguments, config, transform=transform, backend=backend, verbose=False,
                                   callback=lambda stage, step, lattice, coefficients: stages.append(stage))
    scores = result.selection["scores"]
    assert set(scores) == {0.001, 0.02} and np.isfinite(list(scores.values())).all()
    assert result.selection["chosen"] == max(scores, key=scores.get)
    assert stages.count("affine") == 1 and "point" in stages                            # only the final registration is reported
    direct = manta.align_non_rigid(turned, b.coords, *arguments, replace(config, auto_deformation_scale=None, deformation_scale=result.selection["chosen"]),
                                   transform=transform, backend=backend, verbose=False)
    np.testing.assert_allclose(result.transform(), direct.transform(), atol=1e-6)
    assert np.linalg.norm(result.transform() - a.coords, axis=1).mean() < 120            # 370 um without the transform


def test_candidate_scales_are_fitted_with_the_transform(sections, fast_config, monkeypatch):
    """Every candidate and the final registration start at the given transform."""
    a, b = sections
    transform, received, align = (rotation(-12), np.zeros(2)), [], pairwise_non_rigid.align_non_rigid

    def record(*args, **kwargs):
        received.append(kwargs.get("transform"))
        return align(*args, **kwargs)

    monkeypatch.setattr(pairwise_non_rigid, "align_non_rigid", record)
    config = fast_config(auto_deformation_scale=(0.001, 0.02), point_max_iter=1)
    align(a.coords @ rotation(12).T, b.coords, config=config, transform=transform, verbose=False)
    assert len(received) == 3 and all(given is transform for given in received)


def test_kernel_width_respects_its_lower_limit(sections, fast_config):
    a, b = sections
    smallest = 4.0 * median_spacing(a.coords)
    widths = [np.sqrt(manta.align_non_rigid(a.coords, b.coords, config=fast_config(point_sigma_min=limit), verbose=False).kernel_variance)
              for limit in (0.5, 4.0)]
    assert widths[0] < smallest and widths[1] >= smallest * (1 - 1e-9)


def test_steps_are_silent(sections, fast_config, capfd):
    a, b = sections
    config = fast_config(auto_deformation_scale=(0.001, 0.02), scales=(800.0, 400.0))
    manta.align_rigid(a.coords, b.coords, a.embedding, b.embedding, config, verbose=False)
    manta.align_non_rigid(a.coords, b.coords, config=config, verbose=False)
    assert capfd.readouterr() == ("", "")
