"""Rigid and non-rigid registration of two sections."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import manta
from manta.backend import NumpyBackend, TorchBackend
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
    np.testing.assert_array_equal(trace[-1]["after"], run(rigid_refinement=False, pose_search=False).source_transformed)


def test_rigid_skips_passes_without_filled_bins(sections):
    a, b = sections
    result = manta.align_rigid(a.coords, b.coords, a.embedding, b.embedding, manta.PairwiseConfig(min_bin_points=10_000, pose_search=False), verbose=False)
    assert all(h["status"].startswith("skipped") for h in result.history)
    np.testing.assert_array_equal(result.rotation, np.eye(2))


def test_rigid_skips_passes_with_fewer_matches_than_a_ransac_sample(moved):
    """The coarse passes have more than three matches, but fewer than are drawn per trial."""
    *arguments, _ = moved
    config = manta.PairwiseConfig(ransac_iter=300, pose_search=False)
    n_matches = [h["n_matches"] for h in manta.align_rigid(*arguments, config, verbose=False).history]
    assert 3 <= n_matches[0] < n_matches[-1]
    config = replace(config, ransac_min_samples=n_matches[0] + 1)
    result = manta.align_rigid(*arguments, config, verbose=False)
    assert result.history[0] == dict(bin_size=result.history[0]["bin_size"], status="skipped; too few matches", n_matches=n_matches[0])
    trace = rigid_trace(*arguments, config)
    assert [p["bin_size"] for p in trace] == [h["bin_size"] for h in result.history if h["status"] == "ok"]

    result = manta.align_rigid(*arguments, replace(config, ransac_min_samples=10_000), verbose=False)
    assert [h["status"] for h in result.history] == ["skipped; too few matches"] * 3
    np.testing.assert_array_equal(result.source_transformed, arguments[0])
    assert rigid_trace(*arguments, replace(config, ransac_min_samples=10_000)) == []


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


def test_positions_and_scores_do_not_depend_on_the_posterior(sections, domain_arguments, fast_config, monkeypatch):
    """The posterior can be left out, as the comparison of the deformation scales does."""
    a, b = sections
    posteriors, frequencies, memberships = domain_arguments(sections)
    arguments, align, received = (a.coords, b.coords, *posteriors, frequencies, memberships), pairwise_non_rigid.align_non_rigid, []
    with_posterior, without = (align(*arguments, fast_config(max_posterior_points=points), verbose=False) for points in (1200, 0))
    for name in ("coefficients", "kernel_variance", "outlier_weight", "label_noise", "source_in_overlap", "target_in_overlap", "score", "support"):
        np.testing.assert_array_equal(getattr(with_posterior, name), getattr(without, name))
    assert without.checks == with_posterior.checks and without.posterior_covariance is None and without.posterior_lattice is None
    assert np.isnan(without.cell_displacement_sd).all() and np.isfinite(with_posterior.cell_displacement_sd).all()

    def fit(*args, **kwargs):
        """Registration that always computes the posterior."""
        received.append(args[6].max_posterior_points)
        return align(*args[:6], replace(args[6], max_posterior_points=1200), **kwargs)

    config = fast_config(auto_deformation_scale=(0.001, 0.02), partial_overlap="never")
    scores = align(*arguments, config, verbose=False).selection["scores"]
    monkeypatch.setattr(pairwise_non_rigid, "align_non_rigid", fit)
    assert align(*arguments, config, verbose=False).selection["scores"] == scores
    assert received == [0, 0, 1200]                                                     # the final registration has a posterior


def test_flexibility_compares_the_learned_smoothness_with_the_setting(sections, fast_config):
    """The prior precision falls with the square of the deformation scale, so the ratio is that of two scales."""
    a, b = sections
    extent = float(np.ptp(np.concatenate([a.coords, b.coords]), axis=0).max())
    found = {scale: manta.align_non_rigid(a.coords, b.coords, config=fast_config(deformation_scale=scale), verbose=False) for scale in (0.001, 0.02)}
    for scale, result in found.items():
        n = result.lattice.n_control
        implied = np.sqrt((n - 3) / result.smoothness / ((4 * np.pi / extent) ** 4 * extent ** 2 / 2)) / extent
        assert result.checks["flexibility"] == pytest.approx(implied / scale)
    assert found[0.001].checks["flexibility"] > found[0.02].checks["flexibility"]
    for changes in (dict(point_mode="never"), dict(learn_smoothness=False)):
        assert np.isnan(manta.align_non_rigid(a.coords, b.coords, config=fast_config(**changes), verbose=False).checks["flexibility"])


def test_candidate_scales_are_fitted_with_the_transform(sections, fast_config, monkeypatch):
    """Every candidate and the final registration start at the given transform."""
    a, b = sections
    transform, received, align = (rotation(-12), np.zeros(2)), [], pairwise_non_rigid.align_non_rigid

    def record(*args, **kwargs):
        received.append(kwargs.get("transform"))
        return align(*args, **kwargs)

    monkeypatch.setattr(pairwise_non_rigid, "align_non_rigid", record)
    config = fast_config(auto_deformation_scale=(0.001, 0.02), point_max_iter=1, partial_overlap="never")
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


def test_rotation_search_turns_the_transformed_source(sections, domain_arguments, fast_config):
    """The scanned rotation follows the given transform: the start of the fit is a rotation of the transformed source."""
    a, b = sections
    posteriors, frequencies, memberships = domain_arguments(sections)
    source = a.coords @ rotation(90).T
    linear, translation, starts = rotation(-60), np.array([60.0, -40.0]), {}

    def record(stage, step, lattice, coefficients):
        starts.setdefault(stage, lattice.transform(source, coefficients))

    result = manta.align_non_rigid(source, b.coords, *posteriors, frequencies, memberships, fast_config(rotation_search=True),
                                   transform=(linear, translation), callback=record, verbose=False)
    angle = result.image_history[0]["rotation_scan_angle"]
    assert angle == pytest.approx(-30, abs=6)
    transformed = source @ linear.T + translation
    centre = transformed.mean(0)
    np.testing.assert_allclose(starts["rotation"], (transformed - centre) @ rotation(angle).T + centre, atol=1e-6)
    assert np.linalg.norm(result.transform() - a.coords, axis=1).mean() < 120


def test_fold_guard_keeps_the_prior_centre(sections, fast_config):
    """
    The fold guard stiffens the prior around its centre. The centre is an affine map, which has no bending energy, so the
    right-hand side of the linear system does not depend on the smoothness.
    """
    a, b = sections
    solved = []

    class RecordingBackend(NumpyBackend):
        def cholesky(self, matrix):
            solved.append([matrix])
            return super().cholesky(matrix)

        def cho_solve(self, factor, right_hand_side):
            solution = super().cho_solve(factor, right_hand_side)
            solved[-1] += [right_hand_side, solution]
            return solution

    source, linear = a.coords @ rotation(60).T, rotation(-60)
    config = fast_config(fold_threshold=2.0, point_max_iter=1, point_mode="always")          # the guard never accepts
    result = manta.align_non_rigid(source, b.coords, config=config, transform=(linear, np.zeros(2)), backend=RecordingBackend(), verbose=False)
    centre = result.lattice.nodes @ (linear - np.eye(2)).T
    first_system = solved[0][0]
    assert len(solved) == 8 and np.abs(solved[-1][0]).max() > 50 * np.abs(first_system).max()
    for system, right_hand_side, solution in solved:
        current = right_hand_side + (system - first_system) @ centre            # prior term with the smoothness of this retry
        np.testing.assert_allclose(solution, np.linalg.solve(system, current), atol=1e-4)
    assert np.linalg.norm(result.transform() - a.coords, axis=1).mean() < 120            # 900 um without the transform


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_entropy_of_impossible_correspondences(dtype):
    """Responsibilities and outlier probabilities of exactly zero do not contribute to the entropy."""
    source, target = np.array([[0.0, 0.0], [1.0, 0.0], [500.0, 0.0]]), np.array([[0.4, 0.0], [500.0, 0.0], [250.0, 0.0]])
    arguments = (source, np.ones(3), np.ones((3, 1)), np.ones((3, 1)), np.ones(1), target, 1.0, 1e-3, 0.5, 1e40, 3)
    reference = NumpyBackend().estep_knn(*arguments, return_pairs=True)
    statistics = TorchBackend("cpu", dtype).estep_knn(*arguments, return_pairs=True)
    assert (statistics["responsibilities"] == 0).any() and np.isfinite(reference["entropy"]).all()
    for name in ("entropy", "outlier_probability", "matched_mass", "matched_sum", "label_noise_mass", "gain"):
        np.testing.assert_allclose(statistics[name], reference[name], rtol=1e-5, atol=1e-5, err_msg=name)
