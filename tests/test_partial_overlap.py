"""Registration of sections that share only a part of the tissue."""
import warnings

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import manta
from manta.core.bspline import Lattice
from manta.registration import _checks, _image, _search, pairwise_non_rigid, pairwise_rigid
from manta.registration._common import _channels, _occupied_area, _overlap, _overlap_mixture

from conftest import MERGE, make_sections, make_slices, rotation

TARGET_AREA = np.pi * 1500 * 1100


def cropped(seed, cut=300.0, n=3000):
    """The source lacks the tissue at x > cut and the target that at x < -cut; the true transform is the identity."""
    a, b = make_sections([n, n], seed)
    keep = a.points[:, 0] < cut, b.points[:, 0] > -cut
    source, target = a.points[keep[0]], b.points[keep[1]]
    return SimpleNamespace(source=source, target=target, embeddings=(a.embedding[keep[0]], b.embedding[keep[1]]),
                           posteriors=(a.posterior[keep[0]], b.posterior[keep[1]]), frequencies=np.r_[a.posterior, b.posterior].mean(0),
                           shared=(source[:, 0] > -cut, target[:, 0] < cut))


def rms(mapped, truth):
    return float(np.sqrt(((mapped - truth) ** 2).sum(1).mean()))


@pytest.fixture(scope="module")
def pair():
    return cropped(0)


@pytest.fixture(scope="module")
def register(pair, fast_config):
    """Non-rigid registration of the cropped pair from the true position."""
    def run(**changes):
        return manta.align_non_rigid(pair.source, pair.target, *pair.posteriors, pair.frequencies, [MERGE, np.eye(6)], fast_config(**changes),
                                     verbose=False)
    return run


@pytest.fixture(scope="module")
def result(register):
    return register(partial_overlap="always")


# ---------------------------------------------------------------- rigid refinement
def test_refinement_improves_the_rigid_transform_of_cropped_sections(fast_config):
    """Eight seeds gave a mean error of 30 um after the passes and 17 um after the refinement; four of them are used here."""
    errors = {False: [], True: []}
    for seed in (0, 1, 3, 4):
        pair = cropped(seed)
        moved = pair.source @ rotation(25).T + [2000.0, -900.0]
        for refinement in errors:
            rigid = manta.align_rigid(moved, pair.target, *pair.embeddings, fast_config(rigid_refinement=refinement, pose_search=False), verbose=False)
            errors[refinement].append(rms(rigid.source_transformed, pair.source))
            assert (rigid.refinement is not None) == refinement
            np.testing.assert_allclose(rigid.transform(), rigid.source_transformed)
    assert np.mean(errors[True]) < 0.7 * np.mean(errors[False])
    assert max(errors[True]) < 35


def test_refinement_of_complete_sections(fast_config):
    """Independent samples of the same tissue: 28 to 39 um after the passes, 1 to 2.5 um after the refinement (three seeds)."""
    a, b = make_sections([4500, 5000])
    moved = a.points @ rotation(25).T + [9000.0, -4000.0]
    rigid = manta.align_rigid(moved, b.points, a.embedding, b.embedding, verbose=False)
    assert rigid.refinement["status"] == "ok" and rms(rigid.source_transformed, a.points) < 8


def test_rejected_refinement_keeps_the_transform_of_the_passes(pair, fast_config):
    moved = pair.source @ rotation(25).T + [2000.0, -900.0]
    align = lambda **changes: manta.align_rigid(moved, pair.target, *pair.embeddings, fast_config(pose_search=False, **changes), verbose=False)
    passes, rejected = align(rigid_refinement=False), align(refinement_max_shift=0.0)
    assert rejected.refinement["status"] == "rejected; moved too far" and rejected.refinement["shift"] > 0
    np.testing.assert_array_equal(rejected.source_transformed, passes.source_transformed)


def test_no_refinement_without_a_successful_pass(pair, fast_config):
    rigid = manta.align_rigid(pair.source, pair.target, *pair.embeddings, fast_config(min_bin_points=10_000, pose_search=False), verbose=False)
    assert rigid.refinement is None
    np.testing.assert_array_equal(rigid.source_transformed, pair.source)


# ---------------------------------------------------------------- search over all poses
@pytest.mark.parametrize("angle", [0, 97, 180, -140])
def test_search_finds_the_pose_without_the_passes(pair, fast_config, angle):
    """No bin has enough cells for the passes, so the pose can only come from the search."""
    moved = pair.source @ rotation(angle).T + [7000.0, -3000.0]
    rigid = manta.align_rigid(moved, pair.target, *pair.embeddings, fast_config(min_bin_points=10_000), verbose=False)
    assert rigid.inlier_matches is None and rigid.search["poses"][0]["origin"] == "search"
    assert rms(rigid.source_transformed, pair.source) < 40
    np.testing.assert_allclose(rigid.transform(), rigid.source_transformed)


def test_pose_of_the_passes_is_replaced_only_if_another_is_clearly_better(pair, fast_config, monkeypatch):
    best = lambda start: pairwise_rigid._best_pose(pair.source, pair.target, *pair.embeddings, start, 200.0, fast_config())
    (turn, shift), search = best((rotation(150), np.array([400.0, 0.0])))
    assert search["poses"][0]["origin"] == "search" and rms(pair.source @ turn.T + shift, pair.source) < 40
    (turn, shift), search = best((rotation(3), np.array([20.0, 0.0])))
    assert search["poses"][0]["origin"] == "passes" and rms(pair.source @ turn.T + shift, pair.source) < 40

    # Two poses with given scores: 1 for the passes, and a value above or below the bonus for the search
    monkeypatch.setattr(pairwise_rigid, "_find_poses", lambda *_: [(rotation(90), np.zeros(2))])
    monkeypatch.setattr(pairwise_rigid, "_refine", lambda *arguments: (arguments[4], arguments[5], {}))
    for score, origin in ((1.15, "passes"), (1.25, "search")):
        monkeypatch.setattr(pairwise_rigid, "_pose_score", lambda pose, *_: (score if pose[0][0, 0] < 0.5 else 1.0, 0.5))
        _, search = best((np.eye(2), np.zeros(2)))
        assert search["poses"][0]["origin"] == origin and len(search["poses"]) == 2
        assert search["margin"] == pytest.approx(1 - score if origin == "passes" else 1 - 1 / score)


def test_score_of_a_pose_needs_a_matching_pattern(pair):
    """Tissue that is of the same kind but has another pattern scores near zero, even if it overlaps completely."""
    features = _search._reduce(*pair.embeddings)
    images = [pairwise_rigid._local_means(points, values, 60.0) for points, values in zip((pair.source, pair.target), features)]
    score, overlap = _search._pose_score((np.eye(2), np.zeros(2)), *images)
    assert score > 1.5 and 0.2 < overlap < 0.5
    turned, _ = _search._pose_score((rotation(180), np.zeros(2)), *images)
    assert turned < 0.3 * score
    assert _search._pose_score((np.eye(2), np.array([1e5, 0.0])), *images) == (-np.inf, 0.0)


def test_uniform_tissue_of_the_same_kind_is_no_evidence():
    """Two sections with a left and a right region. Shifted, only regions of the same kind overlap, but nothing locates them."""
    rng, images = np.random.default_rng(0), []
    for section in make_sections([3000, 3000]):
        regions = np.c_[section.points[:, 0] > 0, section.points[:, 0] <= 0] * 3.0 + rng.normal(0, 0.3, section.points.shape)
        images.append(pairwise_rigid._local_means(section.points, regions, 60.0))
    in_place, shifted = (_search._pose_score((np.eye(2), np.array([x, 0.0])), *images)[0] for x in (0.0, 1300.0))
    assert in_place > 4 and abs(shifted) < 0.1


def symmetric_pair():
    """Tissue that looks the same after half a turn."""
    a, b = make_sections([2000, 2000])
    return [(s.points, np.exp(-(s.points / [500.0, 300.0]) ** 2) + np.random.default_rng(0).normal(0, 0.02, s.points.shape)) for s in (a, b)]


def test_an_uncertain_pose_is_reported(pair, fast_config):
    (source, source_embedding), (target, target_embedding) = symmetric_pair()
    with pytest.warns(manta.AlignmentWarning, match="rigid pose is uncertain.* turned by -?1[78][0-9] degrees"):
        rigid = manta.align_rigid(source, target, source_embedding, target_embedding, fast_config(), verbose=False)
    assert len(rigid.failures) == 1 and rigid.search["margin"] < 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert manta.align_rigid(pair.source, pair.target, *pair.embeddings, fast_config(), verbose=False).failures == []


@pytest.mark.parametrize("bidirectional", [False, True])
def test_stacks_report_an_uncertain_rigid_pose(fast_config, monkeypatch, bidirectional):
    """The rigid step of a stack is hidden, so its messages belong to the registration of the pair."""
    module = manta.reconstruction.reconcile if bidirectional else manta.reconstruction.pipeline
    align = module.align_rigid

    def uncertain(*arguments, **options):
        return replace(align(*arguments, **options), failures=["the rigid pose is uncertain"])

    monkeypatch.setattr(module, "align_rigid", uncertain)
    with pytest.warns(manta.AlignmentWarning, match="of section 0 to section 1 may have failed: the rigid pose is uncertain"):
        manta.reconstruct(make_slices([500, 500]), pair_config=fast_config(), bidirectional=bidirectional, verbose=False)


# ---------------------------------------------------------------- automatic settings for partial overlaps
def test_partial_overlap_is_recognised(pair, register, result):
    """The cropped pair gets the settings for partial overlaps by default, and is registered exactly as with "always"."""
    automatic = register()
    choice = automatic.partial_overlap
    assert choice["used"] and choice["overlap"] < 0.6 and choice["agreement_partial"] > choice["agreement_whole"]
    np.testing.assert_array_equal(automatic.transform(), result.transform())
    assert automatic.failures == [] and rms(automatic.transform()[pair.shared[0]], pair.source[pair.shared[0]]) < 120       # 200 um without


def test_complete_sections_keep_their_settings(domain_arguments, fast_config, monkeypatch):
    """Sections that overlap completely are registered as before, without a test."""
    a, b = make_sections([1500, 1500])
    posteriors, frequencies, memberships = domain_arguments([a, b])
    calls, check = [], pairwise_non_rigid._check
    monkeypatch.setattr(pairwise_non_rigid, "_check", lambda *arguments: calls.append(1) or check(*arguments))
    run = lambda **changes: manta.align_non_rigid(a.coords, b.coords, *posteriors, frequencies, memberships, fast_config(**changes), verbose=False)
    automatic = run()
    assert len(calls) == 1 and not automatic.partial_overlap["used"] and automatic.partial_overlap["overlap"] > 0.9
    never = run(partial_overlap="never")
    assert never.partial_overlap is None
    np.testing.assert_array_equal(automatic.transform(), never.transform())


def test_settings_for_partial_overlaps_are_not_used_if_they_hold_the_source_back(fast_config):
    """A part of the target is missing and the rigid pose is 200 um off: more than these settings for partial overlaps allow."""
    a, b = make_sections([3000, 3000])
    keep = b.points[:, 0] > -1100
    arguments = (a.points + [0.0, 200.0], b.points[keep], a.posterior, b.posterior[keep], a.posterior.mean(0), [MERGE, np.eye(6)])
    automatic, partial = (manta.align_non_rigid(*arguments, fast_config(partial_overlap=mode, partial_magnitude_scale=0.002), verbose=False) for mode in ("auto", "always"))
    choice = automatic.partial_overlap
    assert not choice["used"] and choice["overlap"] < 0.9 and choice["agreement_whole"] > choice["agreement_partial"] + 0.02
    shared = a.points[:, 0] > -1100
    assert rms(automatic.transform()[shared], a.points[shared]) < 0.5 * rms(partial.transform()[shared], a.points[shared])


def test_explicit_settings_are_respected(pair, fast_config):
    arguments = (pair.source, pair.target, *pair.posteriors, pair.frequencies, [MERGE, np.eye(6)])
    choose = lambda config, *rest: pairwise_non_rigid._choose_overlap_settings(*arguments, config, None, None, None, None)
    for changes in (dict(overlap_mask=True), dict(rotation_search=True)):
        config, choice = choose(fast_config(**changes))
        assert config == fast_config(partial_overlap="never", **changes) and not choice["used"]
    config, _ = choose(fast_config(partial_overlap="always", magnitude_scale=0.01))
    assert config.overlap_mask and config.magnitude_scale == 0.01               # a smaller value of the user is kept
    config, choice = choose(fast_config(partial_overlap_below=0.1))
    assert not config.overlap_mask and not choice["used"]
    with pytest.raises(ValueError, match="partial_overlap must be"):
        choose(fast_config(partial_overlap="yes"))
    without_domains = manta.align_non_rigid(pair.source, pair.target, config=fast_config(point_max_iter=1), verbose=False)
    assert without_domains.partial_overlap["used"]


# ---------------------------------------------------------------- image stage
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_noise_is_estimated_in_the_overlap(sections_with_island, backend):
    """Tissue far from the other section is not part of the masked likelihood and must not change its noise."""
    alone, with_island = (sections_with_island(island, backend, overlap_mask=True) for island in (False, True))
    assert with_island == pytest.approx(alone, rel=1e-6)
    alone, with_island = (sections_with_island(island, backend, overlap_mask=False) for island in (False, True))
    assert with_island > 1.5 * alone


@pytest.fixture(scope="module")
def sections_with_island():
    def noise(island, backend, overlap_mask):
        a, b = make_sections([1500, 1500])
        source, posterior = a.points, a.posterior
        if island:
            source, posterior = np.r_[source, source + [8000.0, 0.0]], np.r_[posterior, posterior]
        lattice = Lattice.from_bounds(np.array([-2000.0, -2000.0]), np.array([10000.0, 2000.0]), 1000.0)
        coefficients, config = np.zeros((lattice.n_control, 2)), manta.PairwiseConfig(image_max_iter=0, image_outer=2, image_precondition=None)
        channels = _channels(posterior, b.posterior, a.posterior.mean(0))
        _, info = _image._image_stage(source, b.points, *channels, 200.0, lattice, coefficients, sp.eye(lattice.n_control).tocsr(), None,
                                      TARGET_AREA * (1 + island), TARGET_AREA, config, overlap_mask=overlap_mask, backend=backend)
        return info["noise_variance"]
    return noise


# ---------------------------------------------------------------- point stage
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_composition_mismatch(backend):
    """Compares domains where the reference overlaps the target: ignores missing tissue and cell density, but not a shift."""
    a, _ = make_sections([4000, 10])
    points, posterior, target = a.points, a.posterior, a.points[:, 0] > -200
    lattice = Lattice.from_bounds(np.array([-2500.0, -2000.0]), np.array([2500.0, 2000.0]), 1000.0)
    config = manta.PairwiseConfig(image_max_iter=0, image_outer=1, image_precondition=None)

    def mismatch(source, shift=0.0, density=1.0):
        channels = _channels(posterior[source], posterior[target], posterior.mean(0))
        _, info = _image._image_stage(points[source], points[target], *channels, 80.0, lattice, np.zeros((lattice.n_control, 2)),
                                      sp.eye(lattice.n_control).tocsr(), None, density * _occupied_area(points[source]),
                                      _occupied_area(points[target]), config, backend=backend)
        return info["composition_mismatch"](points[source] + [shift, 0.0], points[source])

    everything, partial = np.ones(len(points), bool), points[:, 0] < 400
    shifted = mismatch(partial, shift=100.0)
    assert shifted > 0
    assert mismatch(everything, density=1.3) < 0.05 * shifted                  # same composition, 30 % denser
    assert mismatch(partial) < 0.1 * shifted                                  # the only difference is at the cut
    assert mismatch(partial, shift=5000.0) > 5 * shifted                      # the overlap lost its tissue


@pytest.mark.parametrize("tolerance, accepted", [(-1.0, False), (1e6, True)])
def test_acceptance_of_the_point_stage(pair, fast_config, tolerance, accepted):
    """The field is that of the point stage if its mismatch is within the tolerance, and that of the image stage otherwise."""
    fields = {}
    config = fast_config(partial_overlap="always", point_gate_tolerance=tolerance)
    result = manta.align_non_rigid(pair.source, pair.target, *pair.posteriors, pair.frequencies, [MERGE, np.eye(6)], config, verbose=False,
                                   callback=lambda stage, step, lattice, coefficients: fields.update({stage: lattice.transform(pair.source, coefficients)}))
    assert result.point_accepted == accepted
    np.testing.assert_allclose(result.transform(), fields["point" if accepted else "image"], atol=1e-6)
    assert rms(fields["point"], fields["image"]) > 1


def test_overlap_of_cropped_sections(pair):
    """The cells in the overlap are the shared ones, up to a border of four cell spacings."""
    spacings = [manta.core.graph.median_spacing(points) for points in (pair.source, pair.target)]
    in_source, in_target = _overlap(pair.source, pair.target, *spacings)
    for found, shared, x in ((in_source, pair.shared[0], pair.source[:, 0]), (in_target, pair.shared[1], pair.target[:, 0])):
        assert found[shared].mean() > 0.995
        extra = found & ~shared
        assert (np.abs(np.abs(x[extra]) - 300) <= 4 * max(spacings)).all()
    weights, area = _overlap_mixture(in_source, in_target, 10.0)
    assert weights.sum() == pytest.approx(len(in_source) ** 2 / in_source.sum()) and area == pytest.approx(10 * in_target.mean())
    weights, area = _overlap_mixture(np.ones(5, bool), np.ones(4, bool), 10.0)
    assert (weights == 1).all() and area == 10.0                               # complete sections: the mixture of the whole target


def test_missing_tissue_does_not_make_shared_cells_outliers(pair, result):
    """The source tissue without counterpart does not count, and the support is one for a normal match."""
    shared = pair.shared[1] & (np.abs(pair.target[:, 0]) < 200)
    missing = pair.target[:, 0] > 500
    assert result.outlier_probability[shared].mean() < 0.1 and result.outlier_probability[missing].mean() > 0.9
    assert result.outlier_weight < 0.1                                         # 69 % of the target is missing in the source
    assert result.support[result.source_in_overlap].mean() == pytest.approx(1.0, abs=0.02)
    assert result.support[pair.source[:, 0] < -500].max() < 0.01


# ---------------------------------------------------------------- failure warning
def test_a_sliding_field_is_reported(pair, register, result):
    """Without the settings for partial overlaps, the source of the cropped pair slides over the target."""
    assert result.failures == [] and result.checks["shift"] < 0.05
    with pytest.warns(manta.AlignmentWarning, match="may have failed: the non-rigid step moved the whole source by"):
        failed = register(partial_overlap="never")
    assert rms(failed.transform()[pair.shared[0]], pair.source[pair.shared[0]]) > 200
    assert len(failed.failures) == 2 and failed.checks["agreement_after"] < failed.checks["agreement_before"] - 0.1
    assert failed.checks["overlap_after"] > failed.checks["overlap_before"]


def test_good_registrations_are_not_reported(domain_arguments, fast_config):
    a, b = make_sections([2000, 2000])
    posteriors, frequencies, memberships = domain_arguments([a, b])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = manta.align_non_rigid(a.coords, b.coords, *posteriors, frequencies, memberships, fast_config(), verbose=False)
        assert result.failures == []
        # the start of the registration is the source after the given transform
        turned, transform = a.coords @ rotation(40).T + [3000.0, 0.0], (rotation(-40), -rotation(-40) @ [3000.0, 0.0])
        assert manta.align_non_rigid(turned, b.coords, *posteriors, frequencies, memberships, fast_config(), transform=transform, verbose=False).failures == []


def test_checks_of_known_displacements():
    a, _ = make_sections([3000, 10])
    points, posterior = a.points, a.posterior
    check = lambda moved: _checks._check(points, moved, points, posterior, posterior, 3000.0, (20.0, 20.0))
    checks, messages = check(points)
    assert messages == [] and checks["shift"] == 0 and checks["overlap_after"] == 1
    assert checks["agreement_after"] == checks["agreement_before"] > 0.8
    checks, messages = check(points + [600.0, 0.0])
    assert checks["shift"] == pytest.approx(0.2) and [m.split(" ")[1] for m in messages] == ["non-rigid", "domains"]
    checks, messages = check(points + [9000.0, 0.0])
    assert checks["overlap_after"] == 0 and np.isnan(checks["agreement_after"]) and "hardly overlap" in messages[-1]


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_stacks_name_the_failed_pair(pair, fast_config, n_jobs):
    """Pairs that are registered in worker processes are reported too."""
    config = fast_config(min_bin_points=10_000, pose_search=False, partial_overlap="never")     # no rigid step: the sections are in place
    with pytest.warns(manta.AlignmentWarning) as record:
        forward, _ = manta.reconstruction.reconcile.align_bidirectional([pair.source, pair.target], list(pair.embeddings), list(pair.posteriors),
                                                                        pair.frequencies, [MERGE, np.eye(6)], 0, config, "numpy", n_jobs, verbose=False)
    messages = [str(warning.message) for warning in record if warning.category is manta.AlignmentWarning]
    assert len(messages) == 2 and "of section 0 to section 1" in messages[0] and "of section 1 to section 0" in messages[1]
    assert forward[0, 1].failures
