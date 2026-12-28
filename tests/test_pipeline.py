"""Automated alignment: input recognition, rules, checks, verdict and the equivalence with the functions it calls."""
import json
import time
import warnings
from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from conftest import make_slices, rotation, wave

import manta
from manta import pipeline as mp
from manta.pipeline._inputs import expression_scale, position_key, read_sections
from manta.pipeline._usage import UsageMonitor, usage_curves
from manta.registration._checks import _check

FAST = dict(pairwise=dict(max_control_points=150, point_max_iter=6, image_max_iter=30, image_outer=2, ransac_iter=300, deformation_scale=0.01),
            representation=dict(nmf_solver="sklearn"))
SHIFT, ANGLE = np.array([5000.0, -800.0]), 35.0


def as_anndata(section, key="X_spatial_coords", processed="log", raw=True, genes=None):
    """Section as published data sets hold it: processed values in X, counts in raw, positions under a key of their own."""
    counts = section.X.toarray()
    names = [f"gene{i}" for i in range(counts.shape[1])] if genes is None else genes
    adata = ad.AnnData(sp.csr_matrix(counts), var=pd.DataFrame(index=names),
                       obs=pd.DataFrame(index=[f"{section.name}-{i}" for i in range(len(counts))]))
    if raw:
        adata.raw = adata.copy()
    if processed == "log":
        adata.X = sp.csr_matrix(np.log1p(1000 * counts / np.maximum(counts.sum(1, keepdims=True), 1)))
    adata.obsm[key], adata.obsm["X_umap"] = section.coords.copy(), np.zeros((len(counts), 2))
    return adata


@pytest.fixture(scope="module")
def slices():
    """A source that is turned and far away, and a deformed target; the undisturbed source positions."""
    source, target = make_slices([2500, 2600])
    truth = source.coords + wave(source.coords)
    source.coords = source.coords @ rotation(ANGLE).T + SHIFT
    return source, target, truth


@pytest.fixture(scope="module")
def run(slices):
    return mp.align(as_anndata(slices[0]), as_anndata(slices[1]), names=("a", "b"), verbose=False, **FAST)


# ---------------------------------------------------------------- the whole alignment
def test_known_positions_are_recovered(run, slices):
    """The true position of a source cell follows from the deformation of the target."""
    error = np.linalg.norm(run.aligned - slices[2], axis=1)
    assert np.median(error) < 25                                                        # a third of the cell spacing; the target was deformed by up to 57
    assert run.verdict == "passed" and run.reasons == []


def test_result_equals_the_single_calls(run, slices):
    """The pipeline adds no computation of its own to the result: the same settings give the same positions, bit by bit."""
    source, target = (manta.Slice(section.coords.copy(), section.X) for section in slices[:2])
    manta.center([source, target], verbose=False)
    _, embeddings = manta.fit_joint_representation([source, target], **FAST["representation"], verbose=False)
    domains = manta.DomainModel().fit([source, target], embeddings, verbose=False)
    config = run.state["pairwise"].config()
    rigid = manta.align_rigid(source.coords, target.coords, *[np.concatenate(e, 1) for e in embeddings], config, verbose=False)
    result = manta.align_non_rigid(rigid.source_transformed, target.coords, domains.posteriors(0), domains.posteriors(1), domains.prior(),
                                   [domains.membership(level) for level in domains.levels], config, verbose=False)
    np.testing.assert_array_equal(run.nonrigid.transform(), result.transform())
    np.testing.assert_array_equal(run.aligned, result.transform() + slices[1].coords.mean(0))


def test_positions_keep_their_frames_and_inputs_do_not_change(run, slices):
    source, target = as_anndata(slices[0]), as_anndata(slices[1])
    before = source.obsm["X_spatial_coords"].copy(), source.X.copy()
    again = mp.align(source, target, verbose=False, **FAST)
    np.testing.assert_array_equal(source.obsm["X_spatial_coords"], before[0])
    assert (source.X != before[1]).nnz == 0
    np.testing.assert_allclose(again.transform(before[0]), again.aligned, atol=1e-6)
    np.testing.assert_array_equal(again.aligned, run.aligned)
    direct = slices[0].coords.copy()
    mp.align(slices[0], slices[1], verbose=False, **FAST)
    np.testing.assert_array_equal(slices[0].coords, direct)


def test_every_setting_is_recorded(run):
    recorded = {decision.setting: decision for decision in run.decisions}
    for config in (manta.RepresentationConfig, manta.DomainConfig, manta.PairwiseConfig):
        assert {f"{config.__name__}.{name}" for name in manta.config.config_to_dict(config())} <= set(recorded)
    assert recorded["PairwiseConfig.deformation_scale"].origin == "user"
    assert recorded["PairwiseConfig.magnitude_scale"].origin == "default"
    assert recorded["expression"].value == "raw.X" and recorded["expression"].origin == "inferred"
    assert all(decision.reason for decision in run.decisions)


def test_input_pose_is_kept_if_the_rigid_alignment_is_worse(run, monkeypatch):
    """Sections that share a frame already: a wrong result of the rigid step must not replace the pose of the input."""
    sections = [manta.Slice(run.rigid.source_transformed.copy(), run.source.X), run.target]
    turned = rotation(120)
    wrong = replace(run.rigid, rotation=turned, translation=np.zeros(2), source_transformed=sections[0].coords @ turned.T)
    monkeypatch.setattr(manta.pipeline.steps, "align_rigid", lambda *args, **kwargs: wrong)
    offsets = np.array([[30.0, -20.0], [0.0, 0.0]])                                     # the input lies 36 um beside the centred sections
    state, record = dict(sections=sections, offsets=offsets, embeddings=run.state["embeddings"]), mp.StepRecord("rigid", "")
    mp.AlignRigid(FAST["pairwise"]).run(state, record, verbose=False)
    assert state["poses"]["kept_input"]
    np.testing.assert_allclose(state["rigid"].source_transformed, sections[0].coords + offsets[0])
    assert next(decision for decision in record.decisions if decision.setting == "pose").origin == "inferred"


# ---------------------------------------------------------------- rules
@pytest.mark.parametrize("scores, chosen, n_fits, status", [
    ({0.01: 1.924, 0.02: 1.906, 0.04: 1.851}, 0.01, 1, "passed"),                       # slices 75 and 76
    ({0.01: 2.990, 0.02: 9.1459, 0.04: 9.1459001}, 0.02, 2, "passed"),                  # slice 75 warped by 400 um: only the first one ended far off
    ({0.01: 1.390, 0.02: 4.312, 0.04: 8.997}, 0.04, 1, "review")])                      # slice 75 warped by 500 um: only the last one did not
def test_stiffest_field_that_explains_held_out_cells_is_used(run, monkeypatch, scores, chosen, n_fits, status):
    """
    Scores measured on real sections, after a fit with the default that looks too stiff. The registration takes the best score; a tie is
    resolved in favour of the stiffer field with a new fit.
    """
    configs = []

    def register(*args, **kwargs):
        configs.append(args[6])
        if len(configs) == 1:
            return replace(run.nonrigid, checks=run.nonrigid.checks | dict(flexibility=12.7))
        selection = dict(parameter="deformation_scale", scores=scores,
                         chosen=max(scores, key=scores.get)) if configs[-1].auto_deformation_scale else None
        return replace(run.nonrigid, selection=selection)

    monkeypatch.setattr(manta.pipeline.steps, "align_non_rigid", register)
    given = {name: value for name, value in FAST["pairwise"].items() if name != "deformation_scale"}
    state = {key: run.state[key] for key in ("sections", "domains", "rigid")} | dict(pairwise=mp.Settings(manta.PairwiseConfig, given))
    record = mp.StepRecord("nonrigid", "")
    mp.AlignNonRigid().run(state, record, verbose=False)
    assert configs[0].auto_deformation_scale is None and configs[0].deformation_scale == 0.01
    assert configs[1].auto_deformation_scale == (0.01, 0.02, 0.04) and len(configs) == 1 + n_fits
    if n_fits == 2:
        assert configs[2].auto_deformation_scale is None and configs[2].deformation_scale == chosen
    assert state["nonrigid"].selection["chosen"] == chosen == state["pairwise"]["deformation_scale"]
    assert next(check.status for check in record.checks if check.name == "Flexibility") == status
    assert [option.label for stage in record.stages if stage.title == "Flexibility" for option in stage.options if option.taken] == [f"{chosen:g}"]


@pytest.mark.parametrize("flexibility, given, compared, checked", [
    (4.4, {}, False, True), (8.0, {}, False, True),                                     # slices 75 and 76; the limit itself
    (8.1, {}, True, True), (float("nan"), {}, True, True),                              # nothing learned: the default cannot be trusted
    (12.7, dict(deformation_scale=0.01), False, False)])                                # a value of the caller is not questioned
def test_fields_are_compared_only_if_the_default_looks_too_stiff(run, monkeypatch, flexibility, given, compared, checked):
    configs = []

    def register(*args, **kwargs):
        configs.append(args[6])
        selection = dict(parameter="deformation_scale", scores={0.01: 2.0, 0.02: 1.9, 0.04: 1.8}, chosen=0.01) if args[6].auto_deformation_scale else None
        return replace(run.nonrigid, selection=selection, checks=run.nonrigid.checks | dict(flexibility=flexibility))

    monkeypatch.setattr(manta.pipeline.steps, "align_non_rigid", register)
    state = {key: run.state[key] for key in ("sections", "domains", "rigid")} | dict(pairwise=mp.Settings(manta.PairwiseConfig, given))
    record = mp.StepRecord("nonrigid", "")
    mp.AlignNonRigid().run(state, record, verbose=False)
    assert [config.auto_deformation_scale for config in configs] == ([None, (0.01, 0.02, 0.04)] if compared else [None])
    assert [check.status for check in record.checks if check.name == "Flexibility"] == ["passed"] * checked
    assert ("Flexibility" in [stage.title for stage in record.stages]) == compared
    decisions = {decision.setting.split(".")[-1]: decision for decision in record.decisions}
    assert decisions["auto_deformation_scale"].origin == ("inferred" if compared else "default")
    if checked and not compared:
        assert f"{flexibility:.1f} times" in decisions["deformation_scale"].reason


def test_small_sections_get_fewer_domains_and_larger_bins():
    source, target = make_slices([400, 420])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", manta.AlignmentWarning)
        run = mp.align(source, target, verbose=False, **FAST)
    recorded = {decision.setting: decision for decision in run.decisions}
    assert recorded["DomainConfig.n_domains"].value == 8 and recorded["DomainConfig.n_domains"].origin == "inferred"
    scales = recorded["PairwiseConfig.scales"].value
    assert scales is not None and min(scales) > np.ptp(source.coords, axis=0).max() / 16


def test_settings_of_the_caller_win():
    settings = mp.Settings(manta.PairwiseConfig, dict(scales=(500.0,)))
    assert settings.infer("scales", (1.0,), "a rule") == (500.0,)
    assert settings.infer("ransac_iter", 10, "a rule") == 10
    origins = {decision.setting.split(".")[1]: decision.origin for decision in settings.decisions()}
    assert origins["scales"] == "user" and origins["ransac_iter"] == "inferred" and origins["seed"] == "default"
    assert settings.config() == manta.PairwiseConfig(scales=(500.0,), ransac_iter=10)
    with pytest.raises(TypeError, match="unknown settings of PairwiseConfig"):
        mp.AlignmentPipeline(pairwise=dict(scale=1.0))
    with pytest.raises(TypeError, match="dictionary"):
        mp.AlignmentPipeline(pairwise=manta.PairwiseConfig())


# ---------------------------------------------------------------- recognition of the input
def test_expression_scales_are_told_apart():
    counts = make_slices([300])[0].X.toarray()
    normalised = counts / counts.sum(1, keepdims=True) * 1000
    assert expression_scale(sp.csr_matrix(counts)) == "counts"
    assert expression_scale(np.log1p(normalised)) == "log"
    assert expression_scale(np.log1p(normalised)[:, :10]) == "log-like"                 # genes removed after the normalisation
    assert expression_scale(normalised) == "linear"
    assert expression_scale(np.log1p(normalised) - 1) == "signed"
    with pytest.raises(ValueError, match="not finite"):
        expression_scale(np.full((3, 3), np.nan))


def test_normalised_values_are_not_normalised_again(slices):
    read = read_sections([as_anndata(section, raw=False) for section in slices[:2]], ("a", "b"))
    assert (read.location, read.scale) == ("X", "log")
    record, state = mp.StepRecord("represent", ""), dict(sections=read.sections, expression=read)
    step = mp.Represent(FAST["representation"])
    step.run(state, record, verbose=False)
    assert state["representation"].normalized_input is True
    assert [check.status for check in record.checks if check.name == "Expression scale"] == ["passed"]


def test_uncertain_expression_asks_for_a_review_unless_it_is_set_by_hand(slices):
    """Log-transformed values whose cells no longer have equal sums cannot be recognised for certain."""
    sections = [manta.Slice(section.coords, np.log1p(section.X.toarray() / section.X.sum(1) * 1000)[:, :12], name=name) for section,
                name in zip(slices[:2], "ab")]
    read = read_sections(sections, ("a", "b"))
    assert read.scale == "log-like"
    for given, status, normalised in (({}, "review", True), (dict(normalized_input=False), "passed", False)):
        record, state = mp.StepRecord("represent", ""), dict(sections=read.sections, expression=read)
        mp.Represent(FAST["representation"] | given).run(state, record, verbose=False)
        assert [check.status for check in record.checks if check.name == "Expression scale"] == [status]
        assert state["representation"].normalized_input is normalised


def test_genes_are_matched_by_name(slices):
    first, second = as_anndata(slices[0]), as_anndata(slices[1])
    order = np.random.default_rng(0).permutation(second.n_vars)[:20]
    shuffled = ad.AnnData(second.raw.X[:, order], var=second.var.iloc[order], obs=second.obs, obsm=dict(spatial=slices[1].coords))
    plain = ad.AnnData(first.raw.X, var=first.var, obs=first.obs, obsm=dict(spatial=slices[0].coords))
    read = read_sections([plain, shuffled], ("a", "b"))
    kept = np.sort(order)
    assert read.n_shared == 20 and read.reordered
    np.testing.assert_array_equal(read.sections[0].X.toarray(), slices[0].X.toarray()[:, kept])
    np.testing.assert_array_equal(read.sections[1].X.toarray(), slices[1].X.toarray()[:, kept])


def test_unclear_input_is_rejected(slices):
    adata = as_anndata(slices[0])
    assert position_key(adata, None) == "X_spatial_coords"
    adata.obsm["spatial_px"] = adata.obsm["X_spatial_coords"]
    with pytest.raises(ValueError, match="pass spatial_key"):
        position_key(adata, None)
    with pytest.raises(ValueError, match="processed differently"):
        read_sections([as_anndata(slices[0], raw=False), as_anndata(slices[1], processed="", raw=False)], ("a", "b"))
    broken = manta.Slice(slices[0].coords.copy(), slices[0].X)
    broken.coords[:7] = np.nan
    with pytest.raises(ValueError, match="7 cells of a have no position"):
        read_sections([broken, slices[1]], ("a", "b"))
    with pytest.raises(ValueError, match="different numbers of genes"):
        read_sections([slices[0], manta.Slice(slices[1].coords, slices[1].X[:, :10])], ("a", "b"))


# ---------------------------------------------------------------- checks and verdict
@pytest.mark.parametrize("changes, failed",
                         [({}, []), (dict(shift=0.2), ["No sliding"]), (dict(agreement_after=0.2), ["Domain agreement"]),
                          (dict(overlap_after=0.01), ["Overlap"])])
def test_checks_agree_with_those_of_the_registration(run, changes, failed):
    """The pipeline judges the measurements with the limits of the registration, which has its own messages."""
    result = replace(run.nonrigid, checks=run.nonrigid.checks | changes)
    record = mp.StepRecord("nonrigid", "")
    mp.AlignNonRigid._check(record, result, None)
    assert [check.name for check in record.checks if check.status == "failed"] == failed


def test_registration_messages_become_failures(run):
    """A source that slides over the target is reported by both."""
    result = run.nonrigid
    ones = np.ones((len(result.source_coords), 1)), np.ones((len(result.target_coords), 1))
    checks, messages = _check(result.source_coords, result.transform() + [400.0, 0.0], result.target_coords, *ones, 3000.0, (50.0, 50.0))
    record = mp.StepRecord("nonrigid", "")
    mp.AlignNonRigid._check(record, replace(result, checks=checks), None)
    assert len(messages) == 1 == sum(check.status == "failed" for check in record.checks)


def test_verdict_is_that_of_the_worst_check():
    def verdict(*statuses):
        record = mp.StepRecord("a", "", checks=[mp.Check(str(i), status, f"message {i}") for i, status in enumerate(statuses)])
        run = mp.PipelineRun([], {}, [record])
        return run.verdict, run.reasons

    assert verdict("passed", "info") == ("passed", [])
    assert verdict("passed", "review") == ("review", ["message 1"])
    assert verdict("review", "failed", "passed") == ("failed", ["message 1", "message 0"])


def test_ambiguous_pose_asks_for_a_review(run, monkeypatch):
    poses = [dict(angle=0.0, score=1.0, overlap=0.9, origin="passes"), dict(angle=90.0, score=0.9, overlap=0.9, origin="search")]
    step = mp.AlignRigid(FAST["pairwise"])
    state = {key: run.state[key] for key in ("sections", "offsets", "embeddings")}
    monkeypatch.setattr(manta.pipeline.steps, "align_rigid", lambda *args, **kwargs: replace(run.rigid, search=dict(poses=poses, margin=0.1)))
    record = mp.StepRecord("rigid", "")
    step.run(state, record, verbose=False)
    assert [check.name for check in record.checks if check.status == "review"] == ["Pose is unambiguous"]


# ---------------------------------------------------------------- other pipelines
def test_first_steps_work_on_a_whole_stack():
    """The preparation is shared by pipelines for more than two sections, together with steps of their own."""
    class CountCells(mp.Step):
        name, title, requires, provides = "count", "Count cells", ("domains",), ("n_cells",)

        def run(self, state, record, verbose=True):
            state["n_cells"] = sum(section.n_cells for section in state["sections"])

    pipeline = mp.Pipeline([mp.InspectInput(), mp.CenterSections(), mp.Represent(FAST["representation"]), mp.FindDomains(), CountCells()],
                           inputs=("inputs", "names"))
    state = dict(inputs=make_slices([800, 900, 1000]), names=["a", "b", "c"])
    records = pipeline.execute(state, verbose=False)
    assert state["n_cells"] == 2700 and len(state["domains"].posteriors_) == 3
    assert mp.PipelineRun(pipeline.steps, state, records).verdict == "passed"


def test_steps_in_a_wrong_order_are_rejected():
    with pytest.raises(ValueError, match=r"'domains' requires \['sections', 'embeddings'\]"):
        mp.Pipeline([mp.FindDomains()])
    with pytest.raises(ValueError, match="own name"):
        mp.Pipeline([mp.InspectInput(), mp.InspectInput()], inputs=("inputs", "names"))


# ---------------------------------------------------------------- run time and use of the computer
def spin(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_usage_is_measured_per_lap():
    with UsageMonitor(interval=0.02) as monitor:
        spin(0.5)
        busy = monitor.lap()
        time.sleep(0.5)
        idle = monitor.lap()
        block = np.ones(40_000_000)                                                      # 0.32 GB
        time.sleep(0.1)
        held = monitor.lap()
    load = [np.average(lap.cpu, weights=np.diff(np.r_[0.0, lap.seconds])) for lap in (busy, idle)]
    assert 0.7 < load[0] < 1.3 and load[1] < 0.2                                         # one core, then none
    assert abs(busy.seconds[-1] - 0.5) < 0.1 and len(busy.seconds) > 5 and busy.cores >= 1
    if held.memory is not None:
        assert abs(held.memory[-1] - idle.memory[-1] - block.nbytes / 1e9) < 0.05


def test_usage_stays_short_and_survives_a_failed_reading():
    def broken():
        raise OSError

    monitor = UsageMonitor(limit=40)
    monitor._memory, monitor._gpu = broken, None
    monitor._begin()
    for _ in range(500):
        monitor._read()
    lap = monitor.lap()
    assert len(lap.seconds) <= 41 and np.all(np.diff(lap.seconds) > 0) and lap.gpu is None and np.isnan(lap.memory).all()


def test_usage_curves_keep_the_totals():
    """The same time axis for all steps: averages of loads keep the area, memory keeps its peak."""
    def record(seconds, cpu, memory):
        ends = np.cumsum(seconds)
        return mp.StepRecord("a", "A", seconds=float(ends[-1]), usage=mp.Usage(ends, np.array(cpu, float), np.array(memory, float), None, None, 4))

    records = [record([0.5, 0.25, 1.25], [1, 3, 0], [1, 5, 2]), record([1.0, 0.7], [2, 4], [3, 1])]
    curves = usage_curves(records, bins=4)
    assert curves["interval"] * 4 == pytest.approx(3.7) and len(curves["cpu"]) == 4 and curves["gpu"] is None and curves["cores"] == 4
    assert sum(curves["cpu"]) * curves["interval"] == pytest.approx(0.5 + 0.75 + 2 + 2.8, abs=0.01)
    assert max(curves["memory"]) == 5
    assert usage_curves([mp.StepRecord("a", "A")]) is None


def test_run_time_of_the_non_rigid_step_is_split_into_parts(slices, monkeypatch):
    monkeypatch.setattr(manta.pipeline.steps, "_LARGEST_FLEXIBILITY", 0.0)               # every fit looks too stiff
    given = FAST | dict(pairwise={key: value for key, value in FAST["pairwise"].items() if key != "deformation_scale"} | dict(point_max_iter=3, image_max_iter=10))
    record = mp.align(*slices[:2], verbose=False, **given).records[-1]
    parts = dict(record.parts)
    assert list(parts) == ["Overlap test", "Flexibility test", "Image stage", "Point stage", "Uncertainty", "Checks"]
    assert min(parts.values()) >= 0 and sum(parts.values()) == pytest.approx(record.seconds, rel=0.02, abs=0.02)
    assert parts["Flexibility test"] > parts["Image stage"] > 0 and parts["Point stage"] > 0      # four fits against a part of one
    assert record.usage.seconds[-1] == pytest.approx(record.seconds, abs=0.1)


# ---------------------------------------------------------------- provenance
def test_fingerprints_follow_the_content():
    rng = np.random.default_rng(0)
    dense = rng.poisson(0.5, (30, 8)).astype(float)
    shuffled = sp.csr_matrix(dense)
    for row in range(30):                                                                # the same matrix with its entries stored in another order
        part = slice(shuffled.indptr[row], shuffled.indptr[row + 1])
        shuffled.indices[part], shuffled.data[part] = shuffled.indices[part][::-1].copy(), shuffled.data[part][::-1].copy()
    shuffled.has_sorted_indices = False
    assert mp.fingerprint(sp.csc_matrix(dense)) == mp.fingerprint(shuffled) == mp.fingerprint(sp.csr_matrix(dense))
    assert mp.fingerprint(np.asfortranarray(dense)) == mp.fingerprint(dense) != mp.fingerprint(dense.T)
    assert mp.fingerprint(dict(a=1, b=[2.0, "x"])) == mp.fingerprint(dict(b=[2.0, "x"], a=1)) != mp.fingerprint(dict(a=1, b=[2.0, "y"]))
    assert len({mp.fingerprint(value) for value in (["ab", "c"], ["a", "bc"], ["abc"], "abc", [["ab"], "c"], 1, 1.0, True, None)}) == 9
    assert mp.fingerprint(dict(score=1.0, seconds=3.2)) == mp.fingerprint(dict(score=1.0, seconds=4.1))      # run times are not content
    changed = dense.copy()
    changed[3, 3] += 1e-12
    assert mp.fingerprint(changed) != mp.fingerprint(dense)
    itself = []
    itself.append(itself)
    with pytest.raises(TypeError):
        mp.fingerprint(itself)


def test_provenance_leads_from_the_result_to_the_inputs(run, slices):
    document = run.provenance()
    json.dumps(document, allow_nan=False)
    made = {link["prov:entity"]: link["prov:activity"] for link in document["wasGeneratedBy"].values()}
    read = {}
    for link in document["used"].values():
        read.setdefault(link["prov:activity"], []).append(link["prov:entity"])
    origins = [link["prov:usedEntity"] for link in document["wasDerivedFrom"].values()]
    seen, waiting = set(), list(origins)
    while waiting:
        entity = waiting.pop()
        if entity not in seen:
            seen.add(entity)
            waiting += read.get(made.get(entity), [])
    given = {entity for entity in seen if entity not in made}
    assert {document["entity"][entity]["manta:fingerprint"] for entity in given} == {f"sha256:{mp.fingerprint(as_anndata(section))}" for section in slices[:2]}
    result = next(iter(document["wasDerivedFrom"].values()))["prov:generatedEntity"]
    assert document["entity"][result]["manta:fingerprint"] == f"sha256:{mp.fingerprint(run.aligned)}"
    assert set(made) | given | {result} == set(document["entity"])
    settings = [key for activity in document["activity"].values() for key in activity if key.startswith("manta:setting.")]
    assert len(settings) == len({(record.name, decision.setting) for record in run.records for decision in record.decisions})


def test_equal_runs_have_equal_provenance(run, slices):
    again = mp.align(*(as_anndata(section) for section in slices[:2]), names=("a", "b"), verbose=False, **FAST)
    assert set(again.provenance()["entity"]) == set(run.provenance()["entity"])
    assert not set(again.provenance()["activity"]) & set(run.provenance()["activity"])    # but the steps ran at another time


def test_provenance_notes_what_steps_really_do():
    """Entries that a step reads without declaring them and changes in place are found; data that cannot be read ends nothing."""
    class Undeclared(mp.Step):
        name, title, provides, labels = "undeclared", "Undeclared", ("total", "strange"), {"numbers": "Numbers, doubled"}

        def run(self, state, record, verbose=True):
            state["numbers"] *= 2
            state["total"] = state["numbers"].sum()
            state["strange"] = (value for value in range(3))

    class Reader(mp.Step):
        name, title = "reader", "Reader"

        def run(self, state, record, verbose=True):
            assert state["total"] == 6 and "unused" in state

    first, second = mp.Pipeline([Undeclared(), Reader()], inputs=("numbers", "unused")).execute(dict(numbers=np.arange(3.0), unused=np.ones(2)), verbose=False)
    assert [entity.entry for entity in first.used] == ["numbers"]
    assert [(entity.entry, entity.label, entity.fingerprint is None) for entity in first.made] == [
        ("numbers", "Numbers, doubled", False), ("total", "Total", False), ("strange", "Strange", True)]
    assert first.used[0].fingerprint != first.made[0].fingerprint
    assert [entity.entry for entity in second.used] == ["total"] and not second.made
