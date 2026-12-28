"""
Steps of the alignment. The first four work on any number of sections; the last two align the first section onto the second.

Entries of the state
    inputs       AnnData objects or slices as given            names        names of the sections
    sections     the sections as slices (copies)               expression   how the expression was processed
    offsets      what :class:`Center` subtracted               embeddings   (pca, nmf) of every section
    domains      fitted DomainModel                            pairwise     Settings of PairwiseConfig
    rigid        RigidAlignment                                passes       its passes with all matches
    nonrigid     NonRigidAlignment                             snapshots    its field after every update
"""
from __future__ import annotations

import time
from dataclasses import fields, replace
from typing import Any, Mapping

import numpy as np

from .. import plotting as mp
from ..backend import get_backend
from ..config import DomainConfig, PairwiseConfig, RepresentationConfig, config_to_dict
from ..core.graph import median_spacing
from ..domains import DomainModel
from ..preprocessing import center, fit_joint_representation
from ..registration import align_non_rigid, align_rigid
from ..registration._checks import _LARGEST_FLEXIBILITY, _LARGEST_LOSS, _LARGEST_SHIFT, _SMALLEST_MARGIN, _SMALLEST_OVERLAP, _without_warnings
from ..registration._common import _thin
from ..registration._search import _PIXELS, _pose_score, _reduce
from ..registration.pairwise_rigid import (
    _FEWEST_CELLS,
    _SEARCH_CELLS,
    _apply_transform,
    _bin_indices,
    _bin_sizes,
    _local_means,
)
from ._base import Check, Decision, Exhibit, Option, Settings, Stage, Step, StepRecord, Table
from ._inputs import SCALES, read_sections

__all__ = ["InspectInput", "CenterSections", "Represent", "FindDomains", "AlignRigid", "AlignNonRigid"]

_CENTRED = 0.01                         # centroids closer to the origin than this fraction of the extent count as centred
_CELLS_PER_DOMAIN = 50                  # of the smallest section
_FILLED_BINS = 0.5                      # smallest share of the cells that lie in bins with enough cells for the matching
_FEW_SHARED_GENES = 0.5                 # share of the genes of the smaller panel below which the match is questionable

# Values of ``deformation_scale`` that are compared on held-out cells. A stiffer field replaces a more flexible one if its
# score is lower by at most the tolerance (log-likelihood per held-out cell). For slices 75 and 76 of the mouse brain the
# default lost 0 and the next value 0.02. For slice 75 warped by 400 and 500 um the default, which ended 57 and 170 um off,
# lost 6.2 and 7.6, and the value chosen here ended 0.2 um off.
_DEFORMATION_SCALES = (0.01, 0.02, 0.04)
_SCORE_TOLERANCE = 0.1

_RIGID_FIELDS = tuple(f.name for f in fields(PairwiseConfig))[:[f.name for f in fields(PairwiseConfig)].index("pose_candidates") + 1] + ("seed",)


def _n(count: float) -> str:
    """Whole number with thousands separators."""
    return f"{int(round(count)):,}"


def _length(value: float) -> str:
    """Length in µm with three significant digits."""
    return f"{value:,.0f} µm" if abs(value) >= 100 else f"{value:.3g} µm"


def _angle(degrees: float, digits: int = 1) -> str:
    """Angle in degrees with a typographic minus sign."""
    return f"{degrees:.{digits}f}°".replace("-", "−")


def _and(parts) -> str:
    """Parts of a sentence, joined."""
    parts = [str(part) for part in parts]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _extent(coords: np.ndarray) -> float:
    """Larger side of the bounding box."""
    return float(np.ptp(coords, axis=0).max())


class InspectInput(Step):
    """
    Read the sections: find the positions and the expression, recognise how the expression was processed and match the genes.

    Parameters
    ----------
    spatial_key, layer : str, optional
        Where AnnData objects hold the positions and the expression (default: recognised).
    """

    name, title = "inspect", "Inspect input"
    explanation = "Finds the cell positions and the expression, recognises how the expression was processed, and matches the genes of the sections."
    requires, provides = ("inputs", "names"), ("sections", "expression")
    labels = {"sections": "read", "expression": "Kind of expression"}

    def __init__(self, spatial_key: str | None = None, layer: str | None = None):
        self.spatial_key, self.layer = spatial_key, layer

    def run(self, state, record, verbose=True):
        read = read_sections(state["inputs"], state["names"], self.spatial_key, self.layer)
        sections = state["sections"] = read.sections
        state["expression"] = replace(read, sections=[])
        small = [section.name for section in sections if section.n_cells < _FEWEST_CELLS]
        if small:
            raise ValueError(f"{_and(small)} has fewer than {_FEWEST_CELLS} cells, too few to align")

        record.outcome = f"{_and(_n(section.n_cells) for section in sections)} cells, {_n(read.n_shared)} shared genes"
        for section, key in zip(sections, read.position_keys):
            if key != "Slice.coords":
                given = self.spatial_key is not None
                record.decisions.append(Decision(f"positions of {section.name}", key, "spatial", "user" if given else "default" if key == "spatial"
                                                 else "inferred",
                                                 "set by the caller" if given else "the entry of obsm that holds positions"))
        given = self.layer is not None
        record.decisions.append(Decision(
            "expression", read.location, "X", "user" if given else "default" if read.location == "X" else "inferred",
            "set by the caller" if given else "holds raw counts, which MANTA expects" if read.scale == "counts"
            else f"holds values that are {SCALES[read.scale]}"))

        spacings = [median_spacing(section.coords) for section in sections]
        empty = [int((np.asarray(section.X.sum(1)).ravel() == 0).sum()) for section in sections]
        record.tables.append(Table("Sections", ["", *(section.name for section in sections)], [
            ["cells", *(_n(section.n_cells) for section in sections)],
            ["cells without expression", *(_n(count) for count in empty)],
            ["genes", *(_n(count) for count in read.n_genes)],
            ["extent (larger side)", *(_length(_extent(section.coords)) for section in sections)],
            ["cell spacing (median)", *(_length(spacing) for spacing in spacings)]],
            "All lengths of MANTA's settings are relative to the extent or to the cell spacing, so the unit of the positions does not "
            "change the alignment. The labels assume µm."))
        share = read.n_shared / min(read.n_genes)
        if read.named:
            record.checks.append(Check(
                "Shared genes", "passed" if share >= _FEW_SHARED_GENES else "review",
                f"the sections share {_n(read.n_shared)} genes, {100 * share:.0f} % of the smaller panel"
                + (" (matched by name)" if read.reordered else ""), f"{100 * share:.0f} %", f"at least {100 * _FEW_SHARED_GENES:.0f} %",
                "Only genes measured in all sections are used. A small share often means that the gene names follow different conventions."))
        else:
            record.checks.append(Check("Shared genes", "info",
                                       f"the sections have {_n(read.n_shared)} genes; without gene names their order could not be checked",
                                       _n(read.n_shared), explanation="Slices hold no gene names. The genes must be the same and in the same order."))


class CenterSections(Step):
    """Move the centroid of every section to the origin, unless all of them are there already."""

    name, title = "center", "Centre"
    explanation = "Moves the centroid of every section to the origin. The aligned positions are moved back into the frame of the target at the end."
    requires, provides = ("sections",), ("offsets",)
    labels = {"sections": "centred", "offsets": "Centroids"}

    def run(self, state, record, verbose=True):
        sections = state["sections"]
        centroids = np.array([section.coords.mean(0) for section in sections])
        extent = max(_extent(section.coords) for section in sections)
        farthest = float(np.linalg.norm(centroids, axis=1).max())
        needed = farthest > _CENTRED * extent
        state["offsets"] = centroids if needed else np.zeros_like(centroids)
        if needed:
            center(sections, verbose=False)
        reason = (f"a centroid lies {_length(farthest)} from the origin, {farthest / extent:.2g} times the extent" if needed
                  else f"all centroids lie within {100 * _CENTRED:g} % of the extent of the origin")
        record.outcome = f"moved by {_and(_length(np.linalg.norm(offset)) for offset in state['offsets'])}" if needed else "already centred, nothing to do"
        record.decisions.append(Decision("centre the sections", needed, True, "default" if needed else "inferred", reason))
        record.tables.append(Table("Centroids before the step", ["", "x", "y"],
                                   [[section.name, *(f"{value:,.1f}" for value in centroid)] for section, centroid in zip(sections, centroids)]))


class Represent(Step):
    """
    Fit the joint PCA and NMF representation of all sections.

    Parameters
    ----------
    given : mapping, optional
        Fields of :class:`manta.RepresentationConfig` set by the caller.
    """

    name, title = "represent", "Joint representation"
    explanation = "Summarises the expression of every cell by a few numbers that are comparable between the sections. Both alignment steps build on them."
    requires, provides = ("sections", "expression"), ("representation", "embeddings")
    labels = {"representation": "PCA and NMF", "embeddings": "Embedded cells"}

    def __init__(self, given: Mapping[str, Any] | None = None):
        self.given = Settings(RepresentationConfig, given).given

    def run(self, state, record, verbose=True):
        read, settings = state["expression"], Settings(RepresentationConfig, self.given)
        settings.infer("normalized_input", read.scale in ("log", "log-like", "signed"),
                       f"the expression is {SCALES[read.scale]}, so MANTA " + ("must not normalise it again"
                                                                               if read.scale in ("log", "log-like", "signed") else "normalises it"))
        settings.infer("n_nmf", min(settings.defaults["n_nmf"], read.n_shared), "at most one factor per gene")
        config = settings.config()
        state["representation"], state["embeddings"] = fit_joint_representation(state["sections"], **config_to_dict(config), verbose=False)
        given, certain = "normalized_input" in settings.given, read.scale in ("counts", "log", "linear")
        record.checks.append(Check(
            "Expression scale", "passed" if certain or given else "review", f"the expression in {read.location} is {SCALES[read.scale]}"
            + ("; whether it is normalised was set by the caller" if given else "" if certain
               else "; if this is wrong, pass layer or representation=dict(normalized_input=...)"),
            SCALES[read.scale], "recognised or set",
            "Expression that is log-transformed twice still runs, but blurs the differences that the rigid step matches."))
        n_pcs, n_nmf = (embedding.shape[1] for embedding in state["embeddings"][0])
        record.outcome = f"{n_pcs} principal components and {n_nmf} factors per cell"
        record.decisions += settings.decisions()
        pooled = np.concatenate([pca for pca, _ in state["embeddings"]])
        means = np.array([pca.mean(0) for pca, _ in state["embeddings"]])
        offset = float((np.ptp(means, axis=0) / pooled.std(0)).max())
        record.checks.append(Check("Offset between the sections", "info",
                                   f"the section means differ by at most {offset:.2f} standard deviations of a component",
                                   f"{offset:.2f} sd", explanation="Largest difference between the mean component scores of the sections. A large offset is a "
                                   "technical difference or different tissue. There is no calibrated limit."))


class FindDomains(Step):
    """
    Fit the tissue domains shared by all sections, which guide the non-rigid alignment.

    Parameters
    ----------
    given : mapping, optional
        Fields of :class:`manta.DomainConfig` set by the caller.
    """

    name, title = "domains", "Shared domains"
    explanation = ("Groups the cells of all sections into the same domains, which the non-rigid step lays on top of each other. Names and meaning "
                   "play no role.")
    requires, provides = ("sections", "embeddings"), ("domains",)
    labels = {"domains": "Domain model"}

    def __init__(self, given: Mapping[str, Any] | None = None):
        self.given = Settings(DomainConfig, given).given

    def run(self, state, record, verbose=True):
        settings = Settings(DomainConfig, self.given)
        smallest = min(section.n_cells for section in state["sections"])
        settings.infer("n_domains", min(settings.defaults["n_domains"], max(2, smallest // _CELLS_PER_DOMAIN)),
                       f"the smallest section has {_n(smallest)} cells, at least {_CELLS_PER_DOMAIN} per domain are needed")
        config = settings.config()
        domains = state["domains"] = DomainModel(**config_to_dict(config)).fit(state["sections"], state["embeddings"], verbose=False)
        shares = np.array([posteriors.mean(0) for posteriors in domains.posteriors_])
        common = float(shares.min(0).sum())
        certainty = float(np.concatenate(domains.posteriors_).max(1).mean())
        record.outcome = f"{domains.n_domains} domains, merged into {_and(domains.levels[:-1])}" if len(domains.levels) > 1 else f"{domains.n_domains} domains"
        record.decisions += settings.decisions()
        record.checks += [
            Check("Domains in common", "info", f"{100 * common:.0f} % of the tissue is made of the same domains in the same proportions",
                  f"{100 * common:.0f} %",
                  explanation="Overlap of the domain proportions of the sections; 100 % if they are equal. It is low if the sections show different parts of "
                              "the tissue, or if a technical difference split a domain in two."),
            Check("Domain certainty", "info", f"the most probable domain of a cell has a mean probability of {certainty:.2f}", f"{certainty:.2f}",
                  explanation="1 if every cell clearly belongs to one domain. The alignment uses the probabilities, so uncertain cells count less.")]


class AlignRigid(Step):
    """
    Align the first section rigidly onto the second one.

    Parameters
    ----------
    given : mapping, optional
        Fields of :class:`manta.PairwiseConfig` set by the caller; also used by :class:`AlignNonRigid`.
    """

    name, title = "rigid", "Rigid alignment"
    explanation = "Finds the rotation and the shift that lay the source on the target, from matched tissue bins and from a search over all rotations and shifts."
    requires, provides = ("sections", "offsets", "embeddings"), ("pairwise", "rigid", "passes", "poses")
    labels = {"pairwise": "Pairwise settings", "rigid": "Rigid transform", "passes": "Matched bins", "poses": "Compared poses"}

    def __init__(self, given: Mapping[str, Any] | None = None):
        self.given = Settings(PairwiseConfig, given).given

    def run(self, state, record, verbose=True):
        settings = state["pairwise"] = Settings(PairwiseConfig, self.given)
        source, target = (section.coords for section in state["sections"][:2])
        features = [np.concatenate(embedding, 1) for embedding in state["embeddings"][:2]]
        self._infer_scales(settings, source, target)
        config = settings.config()
        with _without_warnings():
            rigid = align_rigid(source, target, *features, config, verbose=False)
        state["passes"] = mp.rigid_trace(source, target, *features, config)
        found = bool(state["passes"]) or bool(rigid.search and rigid.search["poses"])

        # The pose of the input competes with the result: sections that are already aligned should not get worse
        input_pose = np.eye(2), state["offsets"][0] - state["offsets"][1]
        scores = self._scores({"input": input_pose, "rigid": (rigid.rotation, rigid.translation)}, rigid.scale, source, target, features)
        keep_input = scores["input"][0] > max(scores["rigid"][0], 0.0)
        if keep_input:
            rigid = replace(rigid, rotation=input_pose[0], translation=input_pose[1], scale=1.0, failures=[],
                            source_transformed=_apply_transform(source, *input_pose, 1.0))
        state["rigid"] = rigid
        angle = float(np.degrees(np.arctan2(rigid.rotation[1, 0], rigid.rotation[0, 0])))
        moved = float(np.median(np.linalg.norm(rigid.source_transformed - source, axis=1)))
        state["poses"] = dict(kept_input=keep_input, input=input_pose, scores=scores, angle=angle)

        record.outcome = "no pose was found"
        if keep_input:
            record.outcome = "the input pose was kept"
        elif found:
            record.outcome = f"turned by {_angle(angle)}, shifted by {_length(np.linalg.norm(rigid.translation))}"
        record.decisions += settings.decisions(_RIGID_FIELDS)
        record.decisions.append(Decision("pose", "input" if keep_input else "rigid alignment", "rigid alignment", "inferred" if keep_input
                                         else "default",
                                         f"the sections agree better in the {'input' if keep_input else 'aligned'} pose "
                                         f"(score {scores['input'][0]:.2f} for the input, {scores['rigid'][0]:.2f} for the alignment)"
                                         if np.isfinite(scores["input"][0]) else "the sections do not overlap in the input"))
        self._describe(record, rigid, keep_input)
        record.checks.append(Check("Rigid pose", "passed" if found or keep_input else "failed", f"a pose was found ({record.outcome})" if found
                                   or keep_input
                                   else "neither the bins nor the search found a pose, so the source was left where it is",
                                   "found" if found or keep_input else "none", "found",
                                   "Without a pose, the non-rigid step starts from sections that do not lie on each other."))
        if rigid.search and len(rigid.search["poses"]) and not keep_input:
            margin, poses = rigid.search["margin"], rigid.search["poses"]
            clear = margin >= _SMALLEST_MARGIN
            other = f"the best other pose scores {poses[1]['score']:.2f}, the chosen one {poses[0]['score']:.2f}" if len(poses) > 1 else "no other pose fits"
            record.checks.append(Check(
                "Pose is unambiguous", "passed" if clear else "review", other if clear else f"another pose fits about as well: {other}",
                f"{margin:.2f}", f"at least {_SMALLEST_MARGIN:g}",
                "Relative distance between the scores of the chosen pose and of the best other one. In MANTA's calibration, all 6 wrong poses fell below this "
                "limit, and so did 17 of 116 correct ones. Look at the overlay before you reject the alignment."))
        record.checks.append(Check("Median move of a cell", "info", f"half of the cells moved by more than {_length(moved)}", _length(moved),
                                   explanation="After centring. Large values are normal if the source was rotated."))

    @staticmethod
    def _infer_scales(settings: Settings, source: np.ndarray, target: np.ndarray) -> None:
        """Default bin sizes, enlarged where most cells lie in bins with fewer than ``min_bin_points`` cells."""
        def filled(size):
            """Share of the cells in bins that take part in the matching, for the section where it is smaller."""
            shares = []
            for coords in (source, target):
                _, index, counts = np.unique(_bin_indices(coords, size)[0], axis=0, return_inverse=True, return_counts=True)
                shares.append(float((counts[index.ravel()] >= settings["min_bin_points"]).mean()))
            return min(shares)

        if settings["scales"] is not None:
            return
        sizes = _bin_sizes(source, target, settings.config())
        finest = sizes[-1]
        while filled(finest) < _FILLED_BINS and finest < sizes[0]:
            finest *= 1.1
        share = filled(sizes[-1])
        if finest == sizes[-1]:
            settings.infer("scales", None, f"1/4, 1/8 and 1/16 of the extent ({_and(_length(size) for size in sizes)}); "
                                           f"{100 * share:.0f} % of the cells lie in bins with enough cells at the finest size")
        else:
            settings.infer("scales", tuple(sorted({max(size, finest) for size in sizes}, reverse=True)),
                           f"only {100 * share:.0f} % of the cells lie in bins with enough cells at 1/16 of the extent, so small bins were enlarged")

    @staticmethod
    def _scores(poses: dict[str, tuple[np.ndarray, np.ndarray]], scale: float, source, target, features) -> dict[str, tuple[float, float]]:
        """(score, overlap) of poses, measured as in the pose search of :func:`manta.align_rigid`; higher is better, 0 is chance."""
        rows = _thin(source, _SEARCH_CELLS, 0), _thin(target, _SEARCH_CELLS, 0)
        reduced = _reduce(features[0][rows[0]], features[1][rows[1]])
        blur = max(_extent(source), _extent(target)) / _PIXELS
        target_images, found = _local_means(target[rows[1]], reduced[1], blur), {}
        for name, pose in poses.items():
            size = scale if name == "rigid" else 1.0
            found[name] = _pose_score(pose, _local_means(size * source[rows[0]], reduced[0], blur), target_images)
        return found

    @staticmethod
    def _describe(record: StepRecord, rigid, keep_input: bool) -> None:
        """Stages for the progress bar and tables of the passes, the poses and the refinement."""
        record.stages.append(Stage("Matching passes", "sequence", [
            Option(_length(entry["bin_size"]), f"{entry['n_inliers']} of {entry['n_matches']} matches accepted" if entry["status"] == "ok"
                   else entry["status"],
                   entry["status"] == "ok") for entry in rigid.history],
            "Bins with similar expression are matched and the transform is fitted to the matches, from coarse to fine bins."))
        record.tables.append(Table("Matching passes", ["bin size", "matches", "accepted", "similarity", "status"], [
            [_length(entry["bin_size"]), entry["n_matches"], entry.get("n_inliers", "–"),
             f"{entry['mean_cosine_sim_inliers']:.2f}" if "mean_cosine_sim_inliers" in entry else "–", entry["status"]] for entry in rigid.history],
            "Accepted matches agree on one transform. The similarity is the mean cosine similarity of the accepted bins; 1 is the largest."))
        if rigid.search and rigid.search["poses"]:
            poses = rigid.search["poses"]
            record.stages.append(Stage("Pose search", "choice", [
                Option(_angle(pose["angle"], 0), f"score {pose['score']:.2f}, overlap {100 * pose['overlap']:.0f} %, from the {pose['origin']}",
                       i == 0 and not keep_input)
                for i, pose in enumerate(poses)],
                "The sections are compared at all rotations and shifts. The pose at which they agree best is used."))
        if rigid.refinement:
            refinement = rigid.refinement
            used = refinement["status"] == "ok"
            record.stages.append(Stage("Refinement", "choice",
                                       [Option("refined", f"moved the overlap by {_length(refinement['shift'])}", used and not keep_input),
                                                                Option("unrefined", refinement["status"] if not used else "less similar", not used
                                                                       and not keep_input)],
                                       "Adjusts the transform until the local mean embeddings agree best, only where both sections have tissue."))
            record.tables.append(Table("Refinement on the overlap", ["", "before", "after"], [
                ["mismatch", f"{refinement['mismatch_before']:.3g}", f"{refinement['mismatch_after']:.3g}"],
                ["share of the source on target tissue", f"{100 * refinement['overlap_before']:.0f} %",
                 f"{100 * refinement['overlap_after']:.0f} %"]],
                "Median squared difference of the local mean embeddings; lower is better."))
        if keep_input:
            record.stages.append(Stage("Input pose", "choice",
                                       [Option("input", "agrees better than the rigid alignment", True), Option("aligned", "", False)],
                                       "The result must not agree less than the sections did in the input."))

    def exhibits(self, state, max_points=None):
        passes, target = state["passes"], state["sections"][1].coords
        found = []
        if passes:
            found += [
                Exhibit("Matched bins", "Every arrow leads from a source bin to the target bin with the most similar expression.\n"
                        "Accepted (top): matches that agree on one transform. They should cover most of the tissue.\n"
                        "Rejected (bottom): matches that do not. Some are normal.",
                        lambda: mp.plot_rigid_matches.panel(passes, target, max_points=min(max_points or 6000, 6000), arrows=True)),
                Exhibit("Residuals of the matches",
                        "Distance between the bins of a match after the pass. A clear gap between accepted and rejected matches "
                        "means that the tolerance separates them well.", lambda: mp.plot_rigid_residuals.panel(passes), wide=False)]
        return found


class AlignNonRigid(Step):
    """
    Register the first section onto the second one with a displacement field.

    A field that is too stiff can end far from the right position although it looks smooth and certain. The flexibility that
    the fit with the default learns from the cells shows this. Only if it is far above the default, fields of different
    flexibility are compared on held-out cells.

    Parameters
    ----------
    backend : str or Backend, optional
        Compute backend (default: the global one, see :func:`manta.set_backend`).
    """

    name, title = "nonrigid", "Non-rigid alignment"
    explanation = ("Removes the remaining local distortion with a smooth displacement field: first by comparing blurred images of the domains, "
                   "then by matching single cells.")
    requires, provides = ("sections", "domains", "pairwise", "rigid"), ("nonrigid", "snapshots")
    labels = {"pairwise": "Final settings", "nonrigid": "Displacement field", "snapshots": "Field updates"}

    def __init__(self, backend=None):
        self.backend = backend

    def run(self, state, record, verbose=True):
        begin, parts = time.perf_counter(), dict.fromkeys(("Overlap test", "Flexibility test", "Image stage", "Point stage", "Uncertainty"), 0.0)
        settings, domains, rigid, target = state["pairwise"], state["domains"], state["rigid"], state["sections"][1].coords
        test = "deformation_scale" not in settings.given and settings["auto_deformation_scale"] is None

        def register(config):
            """Registration that keeps the field after every update and adds the run time of its parts."""
            state["snapshots"], times = [], [time.perf_counter()]

            def follow(stage, step, lattice, coefficients):
                state["snapshots"].append((stage, step, lattice, coefficients.copy()))
                times.append(time.perf_counter())

            with _without_warnings():
                result = align_non_rigid(
                    rigid.source_transformed, target, domains.posteriors(0), domains.posteriors(1), domains.prior(),
                    [domains.membership(level) for level in domains.levels], config, backend=get_backend(self.backend), verbose=False, callback=follow)
            end, stages = time.perf_counter(), [snapshot[0] for snapshot in state["snapshots"]]
            overlap, test = ((found or {}).get("seconds", 0.0) for found in (result.partial_overlap, result.selection))
            fit = times[0] + overlap + test
            image, point = times[len(stages) - stages.count("point")], times[-1]
            for name, seconds in zip(parts, (overlap, test, image - fit, point - image, end - point)):
                parts[name] += seconds
            return result

        result = register(settings.config())
        if test:
            learned = result.checks["flexibility"]
            if learned <= _LARGEST_FLEXIBILITY:
                settings.infer("deformation_scale", settings["deformation_scale"],
                               f"the fit learned a field {learned:.1f} times as flexible from the cells; other values are compared "
                               f"above {_LARGEST_FLEXIBILITY:g} times")
            else:
                found = f"learned a field {learned:.1f} times as flexible" if np.isfinite(learned) else "learned no flexibility"
                settings.infer("auto_deformation_scale", _DEFORMATION_SCALES,
                               f"the fit with the default {found}, so three values are compared on held-out cells")
                for name in ("Image stage", "Point stage", "Uncertainty"):                  # the first fit only served the test
                    parts["Flexibility test"] += parts[name]
                    parts[name] = 0.0
                result = register(settings.config())
        selection = result.selection
        if selection:
            chosen = selection["chosen"]
            if test:
                best = max(selection["scores"].values())
                chosen = min(scale for scale, score in selection["scores"].items() if score >= best - _SCORE_TOLERANCE)
            scores = selection["scores"]
            stiffest = min(scores)
            if chosen == stiffest:
                reason = f"no more flexible field explains held-out cells clearly better (score {scores[chosen]:.2f}, best {max(scores.values()):.2f})"
            else:
                reason = f"held-out cells are explained better than by {stiffest:g} (score {scores[chosen]:.2f} instead of {scores[stiffest]:.2f})"
            settings.infer("deformation_scale", chosen, reason)
            if chosen != selection["chosen"]:
                result = register(replace(settings.config(), deformation_scale=chosen, auto_deformation_scale=None))
            result.selection = selection = selection | dict(chosen=chosen)
        state["nonrigid"] = result

        length = np.linalg.norm(result.displacement(), axis=1)
        record.outcome = f"cells moved by {_length(np.median(length))} (median), at most {_length(length.max())}"
        record.decisions += settings.decisions([name for name in settings.defaults if name not in _RIGID_FIELDS])
        self._describe(record, result, selection)
        self._check(record, result, selection, test)
        record.parts = [*parts.items(), ("Checks", time.perf_counter() - begin - sum(parts.values()))]

    @staticmethod
    def _describe(record: StepRecord, result, selection: dict | None) -> None:
        """Stages for the progress bar and tables of the image stage and the learned parameters."""
        overlap = result.partial_overlap
        if overlap is not None:
            agreement = {key: f"domain agreement {overlap[f'agreement_{key}']:.2f} in a quick test" for key in ("whole", "partial")
                         if f"agreement_{key}" in overlap}
            detail = f"overlap {100 * overlap['overlap']:.0f} %" if "overlap" in overlap else overlap["reason"]
            record.stages.append(Stage("Overlap", "choice", [
                Option("whole sections", agreement.get("whole", detail), not overlap["used"]),
                Option("partial overlap", agreement.get("partial", "" if not overlap["used"] else detail), overlap["used"])],
                f"Settings for partial overlaps keep the source closer to its rigid pose. Reason for the choice: {overlap['reason']}."))
            record.decisions.append(Decision("settings for partial overlaps", overlap["used"], False, "inferred" if overlap["used"] else "default",
                                             overlap["reason"]))
        if selection:
            record.stages.append(Stage("Flexibility", "choice",
                                       [Option(f"{scale:g}", f"score {score:.2f} on held-out cells", scale == selection["chosen"])
                                                                 for scale, score in selection["scores"].items()],
                                       "Values of deformation_scale. Each was fitted without a tenth of the target tissue and scored on it; the stiffest field "
                                       f"within {_SCORE_TOLERANCE:g} of the best score is used."))
            record.tables.append(Table("Held-out test of the flexibility", ["deformation_scale", "score", ""], [
                [f"{scale:g}", f"{score:.2f}", "chosen" if scale == selection["chosen"] else ""] for scale, score in selection["scores"].items()],
                "Mean log-likelihood per held-out cell compared with a model without any match; higher is better."))
        levels = [entry for entry in result.image_history if "noise_variance" in entry]
        record.stages.append(Stage("Image stage", "sequence",
                                   [Option("affine" if entry["level"] < 0 else f"level {i}",
                                           f"blur {_length(entry['sigma'])}, {entry['n_parameters']} parameters")
                                                               for i, entry in enumerate(levels, 1)],
                                   "Compares blurred images of the domains, from a wide blur to a narrow one. The first level fits an affine map only."))
        record.tables.append(Table("Image stage", ["level", "blur width", "parameters", "residual sd", "evaluations"], [
            ["affine" if entry["level"] < 0 else str(i), _length(entry["sigma"]), entry["n_parameters"], f"{np.sqrt(entry['noise_variance']):.3f}",
             entry["n_evaluations"]]
            for i, entry in enumerate(levels, 1)]))
        iterations = [entry for entry in result.point_history if "iteration" in entry]
        if iterations:
            record.stages.append(Stage("Point stage", "choice", [
                Option("kept", f"{len(iterations)} iterations", result.point_accepted),
                Option("rejected", "the field of the image stage was used", not result.point_accepted)],
                "Matches single cells. Its field is used only if the domains agree as well as after the image stage."))
        record.tables.append(Table("Fitted model", ["", ""], [
            ["kernel width σ", _length(np.sqrt(result.kernel_variance))], ["outlier weight", f"{result.outlier_weight:.3f}"],
            ["label noise", f"{result.label_noise:.3f}"],
            ["effective parameters", f"{result.dof:.0f} of {len(result.information)}"], ["design effect", f"{result.design_effect:.2f}"],
            ["mean posterior sd", _length(result.cell_displacement_sd.mean())]],
            "The kernel width is the typical distance between matched cells. The posterior sd tends to be too small; use it to compare locations."))

    @staticmethod
    def _check(record: StepRecord, result, selection: dict | None, tested: bool = False) -> None:
        """
        Checks of :mod:`manta.registration._checks` with their limits, folds, the flexibility and measurements without a limit.

        ``tested`` tells whether the pipeline compared the learned flexibility with its limit.
        """
        checks, smallest = result.checks, float(result.jacobian_det().min())
        loss, iterations = checks["agreement_before"] - checks["agreement_after"], [entry for entry in result.point_history if "iteration" in entry]
        calibrated = "The limit lies halfway between good and failed registrations of ten partial overlaps of two mouse-brain sections."
        record.checks += [
            Check("No folds", "passed" if smallest > 0 else "failed",
                  f"the smallest local area ratio is {smallest:.2f}" + ("" if smallest > 0 else ": the field folds the tissue"),
                  f"{smallest:.2f}", "above 0", "Local change of area at the source cells. 1 is no change; at 0 or below, the field folds the tissue over itself."),
            Check("No sliding", "passed" if checks["shift"] <= _LARGEST_SHIFT else "failed",
                  f"the field shifts the whole source by {100 * checks['shift']:.1f} % of the extent",
                  f"{100 * checks['shift']:.1f} %", f"at most {100 * _LARGEST_SHIFT:g} %",
                  f"A field that slides the whole source over the target looks smooth and certain. {calibrated}"),
            Check("Overlap", "passed" if checks["overlap_after"] >= _SMALLEST_OVERLAP else "failed",
                  f"{100 * checks['overlap_after']:.0f} % of the source lies on target tissue "
                  f"({100 * checks['overlap_before']:.0f} % before the field)", f"{100 * checks['overlap_after']:.0f} %",
                  f"at least {100 * _SMALLEST_OVERLAP:g} %",
                  "Share of the source cells with target tissue nearby.")]
        if np.isfinite(loss):
            record.checks.append(Check("Domain agreement", "passed" if loss <= _LARGEST_LOSS else "failed",
                                       f"the domain agreement went from {checks['agreement_before']:.2f} to {checks['agreement_after']:.2f}",
                                       f"{checks['agreement_after']:.2f}", f"loss of at most {_LARGEST_LOSS:g}",
                                       "Agreement of the domains of source cells and their nearest target cells: 1 is perfect, 0 is chance. "
                                       "The value itself does not tell good from "
                                       f"failed fits, so only a loss is judged. {calibrated}"))
        if selection:
            scores, largest = selection["scores"], max(selection["scores"])
            inside = selection["chosen"] < largest or len(scores) == 1
            record.checks.append(Check(
                "Flexibility", "passed" if inside else "review",
                f"{selection['chosen']:g} explains held-out cells best or equally well" if inside
                else f"the most flexible field that was tested ({largest:g}) explains held-out cells best, so an even more flexible one may be needed",
                f"{selection['chosen']:g}", f"below {largest:g}",
                "A field that is too stiff can end far from the right position without any other sign. The test compares how well "
                "fields of different flexibility explain target tissue that was left out of the fit."))
        elif tested:
            record.checks.append(Check(
                "Flexibility", "passed", f"the fit learned a field {checks['flexibility']:.1f} times as flexible as it was set",
                f"{checks['flexibility']:.1f}", f"at most {_LARGEST_FLEXIBILITY:g}",
                "A field that is too stiff can end far from the right position without any other sign. The point stage learns the flexibility "
                "from the cells, and a value far above the setting shows this. Above the limit, fields of different flexibility are compared "
                "on held-out cells. The limit lies between good and failed fits of an artificially warped mouse-brain section."))
        outliers = float(result.outlier_probability[result.target_in_overlap].mean()) if result.target_in_overlap.any() else float("nan")
        supported = float((result.support[result.source_in_overlap] < 0.2).mean()) if result.source_in_overlap.any() else float("nan")
        record.checks += [
            Check("Target cells without a partner", "info", f"target cells in the overlap have no partner with a mean probability of {outliers:.2f}",
                  f"{outliers:.2f}",
                  explanation="High values mark missing or damaged tissue, or tissue that is not aligned. There is no calibrated limit."),
            Check("Source cells with little support", "info",
                  f"{100 * supported:.1f} % of the source cells in the overlap have less than a fifth of the mean support",
                  f"{100 * supported:.1f} %",
                  explanation="Support is the matched mass of a source cell relative to the mean. There is no calibrated limit.")]
        if iterations:
            settled = len(iterations) < PairwiseConfig.point_max_iter
            record.checks.append(Check("Point stage", "info",
                                       f"{len(iterations)} iterations, the last one moved no cell by more than {_length(iterations[-1]['max_change'])}"
                                       + ("" if result.point_accepted else "; its result was rejected"), "settled" if settled
                                       else "stopped at the limit",
                                       explanation="The iterations end when no cell moves noticeably, or at the largest number of iterations. "
                                                   "Stopping at the limit is common and "
                                                   "harmless if the last moves are small compared with the cell spacing."))

    def exhibits(self, state, max_points=None):
        result, domains, config, snapshots = state["nonrigid"], state["domains"], state["pairwise"].config(), state["snapshots"]
        target, rigid = state["sections"][1].coords, state["rigid"].source_transformed
        found = [
            Exhibit("Before and after the field",
                    "Source on target. Where the tissue is aligned, both colours are mixed evenly; a border in one pure colour is a misalignment.",
                    lambda: mp.plot_pairwise.panel(rigid, target, result=result, max_points=max_points, titles=("rigid", "non-rigid"))),
            Exhibit("Displacement", "Displacement: direction and length of the move of every place. The arrows are enlarged by the factor in the title; the colours "
                    "show the true length.\nDeformed grid: a regular grid after the move, in true size.", lambda: self._field_panels(result)),
            Exhibit("Length of the displacement",
                    "Share of the source cells by how far they moved. Dashed lines mark the medians.\nWhole field: the complete move.\n"
                    "Local part: the part of it that no affine map explains.",
                    lambda: mp.plot_displacement_distribution.panel(result), wide=False),
            Exhibit("Area change and uncertainty",
                    "Area ratio: local change of area. Values near 0 are strong compression, negative values are folds.\n"
                    "Uncertainty: posterior standard deviation of the displacement. It is high where few cells determine the field; compare places rather "
                    "than reading it as an exact error.",
                    lambda: [mp.plot_jacobian.panel(result, resolution=200, title="area ratio"),
                             mp.plot_displacement_sd.panel(result, resolution=150, title="uncertainty")]),
            Exhibit("Support, entropy and outlier probability",
                    "Large connected areas mark missing, damaged or misaligned tissue.\n"
                    "Support: matched mass of every source cell, near 0 without a counterpart.\n"
                    "Entropy: ambiguity of the match of every target cell.\nOutlier probability: chance that a target cell has no partner.",
                    lambda: [mp.plot_support.panel(result, max_points=max_points), mp.plot_entropy.panel(result, max_points=max_points),
                             mp.plot_outlier_probability.panel(result, max_points=max_points)]),
            Exhibit("Offsets of the matches",
                    "Distance between every source cell and the mean position of its partners. The two components should be centred at zero; an offset in one "
                    "region is a local misalignment.", lambda: mp.plot_match_residuals.panel(result)),
            Exhibit("Tissue density at the finest level",
                    "Blurred density of the warped source and of the target, and their difference, as the image stage compares them.",
                    lambda: self._density_panels(result, domains, snapshots, config)),
            Exhibit("Robust weights", "Weight: how much a pixel counts in the image stage, from 0 to 1. Missing tissue, tears and folds get small weights, so they hardly pull "
                    "on the field.\n"
                    "Not a standard deviation: that of the field is the uncertainty in “Area change and uncertainty”.",
                    lambda: self._weight_panels(result, domains, snapshots, config))]
        if any("iteration" in entry for entry in result.point_history):
            found.append(Exhibit("Convergence of the point stage", "Learned parameters after every iteration. They should level off.",
                                 lambda: mp.plot_convergence.panel(result, tolerance=config.point_tolerance, fold_threshold=config.fold_threshold)))
        if any("mismatch_image_stage" in entry for entry in result.point_history):
            found.append(Exhibit("Acceptance of the point stage",
                                 "Difference of the domain composition in the overlap. The point stage is kept if it stays below the limit.",
                                 lambda: mp.plot_acceptance_test.panel(result, config.point_gate_tolerance), wide=False))
        found.append(Exhibit("Learned parameters", "Final value of every learned parameter relative to its start.",
                             lambda: mp.plot_learned_parameters.panel(result, config), wide=False))
        return found

    @staticmethod
    def _weight_panels(result, domains, snapshots, config):
        """Robust weights in gray: the plot has the colours of the uncertainty by default, which it is not."""
        panels = mp.plot_robust_weights.panel(result, domains, snapshots=snapshots, config=config)
        for scale in {id(mark.scale): mark.scale for panel in panels for mark in panel.marks if getattr(mark, "scale", None) is not None}.values():
            scale.cmap = "gray"
        return panels

    @staticmethod
    def _field_panels(result):
        # The longest arrow spans about the distance between two arrows (a fifteenth of the extent)
        room = _extent(result.source_coords) / 15 / max(float(np.linalg.norm(result.displacement(), axis=1).max()), 1e-12)
        factor = max([1] + [step * 10 ** power for power in range(4) for step in (1, 2, 5) if step * 10 ** power <= room])
        return [mp.plot_displacement_quiver.panel(result, resolution=200, title=f"displacement, arrows × {factor}", arrow_scale=factor),
                mp.plot_deformed_grid.panel(result, title="deformed grid")]

    @staticmethod
    def _density_panels(result, domains, snapshots, config):
        rows = mp.plot_density_levels.panel(result, domains, snapshots=snapshots, config=config, levels=[-1])
        for row, name in zip(rows, ("source", "target", "difference")):
            row[0].title, row[0].row_label, row[0].scalebar = name, "", None if name == "source" else 0
        return [row[0] for row in rows]
