"""The automated alignment of a source section onto a target section."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import anndata as ad
import numpy as np

from ..backend import Backend, get_backend
from ..data import Slice
from ..registration import AlignmentWarning, NonRigidAlignment, RigidAlignment
from ._base import Pipeline, PipelineRun, describe_environment
from ._provenance import Entity, _entity, fingerprint
from .steps import AlignNonRigid, AlignRigid, CenterSections, FindDomains, InspectInput, Represent, _angle

__all__ = ["AlignmentPipeline", "AlignmentRun", "align"]


@dataclass
class AlignmentRun(PipelineRun):
    """
    Result of :func:`manta.pipeline.align`.

    ``verdict`` and ``reasons`` tell whether the alignment shows signs of a failure, ``checks`` and ``decisions`` list
    everything that was measured and chosen, and :meth:`report` writes the quality-control report.

    Attributes
    ----------
    steps, state, records, environment, title
        See :class:`manta.pipeline.PipelineRun`.
    """

    title: str = "Alignment"

    @property
    def source(self) -> Slice:
        """The source section as it was aligned, centred."""
        return self.state["sections"][0]

    @property
    def target(self) -> Slice:
        """The target section as it was aligned, centred."""
        return self.state["sections"][1]

    @property
    def rigid(self) -> RigidAlignment:
        """Rigid alignment of the centred sections."""
        return self.state["rigid"]

    @property
    def nonrigid(self) -> NonRigidAlignment:
        """Displacement field after the rigid alignment."""
        return self.state["nonrigid"]

    @property
    def aligned(self) -> np.ndarray:
        """Aligned positions of the source cells in the frame of the target as it was given, (n_source, 2)."""
        return self.nonrigid.transform() + self.state["offsets"][1]

    def transform(self, points) -> np.ndarray:
        """
        Move any positions like the source cells.

        Parameters
        ----------
        points : (n_points, 2) array
            Positions in the frame of the source as it was given.

        Returns
        -------
        (n_points, 2) array
            Positions in the frame of the target as it was given.
        """
        centred = np.asarray(points, float) - self.state["offsets"][0]
        return self.nonrigid.transform(self.rigid.transform(centred)) + self.state["offsets"][1]

    def provenance(self) -> dict[str, Any]:
        """
        From which data, through which steps and with which settings the aligned positions were made.

        See :meth:`manta.pipeline.PipelineRun.provenance`. The last entity is ``aligned``, derived from the displacement field and
        the centroids of the sections.
        """
        document, aligned = super().provenance(), self.aligned
        latest = {entity.entry: entity for record in self.records for entity in record.made}
        digest = fingerprint(aligned)
        result = Entity(f"aligned-{digest[:12]}", "aligned", "Aligned positions", f"{len(aligned):,} cells", digest)
        document["entity"][f"manta:{result.id}"] = _entity(result)
        document["wasDerivedFrom"] = {f"_:d{i}": {"prov:generatedEntity": f"manta:{result.id}", "prov:usedEntity": f"manta:{latest[entry].id}"}
                                      for i, entry in enumerate(("nonrigid", "offsets")) if entry in latest}
        return document

    @property
    def highlights(self) -> list[tuple[str, str, str]]:
        """Main numbers of the result for the head of the report: (name, value, explanation)."""
        checks, length = self.nonrigid.checks, np.linalg.norm(self.nonrigid.displacement(), axis=1)
        return [
            ("Rotation", _angle(self.state["poses"]["angle"]), "Rotation of the source by the rigid step."),
            ("Median displacement", f"{np.median(length):.3g} µm",
             "Half of the source cells were moved farther than this by the non-rigid step, after the rigid alignment."),
            ("Overlap", f"{100 * checks['overlap_after']:.0f} %", "Share of the source cells that lie on target tissue after the alignment."),
            ("Domain agreement", "–" if np.isnan(checks["agreement_after"]) else f"{checks['agreement_after']:.2f}",
             "Agreement of the domains of source cells and their nearest target cells: 1 is perfect, 0 is chance."),
            ("Kernel width", f"{np.sqrt(self.nonrigid.kernel_variance):.3g} µm", "Typical distance between matched cells after the alignment."),
            ("Run time", f"{self.seconds:.0f} s", "All steps together.")]

    def animation(self) -> dict[str, Any]:
        """Scenes of all steps for the player of the report, see :mod:`manta.pipeline.report._animation`."""
        from .report._animation import alignment_scenes

        return alignment_scenes(self)


class AlignmentPipeline(Pipeline):
    """
    Pipeline that aligns two sections and chooses its settings from the data.

    Parameters
    ----------
    spatial_key, layer : str, optional
        Where AnnData objects hold the positions (``obsm``) and the expression (``layers``); recognised by default.
    representation, domains, pairwise : dict, optional
        Fields of :class:`manta.RepresentationConfig`, :class:`manta.DomainConfig` and :class:`manta.PairwiseConfig` to set
        by hand, for example ``pairwise=dict(deformation_scale=0.02)``. They are never changed by the pipeline; all other
        fields keep the default of MANTA unless a rule of the pipeline has a reason to change them.
    backend : str or Backend, optional
        Compute backend of the non-rigid step (default: the global one, see :func:`manta.set_backend`).

    Raises
    ------
    TypeError
        If a setting does not exist.

    Notes
    -----
    The steps are :class:`~manta.pipeline.InspectInput`, :class:`~manta.pipeline.CenterSections`,
    :class:`~manta.pipeline.Represent`, :class:`~manta.pipeline.FindDomains`, :class:`~manta.pipeline.AlignRigid` and
    :class:`~manta.pipeline.AlignNonRigid`. A step of your own can be put between them, see :class:`~manta.pipeline.Pipeline`.
    """

    def __init__(self, spatial_key: str | None = None, layer: str | None = None, representation: Mapping[str, Any] | None = None,
                 domains: Mapping[str, Any] | None = None, pairwise: Mapping[str, Any] | None = None, backend: str | Backend | None = None):
        super().__init__([InspectInput(spatial_key, layer), CenterSections(), Represent(representation), FindDomains(domains), AlignRigid(pairwise),
                          AlignNonRigid(backend)],
                         inputs=("inputs", "names"))
        self.backend = backend

    def run(self, source: ad.AnnData | Slice, target: ad.AnnData | Slice, names: Sequence[str] | None = None, verbose: bool = True) -> AlignmentRun:
        """
        Align a source section onto a target section.

        Parameters
        ----------
        source, target : AnnData or Slice
            Sections; they are not changed.
        names : (str, str), optional
            Names of the sections in the report (default: those of the slices, or "source" and "target").
        verbose : bool
            Print the outcome of every step.

        Returns
        -------
        AlignmentRun

        Warns
        -----
        AlignmentWarning
            If the verdict is not "passed".
        """
        inputs = [source, target]
        if names is None:
            names = [(item.name if isinstance(item, Slice) else "") or default for item, default in zip(inputs, ("source", "target"))]
        if len(names) != 2:
            raise ValueError(f"expected the names of two sections, got {list(names)}")
        state: dict[str, Any] = dict(inputs=inputs, names=[str(name) for name in names])
        records = self.execute(state, verbose)
        del state["inputs"]
        run = AlignmentRun(self.steps, state, records, describe_environment(get_backend(self.backend)),
                           title=f"{state['names'][0]} → {state['names'][1]}")
        if verbose:
            print(f"Verdict: {run.verdict}" + "".join(f"\n  - {reason}" for reason in run.reasons))
        if run.verdict != "passed":
            warnings.warn(f"The alignment of {state['names'][0]} to {state['names'][1]} "
                          f"{'has probably failed' if run.verdict == 'failed' else 'needs a review'}: {'; '.join(run.reasons)}.", AlignmentWarning,
                          stacklevel=2)
        return run


def align(source: ad.AnnData | Slice, target: ad.AnnData | Slice, names: Sequence[str] | None = None, *, spatial_key: str | None = None,
          layer: str | None = None, representation: Mapping[str, Any] | None = None, domains: Mapping[str, Any] | None = None,
          pairwise: Mapping[str, Any] | None = None, backend: str | Backend | None = None, verbose: bool = True) -> AlignmentRun:
    """
    Align a source section onto a target section with settings that are chosen from the data.

    Parameters
    ----------
    source, target : AnnData or Slice
        Sections; they are not changed.
    names : (str, str), optional
        Names of the sections in the report (default: those of the slices, or "source" and "target").
    spatial_key, layer : str, optional
        Where AnnData objects hold the positions (``obsm``) and the expression (``layers``); recognised by default.
    representation, domains, pairwise : dict, optional
        Fields of :class:`manta.RepresentationConfig`, :class:`manta.DomainConfig` and :class:`manta.PairwiseConfig` to set
        by hand. They always win over the rules of the pipeline.
    backend : str or Backend, optional
        Compute backend of the non-rigid step (default: the global one).
    verbose : bool
        Print the outcome of every step.

    Returns
    -------
    AlignmentRun
        ``aligned`` holds the aligned positions, ``verdict`` the result of the checks, and ``report()`` writes the report.

    Warns
    -----
    AlignmentWarning
        If the verdict is not "passed".

    Notes
    -----
    A setting keeps the default of MANTA unless one of these rules applies:

    - The expression is taken from the first place that holds raw counts in both sections. Without counts, MANTA is told
      whether the values are already normalised.
    - Genes are matched by name if the sections do not have the same ones in the same order.
    - Sections with few cells get fewer domains, and larger bins in the rigid alignment.
    - The input pose is kept if the sections agree better there than after the rigid alignment.
    - If the fit with the default ``deformation_scale`` learns a much more flexible field than it was set to, three values
      are compared on held-out cells. The stiffest field that explains them about as well as the best one is used.

    The verdict "passed" means that no sign of a failure was found, not that the alignment is proven to be right.

    Examples
    --------
    >>> run = manta.pipeline.align(source, target)
    >>> run.verdict, run.reasons
    >>> source.obsm["aligned"] = run.aligned
    >>> run.report("report.html")
    """
    return AlignmentPipeline(spatial_key, layer, representation, domains, pairwise, backend).run(source, target, names, verbose)
