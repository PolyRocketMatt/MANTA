"""
Automated pipelines that choose their settings from the data and record every decision.

:func:`align` aligns two sections, checks the result and writes a quality-control report:

>>> run = manta.pipeline.align(source, target)
>>> run.verdict                                 # "passed", "review" or "failed"
>>> run.report("report.html")
>>> run.provenance()                            # data, steps and settings behind the result, as PROV-JSON

A pipeline is a list of steps, so other ones can be built from the same parts. The first four steps of the alignment work on
any number of sections. A step of your own names the entries of the shared state that it needs and makes, and it can add
checks, tables and figures to the report:

>>> class CountCells(manta.pipeline.Step):
...     name, title, requires, provides = "count", "Count cells", ("sections",), ("n_cells",)
...     def run(self, state, record, verbose=True):
...         state["n_cells"] = sum(section.n_cells for section in state["sections"])
...         record.outcome = f"{state['n_cells']} cells"
>>> pipeline = manta.pipeline.Pipeline([manta.pipeline.InspectInput(), CountCells()], inputs=("inputs", "names"))
>>> records = pipeline.execute(dict(inputs=sections, names=["a", "b", "c"]))
"""
from ._base import Check, Decision, Exhibit, Option, Pipeline, PipelineRun, Settings, Stage, Step, StepRecord, Table
from ._provenance import Entity, fingerprint
from ._usage import Usage
from .alignment import AlignmentPipeline, AlignmentRun, align
from .steps import AlignNonRigid, AlignRigid, CenterSections, FindDomains, InspectInput, Represent

__all__ = [
    "align",
    "AlignmentPipeline",
    "AlignmentRun",
    "Pipeline",
    "PipelineRun",
    "Step",
    "StepRecord",
    "Settings",
    "Decision",
    "Check",
    "Stage",
    "Option",
    "Table",
    "Exhibit",
    "Usage",
    "Entity",
    "fingerprint",
    "InspectInput",
    "CenterSections",
    "Represent",
    "FindDomains",
    "AlignRigid",
    "AlignNonRigid",
]
