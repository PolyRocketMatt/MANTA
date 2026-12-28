"""
Building blocks of automated pipelines: steps, the settings they choose, the checks they make and the record of a run.

A :class:`Pipeline` runs :class:`Step` objects in order. The steps share one dictionary, the *state*: every step names the
entries that it ``requires`` and those that it ``provides``, so a list of steps that cannot work is rejected before anything
is computed. A step also fills a :class:`StepRecord`, which holds what was decided and why. The report is made from the
records alone, and from the figures that every step offers for its own section. A new pipeline therefore needs new steps only.
"""
from __future__ import annotations

import platform
import time
from abc import ABC, abstractmethod
from dataclasses import MISSING, dataclass, field, fields
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np

from .._version import __version__
from ._provenance import Entity, Trace, provenance_document, source_fingerprint
from ._usage import Usage, UsageMonitor

__all__ = ["Decision", "Check", "Option", "Stage", "Table", "Exhibit", "StepRecord", "Settings", "Step", "Pipeline", "PipelineRun"]

Origin = Literal["default", "inferred", "user"]
Status = Literal["passed", "review", "failed", "info"]


@dataclass
class Decision:
    """
    One setting of a step.

    Attributes
    ----------
    setting : str
        Name of the setting, e.g. ``"PairwiseConfig.scales"``.
    value, default : object
        Value that was used, and the default of MANTA.
    origin : {"default", "inferred", "user"}
        Who chose the value: MANTA's default, a rule of the pipeline, or the caller.
    reason : str
        Why this value was used.
    """

    setting: str
    value: Any
    default: Any
    origin: Origin
    reason: str


@dataclass
class Check:
    """
    One sign of success or failure.

    Attributes
    ----------
    name : str
        What is checked.
    status : {"passed", "review", "failed", "info"}
        "info" is a measurement without a limit; it does not count for the verdict.
    message : str
        The result in one sentence.
    value : str
        Measured value, ready to print.
    limit : str
        Limit it is compared with; empty for "info".
    explanation : str
        What the quantity means and where the limit comes from.
    """

    name: str
    status: Status
    message: str
    value: str = ""
    limit: str = ""
    explanation: str = ""


@dataclass
class Option:
    """One pass of a sequence, or one candidate of a choice; ``taken`` tells whether the result builds on it."""

    label: str
    detail: str = ""
    taken: bool = True


@dataclass
class Stage:
    """
    A part of a step, shown as a row in the progress bar of the report.

    Attributes
    ----------
    title : str
        Name of the stage.
    kind : {"sequence", "choice"}
        The options follow each other, or exclude each other.
    options : list of Option
        Passes or candidates, in the order in which they are drawn.
    explanation : str
        What the stage does.
    """

    title: str
    kind: Literal["sequence", "choice"]
    options: list[Option]
    explanation: str = ""


@dataclass
class Table:
    """Numbers of a step as a table: ``columns`` are the headings, ``rows`` hold printable values."""

    title: str
    columns: Sequence[str]
    rows: Sequence[Sequence[Any]]
    explanation: str = ""


@dataclass
class Exhibit:
    """
    One figure of the report.

    Attributes
    ----------
    title : str
        Heading of the figure.
    explanation : str
        How to read it, and what a problem looks like. A definition stands on a line of its own, ``Term: meaning``.
    build : callable
        Function without arguments that returns the panels, as :class:`manta.plotting.Figure` takes them.
    wide : bool
        Use the width of two journal columns instead of one.
    """

    title: str
    explanation: str
    build: Callable[[], Any]
    wide: bool = True


@dataclass
class StepRecord:
    """
    What one step did.

    Attributes
    ----------
    name, title : str
        Identifier and heading of the step.
    explanation : str
        What the step is for.
    outcome : str
        Its result in one line.
    seconds : float
        Run time.
    decisions : list of Decision
        Every setting that the step used.
    checks : list of Check
        Signs of success or failure.
    stages : list of Stage
        Parts of the step, for the progress bar of the report.
    tables : list of Table
        Measurements.
    parts : list of (str, float)
        Run time of the parts of the step in seconds, in order, if the step measures them.
    usage : Usage, optional
        Use of the processor, the memory and the GPU during the step.
    started : float
        Time at which the step started, in seconds since 1970.
    used, made : list of Entity
        Data that the step read, and data that it made or changed.
    """

    name: str
    title: str
    explanation: str = ""
    outcome: str = ""
    seconds: float = 0.0
    decisions: list[Decision] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    stages: list[Stage] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    parts: Sequence[tuple[str, float]] = ()
    usage: Usage | None = None
    started: float = 0.0
    used: Sequence[Entity] = ()
    made: Sequence[Entity] = ()


class Settings:
    """
    The fields of a configuration while a pipeline chooses them, with the origin and the reason of every value.

    A value given by the caller always wins: rules cannot replace it.

    Parameters
    ----------
    config_type : type
        One of the configuration classes in :mod:`manta.config`.
    given : mapping, optional
        Values chosen by the caller, by field name.

    Raises
    ------
    TypeError
        If ``given`` is not a mapping or names an unknown field.
    """

    def __init__(self, config_type: type, given: Mapping[str, Any] | None = None):
        if given is not None and not isinstance(given, Mapping):
            raise TypeError(f"settings of {config_type.__name__} are given as a dictionary of the values to change, "
                            f"not as {type(given).__name__}")
        self.config_type, self.given = config_type, dict(given or {})
        self.defaults = {f.name: f.default if f.default is not MISSING else f.default_factory() for f in fields(config_type)}  # type: ignore[misc]
        unknown = set(self.given) - set(self.defaults)
        if unknown:
            raise TypeError(f"unknown settings of {config_type.__name__}: {sorted(unknown)}")
        self._inferred: dict[str, tuple[Any, str]] = {}

    def infer(self, name: str, value: Any, reason: str) -> Any:
        """Set a field by a rule and return the value in force, which is that of the caller if there is one."""
        if name not in self.defaults:
            raise KeyError(name)
        if name not in self.given:
            self._inferred[name] = (value, reason)
        return self[name]

    def __getitem__(self, name: str) -> Any:
        if name in self.given:
            return self.given[name]
        return self._inferred[name][0] if name in self._inferred else self.defaults[name]

    def config(self):
        """The configuration with the values in force."""
        return self.config_type(**{name: self[name] for name in self.defaults})

    def decisions(self, names: Iterable[str] | None = None) -> list[Decision]:
        """One :class:`Decision` per field, or for the fields ``names`` only."""
        found = []
        for name in self.defaults if names is None else names:
            origin, reason = "default", "default of MANTA"
            if name in self.given:
                origin, reason = "user", "set by the caller"
            elif name in self._inferred:
                reason = self._inferred[name][1]
                origin = "default" if _same(self[name], self.defaults[name]) else "inferred"
            found.append(Decision(f"{self.config_type.__name__}.{name}", self[name], self.defaults[name], origin, reason))  # type: ignore[arg-type]
        return found


def _same(first: Any, second: Any) -> bool:
    """Whether two settings are equal; also for tuples and arrays."""
    return bool(np.array_equal(np.asarray(first, dtype=object), np.asarray(second, dtype=object)))


class Step(ABC):
    """
    One step of a pipeline.

    Attributes
    ----------
    name : str
        Identifier, unique within a pipeline.
    title, explanation : str
        Heading of the step and what it is for, as shown in the report.
    requires, provides : tuple of str
        Entries of the state that the step reads and writes.
    labels : mapping of str to str
        Names of the entries that the step writes or changes, for the provenance graph. A list of sections shows the name of
        each section, followed by this one.
    """

    name: str = ""
    title: str = ""
    explanation: str = ""
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    labels: Mapping[str, str] = {}

    @abstractmethod
    def run(self, state: dict[str, Any], record: StepRecord, verbose: bool = True) -> None:
        """
        Do the work: write the entries ``provides`` into ``state`` and fill ``record``.

        Parameters
        ----------
        state : dict
            Entries shared by all steps.
        record : StepRecord
            Record of this step, with its name and title.
        verbose : bool
            Show progress.
        """

    def exhibits(self, state: dict[str, Any], max_points: int | None = None) -> list[Exhibit]:
        """
        Figures for the section of this step in the report (default: none).

        Parameters
        ----------
        state : dict
            State after the run.
        max_points : int, optional
            Largest number of cells per section in a map.
        """
        return []


class Pipeline:
    """
    Steps that are run in order.

    Parameters
    ----------
    steps : sequence of Step
        Steps in their order.
    inputs : sequence of str
        Entries of the state that exist before the first step.

    Raises
    ------
    ValueError
        If two steps have the same name, or a step requires an entry that no earlier step provides.
    """

    def __init__(self, steps: Sequence[Step], inputs: Sequence[str] = ("inputs",)):
        names, available = [step.name for step in steps], set(inputs)
        if len(set(names)) < len(names):
            raise ValueError(f"every step needs its own name, got {names}")
        for step in steps:
            missing = [entry for entry in step.requires if entry not in available]
            if missing:
                raise ValueError(f"step {step.name!r} requires {missing}, which no earlier step provides")
            available.update(step.provides)
        self.steps = list(steps)

    def execute(self, state: dict[str, Any], verbose: bool = True) -> list[StepRecord]:
        """
        Run all steps on a state, which is changed in place.

        Parameters
        ----------
        state : dict
            Entries that exist before the first step.
        verbose : bool
            Print the outcome of every step and show the progress of the steps.

        Returns
        -------
        list of StepRecord
            One record per step.
        """
        records, trace = [], Trace(state)
        with UsageMonitor() as monitor:
            for number, step in enumerate(self.steps, 1):
                record, watched = StepRecord(step.name, step.title, step.explanation, started=time.time()), trace.watch()
                monitor.lap()                                                           # the time to trace the step before does not count
                start = time.perf_counter()
                step.run(watched, record, verbose)
                record.seconds, record.usage = time.perf_counter() - start, monitor.lap()
                record.used, record.made = trace.note(step, watched)
                missing = [entry for entry in step.provides if entry not in state]
                if missing:
                    raise RuntimeError(f"step {step.name!r} did not provide {missing}")
                records.append(record)
                if verbose:
                    print(f"[{number}/{len(self.steps)}] {step.title}: {record.outcome} ({record.seconds:.1f} s)")
        return records


@dataclass
class PipelineRun:
    """
    Result of a pipeline with its complete history.

    Attributes
    ----------
    steps : list of Step
        Steps that were run.
    state : dict
        Everything that the steps computed, by name.
    records : list of StepRecord
        What every step did.
    environment : dict
        Versions, backend and time of the run.
    title : str
        Title of the report.
    """

    steps: list[Step]
    state: dict[str, Any]
    records: list[StepRecord]
    environment: dict[str, str] = field(default_factory=dict)
    title: str = "Pipeline"

    @property
    def checks(self) -> list[Check]:
        """Checks of all steps."""
        return [check for record in self.records for check in record.checks]

    @property
    def decisions(self) -> list[Decision]:
        """Settings of all steps."""
        return [decision for record in self.records for decision in record.decisions]

    @property
    def verdict(self) -> Literal["passed", "review", "failed"]:
        """Status of the worst check: "failed", "review", or "passed" if no sign of a failure was found."""
        found = {check.status for check in self.checks}
        return "failed" if "failed" in found else "review" if "review" in found else "passed"

    @property
    def reasons(self) -> list[str]:
        """Messages of the checks behind the verdict, failures first; empty if it is "passed"."""
        return [check.message for status in ("failed", "review") for check in self.checks if check.status == status]

    @property
    def seconds(self) -> float:
        """Run time of all steps."""
        return sum(record.seconds for record in self.records)

    @property
    def highlights(self) -> list[tuple[str, str, str]]:
        """Main numbers of the result for the head of the report: (name, value, explanation)."""
        return []

    def animation(self) -> dict[str, Any] | None:
        """Scenes of an animation for the player of the report; None if the pipeline has none."""
        return None

    def provenance(self) -> dict[str, Any]:
        """
        From which data, through which steps and with which settings the result was made.

        Returns
        -------
        dict
            Document in the PROV-JSON format of the W3C, ready for :func:`json.dump`. Data is identified by the SHA-256 of its
            content (:func:`manta.pipeline.fingerprint`), so the documents of several runs can be joined.
        """
        return provenance_document(self.records, self.environment)

    def report(self, path: str | Path, max_points: int | None = 20_000) -> Path:
        """
        Write the quality-control report, one HTML file that works offline. It needs Plotly (``manta-spatial[plotly]``).

        Parameters
        ----------
        path : str or Path
            File to write; its folder is created if needed.
        max_points : int, optional
            Largest number of cells per section in a map; None shows all of them. The animation does not depend on it.

        Returns
        -------
        Path
            The written file.
        """
        from .report import write_report

        return write_report(self, path, max_points)


def describe_environment(backend: Any) -> dict[str, str]:
    """Versions, compute backend and time, for the record of a run."""
    found = {"MANTA": __version__, "MANTA source": f"sha256:{source_fingerprint()[:16]}", "Python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "anndata"):
        found[name] = metadata.version(name)
    device = getattr(backend, "device", None)
    found["compute backend"] = backend.name + (f" ({device})" if device is not None else "")
    found["finished"] = time.strftime("%Y-%m-%d %H:%M %Z")
    return found
