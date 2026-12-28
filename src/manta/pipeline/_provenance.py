"""
Provenance: from which data, through which steps and with which settings a result was made.

While a pipeline runs, a :class:`Trace` notes which entries of the state every step really reads, writes and changes. Every
version of an entry is identified by the SHA-256 of its content, so the same data has the same identifier in every run. The
records of many alignments can therefore be joined: a section that takes part in two of them is one node. The result is a
document in the PROV-JSON format of the W3C (https://www.w3.org/submissions/prov-json/), which other tools can read.
"""
from __future__ import annotations

import hashlib
from collections import UserDict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from ..data import Slice

__all__ = ["Entity", "Trace", "fingerprint", "provenance_document"]

_NAMESPACE = "https://github.com/PolyRocketMatt/MANTA#"
_NOT_CONTENT = {"seconds"}                                  # run times differ between runs that give the same result


# ---------------------------------------------------------------- fingerprints
def fingerprint(value: Any) -> str:
    """
    SHA-256 of the content of an object, the same in every run and on every computer.

    Use it to find out whether data is the one that a provenance record names.

    Parameters
    ----------
    value : object
        Arrays, sparse matrices, tensors, numbers, text, containers of these, and objects with such attributes. Of an AnnData
        object, the expression (``X``, ``raw`` and ``layers``), ``obsm`` and the names of cells and genes count.

    Returns
    -------
    str
        64 hexadecimal digits.

    Raises
    ------
    TypeError
        If the content of a part cannot be read.

    Examples
    --------
    >>> fingerprint(anndata.read_h5ad("slice_75.h5ad"))
    """
    digest = hashlib.sha256()
    _feed(digest, value, ())
    return digest.hexdigest()


def _feed(digest, value: Any, parents: tuple[int, ...]) -> None:
    """Add a value to a digest, with its kind and size, so that different values never give the same bytes."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    elif isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, (pd.DataFrame, pd.Series, pd.Index)):
        value = value.to_numpy()
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes, range, slice, Path)):
        digest.update(f"{type(value).__name__}:{str(value) if isinstance(value, Path) else repr(value)};".encode())
        return
    if id(value) in parents:
        raise TypeError("cannot take the fingerprint of an object that contains itself")
    parents = (*parents, id(value))
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            digest.update(f"objects:{value.shape};".encode())
            _feed(digest, value.ravel().tolist(), parents)
            return
        array = np.ascontiguousarray(value, value.dtype.newbyteorder("<"))
        digest.update(f"array:{array.dtype.str}:{value.shape};".encode())
        digest.update(array.reshape(-1).view(np.uint8) if array.size else b"")
    elif sp.issparse(value):
        matrix = sp.csr_matrix(value)
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        index = np.int32 if max(*matrix.shape, matrix.nnz) < 2 ** 31 else np.int64
        digest.update(f"sparse:{matrix.shape};".encode())
        for part in (matrix.data, matrix.indices.astype(index, copy=False), matrix.indptr.astype(index, copy=False)):
            _feed(digest, part, parents)
    elif isinstance(value, ad.AnnData):
        raw = None if value.raw is None else dict(X=value.raw.X, genes=np.asarray(value.raw.var_names, str))
        _feed(digest, dict(X=value.X, raw=raw, layers={key: value.layers[key] for key in value.layers if key}, obsm=dict(value.obsm),
                           cells=np.asarray(value.obs_names, str), genes=np.asarray(value.var_names, str)), parents)
    elif isinstance(value, Mapping):
        entries = sorted(((str(key), entry) for key, entry in value.items() if key not in _NOT_CONTENT), key=lambda pair: pair[0])
        digest.update(f"mapping:{len(entries)};".encode())
        for key, entry in entries:
            _feed(digest, key, parents)
            _feed(digest, entry, parents)
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        digest.update(f"sequence:{len(items)};".encode())
        for item in items:
            _feed(digest, item, parents)
    elif isinstance(value, np.random.Generator):
        _feed(digest, value.bit_generator.state, parents)
    elif isinstance(value, type) or (callable(value) and hasattr(value, "__qualname__")):
        digest.update(f"name:{value.__module__}.{value.__qualname__};".encode())
    elif hasattr(value, "__dict__"):
        digest.update(f"object:{type(value).__qualname__};".encode())
        _feed(digest, vars(value), parents)
    else:
        raise TypeError(f"cannot take the fingerprint of {type(value).__name__}")


@lru_cache(maxsize=1)
def source_fingerprint() -> str:
    """SHA-256 of the source code of MANTA. The version alone does not tell apart two states of a development copy."""
    root = Path(__file__).resolve().parents[1]
    return fingerprint({path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*.py")})


# ---------------------------------------------------------------- what a step read and made
@dataclass(frozen=True)
class Entity:
    """
    One version of a piece of data.

    Attributes
    ----------
    id : str
        Entry of the state with the first digits of the fingerprint.
    entry, label, summary : str
        Name of the entry, name for a reader, and size (may be empty).
    fingerprint : str or None
        SHA-256 of the content (:func:`fingerprint`); None if it could not be read.
    """

    id: str
    entry: str
    label: str
    summary: str
    fingerprint: str | None


def _summary(value: Any) -> str:
    """Size of a value in a few words; empty for other objects."""
    if isinstance(value, Slice):
        return f"{value.n_cells:,} cells, {value.X.shape[1]:,} genes" if value.X is not None else f"{value.n_cells:,} cells"
    if isinstance(value, ad.AnnData):
        return f"{value.n_obs:,} cells, {value.n_vars:,} genes"
    if isinstance(value, np.ndarray) or sp.issparse(value):
        return " × ".join(f"{size:,}" for size in value.shape)
    if isinstance(value, (list, tuple, dict)):
        return f"{len(value):,} {'entry' if len(value) == 1 else 'entries'}"
    return ""


class _Watched(UserDict):
    """The state as a step sees it. It notes which entries the step reads before it writes them, and which it writes."""

    def __init__(self, state: dict[str, Any]):
        self.data, self.read, self.written = state, {}, {}

    def __getitem__(self, entry):
        value = self.data[entry]
        if entry not in self.written:
            self.read[entry] = True
        return value

    def __setitem__(self, entry, value):
        self.data[entry] = value
        self.written[entry] = True


class Trace:
    """
    Follows the entries of a state through the steps of a pipeline.

    The entry ``names`` labels the sections and is not followed itself.

    Parameters
    ----------
    state : dict
        State before the first step.
    """

    def __init__(self, state: dict[str, Any]):
        self.state = state
        self._latest: dict[str, list[Entity]] = {}
        for entry in state:
            if entry != "names":
                self._latest[entry] = self._describe(entry, "", None)

    def watch(self) -> _Watched:
        """The state to hand to the next step."""
        return _Watched(self.state)

    def _describe(self, entry: str, label: str, step: str | None) -> list[Entity]:
        """The current version of an entry; a list of sections gives one entity per section."""
        value, names = self.state[entry], self.state.get("names")
        sections = isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(item, (Slice, ad.AnnData)) for item in value)
        found = []
        for i, item in enumerate(value if sections else [value]):
            try:
                digest = fingerprint(item)
            except Exception:                                                               # an unknown kind of data must not end the alignment
                digest = None
            name = (names[i] if names and i < len(names) else f"section {i + 1}") if sections else ""
            text = ", ".join(filter(None, (name, label))) or entry.replace("_", " ").capitalize()
            found.append(Entity(f"{entry}-{digest[:12] if digest else f'{step}-{i}'}", entry, text, _summary(item), digest))
        return found

    def note(self, step: Any, watched: _Watched) -> tuple[list[Entity], list[Entity]]:
        """What a step used, and the new versions that it made: entries that it wrote, or that it read and changed in place."""
        read = [entry for entry in self.state if entry in watched.read and entry in self._latest]
        used, made = [entity for entry in read for entity in self._latest[entry]], []
        for entry in [entry for entry in self.state if entry in watched.written or entry in read]:
            former = self._latest.get(entry, [])
            label = step.labels.get(entry, "") or (former[0].label if len(former) == 1 else "")
            now, known = self._describe(entry, label, step.name), {entity.fingerprint for entity in former}
            new = [entity for entity in now if entity.fingerprint not in known or (entity.fingerprint is None and entry in watched.written)]
            made += new
            if new:
                self._latest[entry] = [entity if entity in new else next(old for old in former if old.fingerprint == entity.fingerprint) for entity in now]
        return used, made


# ---------------------------------------------------------------- document
def _plain(value: Any) -> Any:
    """Value of a setting as PROV-JSON allows it: a number, a text, or a list of these."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return "none" if value is None else value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) if not isinstance(item, (list, tuple, np.ndarray)) else str(item) for item in value]
    return value.__name__ if isinstance(value, type) else str(value)


def _time(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds")


def _entity(entity: Entity) -> dict[str, Any]:
    known = {"manta:fingerprint": f"sha256:{entity.fingerprint}"} if entity.fingerprint else {}
    return {"prov:label": entity.label, "manta:entry": entity.entry} | ({"manta:summary": entity.summary} if entity.summary else {}) | known


def provenance_document(records: Sequence[Any], environment: Mapping[str, str]) -> dict[str, Any]:
    """
    Provenance of a run in the PROV-JSON format.

    Steps are activities. Everything that they read or made is an entity, and MANTA with the versions of its libraries is the
    agent. Every activity holds all settings, those chosen by a rule or by the caller with the reason, the alternatives that
    were tested, and the checks.

    Parameters
    ----------
    records : list of StepRecord
        Steps in the order in which they ran.
    environment : mapping
        Versions and compute backend.

    Returns
    -------
    dict
        Ready for :func:`json.dump`.
    """
    document: dict[str, Any] = {"prefix": {"manta": _NAMESPACE}, "entity": {}, "activity": {}, "agent": {}, "used": {}, "wasGeneratedBy": {},
                                "wasAssociatedWith": {}}
    agent = f"manta:software-{fingerprint(dict(environment) | dict(finished=None))[:12]}"
    document["agent"][agent] = {"prov:type": {"$": "prov:SoftwareAgent", "type": "prov:QUALIFIED_NAME"}, "prov:label": f"MANTA {environment.get('MANTA', '')}".strip(),
                                **{f"manta:{name.replace(' ', '_')}": value for name, value in environment.items() if name != "finished"}}
    for record in records:
        activity = f"manta:{record.name}-{fingerprint([record.name, record.started, [entity.id for entity in (*record.used, *record.made)]])[:12]}"
        chosen = [decision for decision in record.decisions if decision.origin != "default"]
        document["activity"][activity] = {
            "prov:startTime": _time(record.started), "prov:endTime": _time(record.started + record.seconds), "prov:label": record.title,
            "manta:step": record.name, "manta:outcome": record.outcome, "manta:seconds": round(record.seconds, 3),
            **{f"manta:setting.{decision.setting.replace(' ', '_')}": _plain(decision.value) for decision in record.decisions},
            **({"manta:chosen": [f"{decision.setting} (rule): {decision.reason}" if decision.origin == "inferred" else f"{decision.setting} (caller)" for decision in chosen]}
               if chosen else {}),
            **{f"manta:tested.{stage.title.replace(' ', '_')}": [f"{option.label}{': ' + option.detail if option.detail else ''} ({'used' if option.taken else 'not used'})"
                                                                 for option in stage.options] for stage in record.stages},
            **({"manta:check": [f"{check.name}: {check.status}, {check.message}" for check in record.checks]} if record.checks else {})}
        document["wasAssociatedWith"][f"_:a{len(document['wasAssociatedWith'])}"] = {"prov:activity": activity, "prov:agent": agent}
        for entity in record.used:
            document["entity"].setdefault(f"manta:{entity.id}", _entity(entity))
            document["used"][f"_:u{len(document['used'])}"] = {"prov:activity": activity, "prov:entity": f"manta:{entity.id}"}
        for entity in record.made:
            document["entity"].setdefault(f"manta:{entity.id}", _entity(entity))
            document["wasGeneratedBy"][f"_:g{len(document['wasGeneratedBy'])}"] = {"prov:entity": f"manta:{entity.id}", "prov:activity": activity}
    return document
