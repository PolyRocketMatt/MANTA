"""
Use of the processor, the memory and the GPU while a pipeline runs.

A thread reads the counters of this process several times per second. It never stops a pipeline: what a computer cannot
measure is left out.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

__all__ = ["Usage", "UsageMonitor", "usage_curves"]

_GB = 1e9


@dataclass
class Usage:
    """
    What a step used, in short consecutive intervals.

    Attributes
    ----------
    seconds : (n,) array
        End of every interval, counted from the start of the step.
    cpu : (n,) array
        Processor cores in use, averaged over the interval: 1 is one core at full load.
    memory : (n,) array or None
        Main memory held by the process in GB; None if the system does not tell.
    gpu : (n,) array or None
        Share of the time in which the GPU was busy, in percent. It is 0 while this process holds no memory on a GPU, and
        includes other programs on the same GPU afterwards. None without a GPU, or without the package ``nvidia-ml-py``.
    gpu_memory : (n,) array or None
        Memory that PyTorch holds on the GPUs for this process, in GB; None without a GPU.
    cores : int
        Cores that the process may use.
    """

    seconds: np.ndarray
    cpu: np.ndarray
    memory: np.ndarray | None
    gpu: np.ndarray | None
    gpu_memory: np.ndarray | None
    cores: int


def _memory_reader() -> Callable[[], float] | None:
    """Function that returns the main memory of this process in bytes."""
    counters = Path("/proc/self/statm")
    if counters.exists():
        page = os.sysconf("SC_PAGE_SIZE")
        return lambda: int(counters.read_text().split()[1]) * page
    try:
        import psutil
    except ImportError:
        return None
    return lambda: psutil.Process().memory_info().rss


def _gpu_readers() -> tuple[Callable[[], float] | None, Callable[[], float] | None]:
    """Functions that return the load in percent and the memory in bytes on all GPUs that PyTorch sees. They do not start CUDA."""
    if not torch.cuda.is_available():
        return None, None
    devices = range(torch.cuda.device_count())

    def load() -> float:
        return max((torch.cuda.utilization(device) for device in devices if torch.cuda.memory_reserved(device)), default=0.0)

    def memory() -> float:
        return sum(torch.cuda.memory_reserved(device) for device in devices)

    try:
        torch.cuda.utilization(0)
    except Exception:                                                                       # package, driver or permission is missing
        return None, memory
    return load, memory


class UsageMonitor:
    """
    Records the use of the computer while it is active, and hands it over lap by lap.

    Parameters
    ----------
    interval : float
        Seconds between two readings.
    limit : int
        Largest number of intervals per lap. If there are more, neighbours are joined and the readings become less frequent.

    Examples
    --------
    >>> with UsageMonitor() as monitor:
    ...     first_step()
    ...     first = monitor.lap()
    ...     second_step()
    ...     second = monitor.lap()
    """

    def __init__(self, interval: float = 0.1, limit: int = 2000):
        self.interval, self.limit = interval, limit
        self.cores = os.process_cpu_count() or 1
        self._memory, (self._gpu, self._gpu_memory) = _memory_reader(), _gpu_readers()
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._thread = threading.Thread(target=self._watch, name="manta-usage", daemon=True)

    def __enter__(self) -> UsageMonitor:
        self._begin()
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thread.join()

    def _begin(self) -> None:
        self._start = self._last = time.perf_counter()
        self._cpu, self._wait, self._rows = time.process_time(), self.interval, []

    def _watch(self) -> None:
        while not self._stop.wait(self._wait):
            with self._lock:
                self._read()

    def _read(self) -> None:
        """Add the interval since the last reading: end, length, processor time, memory, load and memory of the GPU."""
        now, cpu = time.perf_counter(), time.process_time()
        row = [now - self._start, now - self._last, cpu - self._cpu]
        for reader in (self._memory, self._gpu, self._gpu_memory):
            try:
                row.append(np.nan if reader is None else float(reader()))
            except Exception:                                                               # a failed reading must not end the alignment
                row.append(np.nan)
        self._rows.append(row)
        self._last, self._cpu = now, cpu
        if len(self._rows) >= self.limit:
            first, second = np.array(self._rows[:len(self._rows) // 2 * 2]).reshape(-1, 2, 6).transpose(1, 0, 2)
            length = first[:, 1] + second[:, 1]
            load = (first[:, 4] * first[:, 1] + second[:, 4] * second[:, 1]) / length
            joined = np.c_[second[:, 0], length, first[:, 2] + second[:, 2], np.fmax(first[:, 3], second[:, 3]), load, np.fmax(first[:, 5], second[:, 5])]
            self._rows = [*joined.tolist(), *self._rows[len(self._rows) // 2 * 2:]]
            self._wait *= 2

    def lap(self) -> Usage:
        """The use since the start or the last lap."""
        with self._lock:
            self._read()
            end, length, cpu, memory, gpu, gpu_memory = np.array(self._rows).T
            self._begin()
        return Usage(end, cpu / np.maximum(length, 1e-9), None if self._memory is None else memory / _GB, None if self._gpu is None else gpu,
                     None if self._gpu_memory is None else gpu_memory / _GB, self.cores)


def usage_curves(records: Sequence[Any], bins: int = 600) -> dict[str, Any] | None:
    """
    Use of all steps on one time axis, for the report; None if it was not recorded.

    Parameters
    ----------
    records : list of StepRecord
        Steps in the order in which they ran.
    bins : int
        Largest number of intervals, all of the same length.

    Returns
    -------
    dict
        ``interval`` in seconds, ``cores`` that were available, and the lists ``cpu``, ``memory``, ``gpu`` and ``gpu_memory`` as in
        :class:`Usage`. Loads are averages over an interval, memories the largest value in it.
    """
    laps = [record.usage for record in records]
    if not laps or any(lap is None for lap in laps):
        return None
    offsets = np.cumsum([0.0, *(record.seconds for record in records)])
    ends = np.concatenate([offset + np.minimum(lap.seconds, record.seconds) for offset, lap, record in zip(offsets, laps, records)])
    n, total = min(bins, len(ends)), max(offsets[-1], 1e-9)
    edges, starts = np.linspace(0, total, n + 1), np.r_[0.0, ends[:-1]]
    first = np.minimum(np.searchsorted(ends, edges[:-1], side="right"), len(ends) - 1)
    last = np.clip(np.searchsorted(ends, edges[1:], side="left"), first, len(ends) - 1)

    def curve(name: str, mean: bool) -> list[float] | None:
        parts = [getattr(lap, name) for lap in laps]
        if any(part is None for part in parts):
            return None
        values = np.nan_to_num(np.concatenate(parts))
        if mean:
            area = np.interp(edges, np.r_[0.0, ends], np.r_[0.0, np.cumsum(values * (ends - starts))])
            values = np.diff(area) / (total / n)
        else:
            values = np.array([values[a:b + 1].max() for a, b in zip(first, last)])
        return np.round(values, 3).tolist()

    return dict(interval=total / n, cores=laps[0].cores, cpu=curve("cpu", True), memory=curve("memory", False), gpu=curve("gpu", True),
                gpu_memory=curve("gpu_memory", False))
