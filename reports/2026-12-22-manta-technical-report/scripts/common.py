"""Shared helpers of the report scripts: paths, data loading and a resource sampler."""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import anndata as ad
import numpy as np
import psutil

import manta

BASE = Path("/data/groups/vib.ai/dmitry.kobak/mkovacic")
DATA = BASE / "datasets/mouse-brain-zhang"
RAW = BASE / "deliverables/manta_technical_report"
REPORT = Path(__file__).resolve().parents[1]
Z_SPACING = 100.0


def load_slice(k: int, z: float = 0.0) -> "manta.Slice":
    adata = ad.read_h5ad(DATA / f"slice_{k}.h5ad")
    adata.obsm["spatial"] = np.asarray(adata.obsm["X_spatial_coords"], float)
    return manta.Slice.from_anndata(adata, "spatial", z, name=f"slice_{k}")


def pair_config(**kwargs) -> "manta.PairwiseConfig":
    """Configuration of the project notebooks (bin sizes in um, point-stage budget)."""
    settings = dict(scales=(1000.0, 500.0, 250.0), point_max_iter=25)
    settings.update(kwargs)
    return manta.PairwiseConfig(**settings)


class Sampler:
    """Samples CPU use (cores), resident memory and, with ``gpu``, GPU utilisation / memory at a fixed interval."""

    def __init__(self, interval: float = 0.05, gpu: bool = False):
        self.interval, self.gpu = interval, gpu
        self.process = psutil.Process()
        self.rows, self.gpu_rows, self.marks = [], [], []
        self._stop = threading.Event()

    def __enter__(self):
        self.t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if self.gpu:
            device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            self._smi = subprocess.Popen(
                ["nvidia-smi", "-i", device, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                 "-lms", "100"], stdout=subprocess.PIPE, text=True)
            self._gpu_thread = threading.Thread(target=self._run_gpu, daemon=True)
            self._gpu_thread.start()
        return self

    def _run(self):
        last_t, last_c = time.perf_counter(), sum(self.process.cpu_times()[:2])
        while not self._stop.wait(self.interval):
            t, c = time.perf_counter(), sum(self.process.cpu_times()[:2])
            self.rows.append((t - self.t0, (c - last_c) / max(t - last_t, 1e-9), self.process.memory_info().rss / 2**30))
            last_t, last_c = t, c

    def _run_gpu(self):
        for line in self._smi.stdout:
            try:
                util, mem = (float(v) for v in line.split(","))
            except ValueError:
                continue
            self.gpu_rows.append((time.perf_counter() - self.t0, util, mem / 1024))

    def stage(self, name: str):
        return _Stage(self, name)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        if self.gpu:
            self._smi.terminate()

    def summary(self) -> dict:
        """Wall time, mean cores and peak resident memory per stage."""
        rows = np.asarray(self.rows)
        out = {}
        for name, start, end, cpu in self.marks:
            inside = rows[(rows[:, 0] >= start) & (rows[:, 0] <= end)] if len(rows) else np.empty((0, 3))
            out[name] = dict(wall=end - start, cpu=cpu, cores=cpu / max(end - start, 1e-9),
                             peak_rss=float(inside[:, 2].max()) if len(inside) else float("nan"))
        return out


class _Stage:
    def __init__(self, sampler, name):
        self.sampler, self.name = sampler, name

    def __enter__(self):
        self.start = time.perf_counter() - self.sampler.t0
        self.cpu = sum(self.sampler.process.cpu_times()[:2])

    def __exit__(self, *exc):
        cpu = sum(self.sampler.process.cpu_times()[:2]) - self.cpu
        self.sampler.marks.append((self.name, self.start, time.perf_counter() - self.sampler.t0, cpu))
