"""Runtime / CPU / memory / GPU benchmark of one held-out section pair.

usage: bench.py <source> <target> <numpy|torch> <n_repeats>
One JSON per (pair, backend); the resource trace of the last repeat is kept.
"""
import json
import os
import platform
import sys

import numpy as np

import manta
from common import RAW, Sampler, load_slice, pair_config


def once(raw, backend, gpu):
    slices = [manta.Slice(coords=s.coords.copy(), X=s.X, z=s.z, name=s.name) for s in raw]
    with Sampler(gpu=gpu) as sampler:
        manta.center(slices, verbose=False)
        with sampler.stage("representation"):
            kwargs = {} if gpu else dict(nmf_kwargs=dict(device="cpu"))
            _, embeddings = manta.fit_joint_representation(slices, normalized_input=False, seed=42, nmf_solver="online",
                                                           verbose=False, **kwargs)
        with sampler.stage("domains"):
            domains = manta.DomainModel(n_domains=16, levels=(4, 8), seed=42).fit(slices, embeddings)
        cfg = pair_config()
        features = [np.concatenate(e, 1) for e in embeddings]
        with sampler.stage("rigid"):
            rigid = manta.align_rigid(slices[0].coords, slices[1].coords, *features, cfg, verbose=False)
        times = []
        with sampler.stage("nonrigid"):
            import time
            t0 = time.perf_counter()
            result = manta.align_non_rigid(
                rigid.source_transformed, slices[1].coords, domains.posteriors(0), domains.posteriors(1),
                domains.prior(), [domains.membership(level) for level in domains.levels], config=cfg, backend=backend,
                callback=lambda stage, *_: times.append((stage, time.perf_counter() - t0)), verbose=False)
            total = time.perf_counter() - t0
    image_end = max(t for stage, t in times if stage in ("image", "affine"))
    point_end = max(t for stage, t in times if stage == "point")
    split = dict(image=image_end, point=point_end - image_end, posterior=total - point_end)
    return dict(stages=sampler.summary(), split=split, accepted=bool(result.point_accepted),
                point_iterations=sum("iter" in h for h in result.history_point),
                image_evaluations=int(sum(h["nfev"] for h in result.history_image)),
                control_points=int(result.lattice.P), marks=[m[:3] for m in sampler.marks],
                theta_rms=float(np.sqrt((result.displacement() ** 2).sum(1).mean()))), sampler


def main():
    source, target, backend, repeats = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    gpu = backend == "torch"
    raw = [load_slice(source, 0.0), load_slice(target, 100.0)]
    if gpu:                                          # exclude CUDA initialisation from the first repeat
        import torch
        (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
    runs = []
    for r in range(repeats):
        run, sampler = once(raw, backend, gpu)
        runs.append(run)
        print(r, {k: round(v["wall"], 2) for k, v in run["stages"].items()}, run["split"], flush=True)
    out = dict(source=source, target=target, backend=backend, n_source=raw[0].n_cells, n_target=raw[1].n_cells,
               runs=runs, trace=sampler.rows, gpu_trace=sampler.gpu_rows, host=platform.node(),
               cores=len(os.sched_getaffinity(0)), job=os.environ.get("SLURM_JOB_ID"),
               device=torch.cuda.get_device_name(0) if gpu else platform.processor())
    folder = RAW / "bench"
    folder.mkdir(exist_ok=True)
    json.dump(out, open(folder / f"{backend}_{source}_{target}.json", "w"))


if __name__ == "__main__":
    main()
