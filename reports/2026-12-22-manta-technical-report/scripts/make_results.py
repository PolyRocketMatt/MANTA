"""Write every number and result table used in the text to generated/*.tex."""
import json
import pickle
import re
from pathlib import Path

import numpy as np

import manta
from common import RAW, REPORT, pair_config
from manta.core.graph import median_spacing
from make_figures import bench, stage_times

OUT, macros = REPORT / "generated", {}
load = lambda name: json.load(open(RAW / f"{name}.json"))


def put(name, value, fmt="{:.0f}"):
    assert re.fullmatch("[A-Za-z]+", name) and name not in macros, name
    macros[name] = value if isinstance(value, str) else "\\num{" + fmt.format(value) + "}"


def table(name, rows):
    (OUT / f"{name}.tex").write_text("".join(" & ".join(r) + r" \\" + "\n" for r in rows))


num = lambda v, f="{:.0f}": "\\num{" + f.format(v) + "}"
rng = lambda lo, hi, f="{:.0f}": f"{num(lo, f)}--{num(hi, f)}"

# ---- data -------------------------------------------------------------------------------------------------------------
sizes = {int(k): v for k, v in load("slice_sizes").items()}
put("nSections", len(sizes)), put("firstSection", min(sizes)), put("lastSection", max(sizes))
put("nGenes", sizes[75][1]), put("nCellsA", sizes[75][0]), put("nCellsB", sizes[76][0])
put("minCells", min(v[0] for v in sizes.values())), put("maxCells", max(v[0] for v in sizes.values()))
put("stackCells", sum(sizes[k][0] for k in range(71, 81)))

# ---- worked example ---------------------------------------------------------------------------------------------------
d = pickle.load(open(RAW / "pair_75_76.pkl", "rb"))
res, ref, rigid, cfg = d["result"], d["reference"], d["rigid"], d["config"]
src, tgt = res.source_coords, res.target_coords
extent = float((np.r_[src, tgt].max(0) - np.r_[src, tgt].min(0)).max())
sA = median_spacing(src)
put("spacingA", sA, "{:.1f}"), put("spacingB", median_spacing(tgt), "{:.1f}"), put("extentMM", extent / 1e3, "{:.2f}"), put("extentUM", extent)
put("rotDeg", d["angle"]), put("shiftX", d["shift"][0]), put("shiftY", d["shift"][1])
angle = lambda r: float(np.degrees(np.arctan2(r.R[1, 0], r.R[0, 0])))
ref_rigid = ref
put("rigidAngle", angle(rigid), "{:.1f}"), put("rigidRefAngle", angle(ref_rigid), "{:.1f}")
put("rigidResidual", abs(angle(rigid) + d["angle"] - angle(ref_rigid)), "{:.1f}")
moved = rigid.source_transformed - ref_rigid.source_transformed
put("rigidCellDiff", np.median(np.linalg.norm(moved, axis=1)))
hist = lambda r: next(getattr(r, k) for k in ("history", "levels", "diagnostics") if getattr(r, k, None))
rows = []
for a, b in zip(hist(rigid), hist(ref_rigid)):
    size = a.get("bin_size", a.get("scale", a.get("voxel_size")))
    m = lambda h: (h.get("n_matches", h.get("matches")), h.get("n_inliers", h.get("inliers")))
    rows.append([num(size), num(size * cfg.fold_threshold), *(num(v) for v in m(a)), *(num(v) for v in m(b))])
table("rigid_levels", rows)

rows = []
for i, h in enumerate(res.history_image):
    mesh = f"{num(h['mesh_shape'][0])}\\,$\\times$\\,{num(h['mesh_shape'][1])}" if "mesh_shape" in h else "--"
    rows.append([str(i + 1), "affine" if h["level"] == -1 else "B-spline", num(h["sigma"], "{:.1f}"), num(h["K"]), num(h["P"]), mesh,
                 num(np.sqrt(h["tau2"]), "{:.3f}"), num(h["nfev"])])
table("levels", rows)
put("imageLevels", len(res.history_image)), put("sigmaCoarse", res.history_image[0]["sigma"]), put("sigmaFine", res.history_image[-1]["sigma"])
put("sigmaFineSpacings", res.history_image[-1]["sigma"] / sA, "{:.1f}")
pts = [h for h in res.history_point if "iter" in h]
gate = res.history_point[-1]
put("emIterations", len(pts)), put("emSigmaFirst", pts[0]["sigma"], "{:.1f}"), put("emSigmaLast", pts[-1]["sigma"], "{:.1f}")
put("emSigmaInit", cfg.point_sigma_start * sA, "{:.1f}")
put("emOutlier", 100 * res.w, "{:.1f}"), put("emNu", res.nu, "{:.2f}"), put("emAlphaFirst", pts[0]["alpha"]), put("emAlphaLast", pts[-1]["alpha"], "{:.1f}")
put("emAlphaRatio", pts[0]["alpha"] / pts[-1]["alpha"]), put("emChange", pts[-1]["change"], "{:.1f}"), put("emTolerance", cfg.point_tol * sA, "{:.2f}")
put("emMinDet", min(p["min_detJ"] for p in pts), "{:.2f}"), put("emNeighbours", pts[-1]["k"]), put("emGain", res.score, "{:.2f}")
put("gateA", gate["gate_eA"]), put("gateB", gate["gate_eB"]), put("gateRatio", gate["gate_eB"] / gate["gate_eA"], "{:.2f}")
put("latticeP", res.lattice.P), put("latticeShape", f"${res.lattice.shape[0]}\\times{res.lattice.shape[1]}$"), put("latticeH", res.lattice.h)
put("postDof", res.dof), put("postParams", 2 * res.post_lattice.P), put("postDeff", res.deff, "{:.1f}"), put("postClipped", 100 * res.clipped_information, "{:.1f}")
put("postSdMedian", np.median(res.disp_sd), "{:.1f}"), put("postSdHigh", np.percentile(res.disp_sd, 95), "{:.1f}")
disp = np.linalg.norm(res.transform() - src, axis=1)
put("dispMedian", np.median(disp)), put("dispHigh", np.percentile(disp, 95))
det = res.lattice.jacobian_det(src, res.theta)
put("detLow", det.min(), "{:.2f}"), put("detHigh", det.max(), "{:.2f}")
put("supportLow", 100 * np.mean(res.support < 0.2), "{:.1f}"), put("outlierHigh", 100 * np.mean(res.outlier_prob > 0.5), "{:.1f}")
put("entropyMedian", np.median(res.entropy), "{:.1f}"), put("entropyCells", np.exp(np.median(res.entropy)))
step = [s for s in d["snapshots"] if s[0] == "point"][-1]
image = [s for s in d["snapshots"] if s[0] == "image"][-1]
put("pointStep", np.median(np.linalg.norm(res.lattice.displacement(src, res.theta) - image[2].displacement(src, image[3]), axis=1)), "{:.0f}")
print("timings", d["timings"])

# ---- domains -------------------------------------------------------------------------------------------------------------
p = load("potts")
for key, v in zip(("agreeNone", "agreeDiffusion", "agreePotts"), p["agreement"]):
    put(key, 100 * v, "{:.0f}")
put("pottsChanged", 100 * p["changed"], "{:.1f}")

# ---- evaluation ----------------------------------------------------------------------------------------------------------
e = load("eval_pair")
rows = []
for key, label in (("perturbed input", "rotated and shifted input"), ("rigid", "rigid"), ("affine", "image stage, affine level"), ("stage A", "image stage, all levels"),
                   ("stage B", "point stage (final)")):
    v = e[key]
    rows.append([label, num(100 * v["region"], "{:.1f}"), num(100 * v["subclass"], "{:.1f}"), num(v["ccf_median"]), rng(v["ccf_p25"], v["ccf_p75"])])
rows.append(["\\midrule original section, centred", *(num(100 * e["centred input"][k], "{:.1f}") for k in ("region", "subclass")), num(e["centred input"]["ccf_median"]),
             rng(e["centred input"]["ccf_p25"], e["centred input"]["ccf_p75"])])
rows.append(["original section, final", *(num(100 * e["final (unperturbed)"][k], "{:.1f}") for k in ("region", "subclass")), num(e["final (unperturbed)"]["ccf_median"]),
             rng(e["final (unperturbed)"]["ccf_p25"], e["final (unperturbed)"]["ccf_p75"])])
table("evaluation", rows)
for tag, key in (("Input", "centred input"), ("Rigid", "rigid"), ("Affine", "affine"), ("Image", "stage A"), ("Final", "stage B")):
    put(f"eval{tag}Region", 100 * e[key]["region"], "{:.1f}"), put(f"eval{tag}Ccf", e[key]["ccf_median"])
put("startDiffMedian", e["difference to unperturbed"]["median"], "{:.1f}"), put("startDiffHigh", e["difference to unperturbed"]["p95"], "{:.1f}")

# ---- rigid sweep -----------------------------------------------------------------------------------------------------------
sweep, rows = load("rigid_sweep"), []
for tol in (0.1, 0.5):
    a = np.array([r["net_angle"] for r in sweep if r["tolerance"] == tol])
    a = (a + 180) % 360 - 180
    rows.append([f"${tol}\\,b$", num(len(a)), num(np.median(a), "{:.1f}"), f"[{num(np.percentile(a, 25), '{:.1f}')}, {num(np.percentile(a, 75), '{:.1f}')}]",
                 num(np.abs(a).max(), "{:.1f}"), num(100 * np.mean(np.abs(a) <= 2))])
    tag = {0.1: "Tight", 0.5: "Loose"}[tol]
    put(f"sweep{tag}Max", np.abs(a).max(), "{:.0f}"), put(f"sweep{tag}Within", 100 * np.mean(np.abs(a) <= 2)), put(f"sweep{tag}Median", np.median(np.abs(a)), "{:.1f}")
put("sweepRuns", len(a)), put("sweepAngles", len({r["angle"] for r in sweep})), put("sweepSeeds", len({r["seed"] for r in sweep}))
table("rigid_sweep", rows)

# ---- known deformation -----------------------------------------------------------------------------------------------------
warp, rows = [r for s in (0, 1, 2) for r in load(f"known_warp_{s}")], []
for a in sorted({r["amplitude"] for r in warp}):
    own = [r for r in warp if r["amplitude"] == a]
    span = lambda k, f="{:.0f}", c=1: f"{num(c * np.mean([r[k] for r in own]), f)} & {rng(c * min(r[k] for r in own), c * max(r[k] for r in own), f)}"
    rows.append([num(a), num(np.mean([r["rigid_50"] for r in own])), span("manta_50"), span("manta_95"), num(np.mean([r["sd_median"] for r in own]), "{:.1f}"), span("within_2sd", c=100)])
    tag = {0: "Zero", 25: "A", 50: "B", 100: "C", 200: "D"}[int(a)]
    put(f"warp{tag}Error", np.mean([r["manta_50"] for r in own])), put(f"warp{tag}Rigid", np.mean([r["rigid_50"] for r in own]))
    put(f"warp{tag}High", np.mean([r["manta_95"] for r in own])), put(f"warp{tag}Cover", 100 * np.mean([r["within_2sd"] for r in own]))
table("known_warp", rows)
put("warpSpacing", median_spacing(np.load(RAW / "known_warp_example.npz")["target"]), "{:.1f}")
ranks = load("sd_ranking")
put("rankLow", min(r["spearman"] for r in ranks), "{:.2f}"), put("rankHigh", max(r["spearman"] for r in ranks), "{:.2f}")
ratio = [r["median_error_by_sd_quarter"][3] / r["median_error_by_sd_quarter"][0] for r in ranks]
put("rankRatioLow", min(ratio), "{:.1f}"), put("rankRatioHigh", max(ratio), "{:.1f}")
put("coverLow", 100 * min(r["within_2sd"] for r in warp)), put("coverHigh", 100 * max(r["within_2sd"] for r in warp))
put("zLow", min(r["z_std"] for r in warp), "{:.1f}"), put("zHigh", max(r["z_std"] for r in warp), "{:.1f}")

# ---- stack -----------------------------------------------------------------------------------------------------------------
s, plain = (pickle.load(open(RAW / f"stack_{m}.pkl", "rb")) for m in ("common_frame", "reconstruct"))
mean = lambda x, k: float(np.nanmean(x[f"loso_{k}"]["excess"])) * 1e3
rows = []
for x, key, label in ((s, "centred", "centred sections"), (s, "start", "chain of rigid transforms"), (s, "aligned", "assembled stack")):
    v = x[f"loso_{key}"]["excess"][1:-1] * 1e3
    rows.append([label, num(np.mean(v)), rng(v.min(), v.max())])
table("stack_common", rows)
rows = []
for key, label in (("centred", "centred sections"), ("aligned", "assembled stack")):
    v = plain[f"loso_{key}"]["excess"][1:-1] * 1e3
    rows.append([label, num(np.mean(v)), rng(v.min(), v.max())])
table("stack_plain", rows)
s_points = np.concatenate(s["start"])
s_extent = float((s_points.max(0) - s_points.min(0)).max())
put("losoCentred", mean(s, "centred")), put("losoChain", mean(s, "start")), put("losoAligned", mean(s, "aligned"))
put("losoGain", 100 * (1 - mean(s, "aligned") / mean(s, "centred"))), put("losoPlainCentred", mean(plain, "centred")), put("losoPlainAligned", mean(plain, "aligned"))
put("losoPlainGain", 100 * (1 - mean(plain, "aligned") / mean(plain, "centred")))
put("losoImproved", sum(s["loso_aligned"]["excess"][1:-1] < s["loso_centred"]["excess"][1:-1])), put("losoSections", len(s["z"]) - 2)
put("stackSmooth", 100 * s["smoothness"]["smooth_fraction"]), put("sensStackScale", 0.05 * s_extent), put("stackSections", len(s["z"])), put("stackPairs", len(s["tau"])), put("stackThin", s["z"][1] - s["z"][0])
low = lambda x: sum(v < 0.5 for v in x["tau"].values())
put("tauLow", low(s)), put("tauLowPlain", low(plain))
put("tauMin", min(s["tau"].values()), "{:.2f}")
ic = lambda x: float(np.median([r["inverse_consistency_um"] for r in x["table"]]))
put("inverseCommon", ic(s)), put("inversePlain", ic(plain)), put("stackSeconds", s["seconds"] / 60, "{:.0f}")
rejected = sum(not r["point_accepted"] for r in s["table"])
put("stackRejected", rejected)
put("chainMaxAngle", np.abs(s["angles"]).max(), "{:.1f}")
rms = lambda f: [float(np.sqrt((s["lattice"].displacement(c, t) ** 2).sum(1).mean())) for c, t in zip(s["start"], s[f])]
put("uRms", np.mean(rms("u"))), put("uRmsMin", min(rms("u"))), put("uRmsMax", max(rms("u"))), put("mRms", np.mean(rms("M")))
put("stackSd", np.median(np.concatenate(s["sd"])), "{:.1f}"), put("stackLatticeP", s["lattice"].P)
frame = load("stack_frame_check")
put("frameIn", frame["input"], "{:.1f}"), put("frameOut", frame["reconstructed"], "{:.1f}")

# ---- implementation checks --------------------------------------------------------------------------------------------------
c = load("checks")
sci = lambda v: "\\num{" + f"{v:.1e}" + "}"
put("checkMesh", 100 * c["mesh_relative_error"], "{:.2f}"), put("checkRefine", sci(c["refinement_max_error"]))
g = c["gradient_without_centre"]
put("checkGradient", sci(abs(g["analytic"] / g["numeric"] - 1)))

# ---- benchmark --------------------------------------------------------------------------------------------------------------
cpu, gpu, rows = bench("numpy"), bench("torch"), []
for a, b in zip(cpu, gpu):
    assert (a["source"], a["target"]) == (b["source"], b["target"])
    ta, tb = stage_times(a)["total"], stage_times(b)["total"]
    peak = lambda r: max(v["peak_rss"] for run in r["runs"] for v in run["stages"].values())
    rows.append([f"{a['source']}/{a['target']}", num(a["n_source"] + a["n_target"]), num(a["runs"][0]["control_points"]), num(np.median([r["image_evaluations"] for r in a["runs"]])),
                 num(ta[0], "{:.1f}"), rng(ta[1], ta[2], "{:.1f}"), num(tb[0], "{:.1f}"), rng(tb[1], tb[2], "{:.1f}"), num(ta[0] / tb[0], "{:.1f}"),
                 num(peak(a), "{:.1f}"), num(max(m for _, _, m in b["gpu_trace"]), "{:.1f}")])
table("benchmark", rows)
speed = [stage_times(a)["total"][0] / stage_times(b)["total"][0] for a, b in zip(cpu, gpu)]
n = lambda r: r["n_source"] + r["n_target"]
put("benchPairs", len(cpu)), put("benchRepeats", len(cpu[0]["runs"])), put("benchMin", n(cpu[0])), put("benchMax", n(cpu[-1]))
put("cpuSmall", stage_times(cpu[0])["total"][0]), put("cpuLarge", stage_times(cpu[-1])["total"][0])
put("gpuSmall", stage_times(gpu[0])["total"][0]), put("gpuLarge", stage_times(gpu[-1])["total"][0])
put("speedLow", min(speed), "{:.1f}"), put("speedHigh", max(speed), "{:.1f}")
put("benchGrowthCells", n(cpu[-1]) / n(cpu[0]), "{:.1f}"), put("benchGrowthTime", stage_times(cpu[-1])["total"][0] / stage_times(cpu[0])["total"][0], "{:.1f}")
peaks = lambda rs: [max(v["peak_rss"] for run in r["runs"] for v in run["stages"].values()) for r in rs]
put("cpuPeak", max(peaks(cpu)), "{:.1f}"), put("gpuHostPeak", max(peaks(gpu)), "{:.1f}"), put("gpuMemory", max(m for r in gpu for _, _, m in r["gpu_trace"]), "{:.1f}")
large = cpu[-1]["runs"]
cores = lambda rs, st: np.median([r["stages"][st]["cores"] for r in rs])
for st, tag in (("representation", "Representation"), ("domains", "Domains"), ("nonrigid", "Nonrigid")):
    put(f"cores{tag}", cores(large, st), "{:.1f}")
split = lambda r, st: stage_times(r)[st][0]
for st, tag in (("image", "Image"), ("point", "Point"), ("posterior", "Posterior")):
    put(f"cpu{tag}", split(cpu[-1], st), "{:.1f}"), put(f"gpu{tag}", split(gpu[-1], st), "{:.1f}")
put("cpuFieldShare", 100 * sum(split(cpu[-1], k) for k in ("image", "point", "posterior")) / stage_times(cpu[-1])["total"][0])
put("latticeSmall", cpu[0]["runs"][0]["control_points"]), put("latticeLarge", cpu[-1]["runs"][0]["control_points"])
diff = [abs(a["runs"][0]["theta_rms"] / b["runs"][0]["theta_rms"] - 1) for a, b in zip(cpu, gpu)]
put("backendDiff", sci(max(diff)))
put("warmExtra", max(b["runs"][0]["stages"]["nonrigid"]["wall"] - np.median([r["stages"]["nonrigid"]["wall"] for r in b["runs"][1:]]) for b in gpu), "{:.0f}")
for r in cpu:
    print(r["source"], n(r), "P", r["runs"][0]["control_points"], "evals", [x["image_evaluations"] for x in r["runs"]], "image s", round(split(r, "image"), 1))

# ---- rigid stages, provenance ----------------------------------------------------------------------------------------------
stages = load("rigid_stages")
ideal = angle(ref_rigid) - d["angle"]
put("rigidTightAccepted", stages["0.1"][0]["accepted"]), put("rigidTightMatches", stages["0.1"][0]["matches"])
put("rigidWideAccepted", stages["0.5"][0]["accepted"]), put("rigidWideMatches", stages["0.5"][0]["matches"])
put("rigidWideFirst", max(abs(r["angle"] - ideal) for r in stages["0.5"]), "{:.1f}")
put("refAmplitude", cfg.deformation_scale * extent)
levels = {tuple(r["pair"]): r["levels"] for r in load("level_check")}
put("benchLevelsSmall", levels[59, 60]), put("benchLevelsLarge", levels[83, 84]), put("benchCellsBelow", n(cpu[5])), put("benchCellsAbove", n(cpu[6]))
put("cpuHost", cpu[0]["host"].split(".")[0]), put("gpuHost", gpu[0]["host"].split(".")[0]), put("gpuDevice", gpu[0]["device"])
put("threadsPerRun", 8)
import importlib.metadata as md
import platform
versions = ", ".join(f"{label} {md.version(pkg)}" for label, pkg in (("NumPy", "numpy"), ("SciPy", "scipy"), ("scikit-learn", "scikit-learn"), ("PyTorch", "torch"), ("anndata", "anndata"), ("Matplotlib", "matplotlib")))
(OUT / "environment.tex").write_text(f"Python {platform.python_version()}, {versions}")
jobs = {}
for f in sorted((RAW / "logs").glob("manta-doc-85a6-*.out")):
    name, job = re.match(r"manta-doc-85a6-(.+)-(\d+)(?:_\d+)?\.out", f.name).groups()
    if job not in ("1535314", "1535324", "1535325", "1535326", "1535327", "1535328"):      # cancelled and resubmitted
        jobs.setdefault(name, set()).add(job)
use = dict(pair="worked example", eval2="atlas evaluation", rigid="rigid sweep", warp="known deformations", checks="checks", frame="frame test", bench="CPU benchmark", cpu="CPU benchmark", gpu="GPU benchmark",
           spair2="registration parameters", sextra="registration parameters", sdom2="domain parameters", srigid="rigid parameters", sstack2="stack parameters")
listed = {}
for name, ids in jobs.items():
    key = "stack" if name.startswith("stack-") else use.get(name, use.get(name.split("-")[0]))
    if key:
        listed.setdefault(key, set()).update(ids)
print("jobs", jobs)
(OUT / "jobs.tex").write_text("; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in listed.items()))

put("scalesUsed", ", ".join(f"\\num{{{x:g}}}" for x in pair_config().scales))
put("mantaVersion", f"\\texttt{{{manta.__version__}}}" if hasattr(manta, "__version__") else "\\texttt{2.0.0}")

(OUT / "results.tex").write_text("% written by scripts/make_results.py; do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
print(len(macros), "macros")
