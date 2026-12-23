"""Collects the sensitivity sweeps: generated/measured.tex (one macro per parameter) and the sensitivity figures."""
import ast
import json
import re

import numpy as np

from common import RAW, REPORT
from figstyle import ACCENT, GREEN, GREY, MID, RED, SOURCE, WIDTH, plt, save

DIR = RAW / "sensitivity"
rows = lambda pattern: [r for f in sorted(DIR.glob(pattern)) for r in json.load(open(f))]
num = lambda v, f="{:.1f}": "\\num{" + f.format(v) + "}"


def shown(v):
    """Compact printed form of a parameter value."""
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(shown(x) for x in v) + ")"
    if isinstance(v, dict):
        return ", ".join(f"{k}={shown(x)}" for k, x in v.items())
    if isinstance(v, float) or isinstance(v, int):
        return f"{v:g}" if abs(v) < 1e4 else f"{v:.0f}"
    return str(v)


tex = lambda s: re.sub(r"(?<![\d.{])(\d{5,})(?![\d}])", r"\\num{\1}", s.replace("_", "\\_"))
settings, measured = {}, {}


def warp_stats(own):
    w = sorted((r for r in own if r["kind"].startswith("warp") and "failed" not in r), key=lambda r: r["kind"])
    return dict(errors=[r["error"] for r in w], error=np.mean([r["error"] for r in w]), cover=100 * np.mean([r["cover"] for r in w]), seconds=np.mean([r["seconds"] for r in w]),
                accepted=sum(r["accepted"] for r in own if "failed" not in r), runs=len([r for r in own if "failed" not in r]))


# ---- pairwise -----------------------------------------------------------------------------------------------------------
pair = [r for r in rows("pair_*.json") if "failed" not in r]
for key in dict.fromkeys(r["setting"] for r in pair if r["kind"] != "rotated"):
    own = [r for r in pair if r["setting"] == key and r["kind"] != "rotated"]
    if key == "{}":                                                                    # the default was timed once per task: keep one
        own = list({r["kind"]: r for r in own}.values())
    settings["pair", key] = dict(ast.literal_eval(key), **{}), warp_stats(own), next(r for r in own if r["kind"] == "pair")
default_pair = settings["pair", "{}"]
# ---- representation and domains -----------------------------------------------------------------------------------------
dom = [r for r in rows("domains_*.json") if "failed" not in r]
seeds = {}
for key in dict.fromkeys((r["rep"], r["dom"], r["seed"]) for r in dom):
    own = [r for r in dom if (r["rep"], r["dom"], r["seed"]) == key]
    stats = warp_stats(own), next(r for r in own if r["kind"] == "pair")
    if key[0] == key[1] == "{}":
        seeds[key[2]] = stats
    else:
        settings["rep" if key[0] != "{}" else "dom", key] = (ast.literal_eval(key[0] if key[0] != "{}" else key[1]), *stats)
seed_error = [s[0]["error"] for s in seeds.values()]
# ---- rigid ------------------------------------------------------------------------------------------------------------------
rigid = json.load(open(DIR / "rigid.json"))
for key in dict.fromkeys(r["setting"] for r in rigid):
    own = [r for r in rigid if r["setting"] == key]
    net = np.abs([r["net"] for r in own if "net" in r])
    settings["rigid", key] = ast.literal_eval(key), dict(within=100 * (net <= 2).mean(), largest=net.max(), median=np.median(net), seconds=np.median([r["seconds"] for r in own if "net" in r]),
                                                         scale=(min(r["scale"] for r in own), max(r["scale"] for r in own)))
# ---- stack --------------------------------------------------------------------------------------------------------------------
stack = {(r["name"], r["value"]): r for r in rows("stack_*.json")}
base_stack = stack["default", "None"]

for (group, _), (change, *stats) in settings.items():
    if len(change) == 1:
        (name, value), = change.items()
        if group == "rigid":
            s = stats[0]
            text = f"{shown(value)}: {num(s['within'], '{:.0f}')}\\,\\%, {num(s['largest'], '{:.0f}')}\\si{{\\degree}}"
        else:
            text = f"{shown(value)}: {num(stats[0]['error'])}"
        measured.setdefault((group, name), []).append((value, tex(text)))
for (name, value), r in stack.items():
    if name != "default":
        measured.setdefault(("stack", name), []).append((ast.literal_eval(value), tex(f"{shown(ast.literal_eval(value))}: " + ("failed" if "failed" in r else num(r["loso"], "{:.0f}") + f" ({num(100 * r['smooth'], '{:.0f}')}\\,\\%)"))))
out = ["% written by scripts/sens_results.py; do not edit"]
number = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else float("inf")
for (group, name), entries in measured.items():
    texts = [text for _, text in sorted(entries, key=lambda e: number(e[0]))]                 # ascending values, other settings last
    out.append(f"\\expandafter\\def\\csname meas@{group}@{name}\\endcsname{{{'; '.join(texts)}}}")

macros = dict(sensError=num(default_pair[1]["error"]), sensCover=num(default_pair[1]["cover"], "{:.0f}"), sensSeedLow=num(min(seed_error)), sensSeedHigh=num(max(seed_error)), sensSeeds=num(len(seed_error), "{:.0f}"),
              sensSeedMapLow=num(min(s[1]["change"] for k, s in seeds.items() if k != 42), "{:.0f}"), sensSeedMapHigh=num(max(s[1]["change"] for k, s in seeds.items() if k != 42), "{:.0f}"),
              sensRigidWithin=num(settings["rigid", "{}"][1]["within"], "{:.0f}"), sensRigidMax=num(settings["rigid", "{}"][1]["largest"], "{:.0f}"),
              sensStack=num(base_stack["loso"], "{:.0f}"), sensStackSmooth=num(100 * base_stack["smooth"], "{:.0f}"), sensSeconds=num(default_pair[1]["seconds"], "{:.0f}"),
              sensPairRuns=num(len([r for r in pair if r["kind"] != "rotated"]) + len(dom), "{:.0f}"), sensStackMinutes=num(base_stack["seconds"] / 60, "{:.1f}"))
get = lambda **kw: settings["pair", repr(kw)]
for tag, kw, i, field, scale, f in (
        ("NoDomains", dict(use_domains=False), 1, "error", 1, "{:.0f}"), ("KmaxCover", dict(k_max=16), 1, "cover", 1, "{:.0f}"), ("DeflateCover", dict(deflate_information=False), 1, "cover", 1, "{:.0f}"),
        ("PostCover", dict(max_posterior_points=300), 1, "cover", 1, "{:.0f}"), ("NoPrecSeconds", dict(image_precondition=None), 1, "seconds", 1, "{:.0f}"), ("RefineSeconds", dict(point_refinements=1), 1, "seconds", 1, "{:.0f}"),
        ("NeverSeconds", dict(point_mode="never"), 1, "seconds", 1, "{:.0f}"), ("LongSeconds", dict(point_max_iter=100), 1, "seconds", 1, "{:.0f}"), ("AutoSeconds", dict(auto_deformation_scale=(0.003, 0.01, 0.03)), 1, "seconds", 1, "{:.0f}"),
        ("FloorSeconds", dict(image_sigma_floor=1.25), 1, "seconds", 1, "{:.0f}"), ("PixelSeconds", dict(pixels_per_sigma=4.0), 1, "seconds", 1, "{:.0f}"), ("LargeLatticeRegion", dict(max_control_points=4000), 2, "region", 100, "{:.1f}"),
        ("LargeLatticeSeconds", dict(max_control_points=4000), 2, "seconds", 1, "{:.0f}"), ("ExampleSeconds", {}, 2, "seconds", 1, "{:.0f}"), ("StiffAccepted", dict(deformation_scale=0.03), 1, "accepted", 1, "{:.0f}"),
        ("StiffRuns", dict(deformation_scale=0.03), 1, "runs", 1, "{:.0f}"), ("LongAccepted", dict(point_max_iter=100), 1, "accepted", 1, "{:.0f}"), ("LearnCover", dict(learn_alpha=False), 1, "cover", 1, "{:.0f}")):
    macros[f"sens{tag}"] = num(settings["pair", repr(kw)][i][field] * scale, f)
macros["sensStiffRejected"] = num(get(deformation_scale=0.03)[1]["runs"] - get(deformation_scale=0.03)[1]["accepted"], "{:.0f}")
rot = {r["setting"]: r for r in pair if r["kind"] == "rotated"}
macros.update(sensRotOff=num(100 * rot["{}"]["region"]), sensRotOn=num(100 * rot["{'rotation_search': True}"]["region"]))
agree = lambda **kw: next(v for (g, k), v in settings.items() if g in ("dom", "rep") and v[0] == kw)[2]["agreement"]
macros.update(sensDiffNone=num(100 * agree(n_diffusion=0), "{:.0f}"), sensDiffFour=num(100 * agree(n_diffusion=4), "{:.0f}"), sensDiffTwo=num(100 * seeds[42][1]["agreement"], "{:.0f}"))
rep = lambda **kw: next(v for (g, k), v in settings.items() if g == "rep" and v[0] == kw)[2]["seconds_rep"]
macros.update(sensFitSmall=num(rep(max_fit_cells=5000)), sensFitLarge=num(rep(max_fit_cells=200000)), sensSklearn=num(rep(nmf_solver="sklearn")), sensOnline=num(seeds[42][1]["seconds_rep"]))
s = settings["rigid", "{'allow_scaling': True}"][1]["scale"]
macros.update(sensScaleLow=num(s[0], "{:.2f}"), sensScaleHigh=num(s[1], "{:.2f}"))
for tag, key, field, f in (("StackCg", ("solver", "'cg'"), "seconds", "{:.0f}"), ("StackLu", ("default", "None"), "seconds", "{:.0f}"), ("StackSdSmall", ("artefact_scale", "0.02"), "sd", "{:.0f}"), ("StackSd", ("default", "None"), "sd", "{:.0f}"),
                           ("StackURidge", ("learn_ridge", "True"), "u", "{:.1f}"), ("StackSdTwo", ("n_samples", "2"), "sd", "{:.0f}"), ("StackSdMany", ("n_samples", "32"), "sd", "{:.0f}"), ("StackTolLow", ("info_tol", "0.01"), "tau_low", "{:.0f}"),
                           ("StackDispersion", ("calibrate", "True"), "dispersion", "{:.1f}"), ("StackAutoScale", ("auto_scales", "True"), "scale_um", "{:.0f}"), ("StackU", ("default", "None"), "u", "{:.0f}"), ("StackUSmall", ("artefact_scale", "0.01"), "u", "{:.0f}"),
                           ("StackM", ("default", "None"), "M", "{:.0f}")):
    if key in stack and stack[key].get(field) is not None:
        macros[f"sens{tag}"] = num(stack[key][field], f)
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
(REPORT / "generated/measured.tex").write_text("\n".join(out) + "\n")
print(len(measured), "parameters measured;", {k: v for k, v in macros.items()})

# ---- figure: error for every setting ------------------------------------------------------------------------------------------
label = lambda change: ", ".join(f"{k} = {shown(v)}" for k, v in change.items())


def dots(ax, entries, base, band=None):
    if band:
        ax.axvspan(*band, color=SOURCE, alpha=0.18, lw=0)
    ax.axvline(base, color="k", lw=0.7, ls="--")
    for y, (change, s, *_) in enumerate(entries):
        ax.plot(s["errors"], [y] * len(s["errors"]), "o", ms=2.0, color="0.6", mew=0, zorder=2)
        ax.plot(s["error"], y, "o", ms=3.6, color=MID, mew=0, zorder=3)
    ax.set_yticks(range(len(entries)), [label(e[0]) for e in entries], fontsize=5.6)
    ax.set_ylim(len(entries) - 0.4, -0.6), ax.tick_params(axis="y", length=0), ax.grid(axis="x", color="0.9", lw=0.5), ax.set_axisbelow(True)
    ax.set_xlabel("known-deformation error (µm)")


base = default_pair[1]["error"]
pairwise = [v for (g, k), v in settings.items() if g == "pair" and k != "{}"]
visible = [v for v in pairwise if max(abs(np.subtract(v[1]["errors"], default_pair[1]["errors"]))) >= 0.5]
hidden = [v for v in pairwise if not any(v is w for w in visible)]
other = [({f"{n} (domains)" if g == "dom" and n == "max_fit_cells" else n: x for n, x in v[0].items()}, *v[1:]) for (g, k), v in settings.items() if g in ("rep", "dom")]
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.7), gridspec_kw=dict(wspace=0.95, left=0.225, right=0.99))
dots(axes[0], sorted(visible, key=lambda v: v[1]["error"]), base)
dots(axes[1], sorted(other, key=lambda v: v[1]["error"]), base, (min(seed_error), max(seed_error)))
for ax, letter, title in zip(axes, "ab", ("registration parameters", "representation and domain parameters")):
    ax.set_title(""), ax.annotate(letter, (0, 1), (-100, 5), xycoords="axes fraction", textcoords="offset points", fontsize=9, fontweight="bold", color=ACCENT)
    ax.annotate(title, (0, 1), (-88, 5), xycoords="axes fraction", textcoords="offset points", fontsize=7.5)
save(fig, "sensitivity")
json.dump(dict(hidden=[label(v[0]) for v in hidden]), open(DIR / "hidden.json", "w"), indent=1)
print("no visible effect:", [label(v[0]) for v in hidden])

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.1), gridspec_kw=dict(wspace=0.95, left=0.235, right=0.99))
entries = sorted((v for (g, k), v in settings.items() if g == "rigid"), key=lambda v: -v[1]["within"])
for y, (change, s) in enumerate(entries):
    axes[0].barh(y, s["within"], height=0.62, color=ACCENT if not change else MID, alpha=1 if not change else 0.75)
    axes[0].text(s["within"] + 2, y, f"{s['largest']:.0f}°", va="center", fontsize=5.6, color="0.35")
axes[0].set_yticks(range(len(entries)), [label(e[0]) or "default" for e in entries], fontsize=5.6)
axes[0].set_xlabel("runs within 2° (%)"), axes[0].set_xlim(0, 108)
entries = sorted((r for r in stack.values() if "failed" not in r), key=lambda r: r["loso"])
for y, r in enumerate(entries):
    axes[1].barh(y, r["loso"], height=0.62, color=ACCENT if r["name"] == "default" else MID, alpha=1 if r["name"] == "default" else 0.75)
    axes[1].text(r["loso"] + 3, y, f"{100 * r['smooth']:.0f}%", va="center", fontsize=5.6, color="0.35")
axes[1].set_yticks(range(len(entries)), ["default" if r["name"] == "default" else f"{r['name']} = {shown(ast.literal_eval(r['value']))}" for r in entries], fontsize=5.6)
axes[1].set_xlabel("excess divergence (10$^{-3}$ bit)"), axes[1].set_xlim(0, 185)
for ax, letter, title in zip(axes, "ab", ("rigid parameters", "stack parameters")):
    ax.invert_yaxis(), ax.tick_params(axis="y", length=0)
    ax.annotate(letter, (0, 1), (-104, 5), xycoords="axes fraction", textcoords="offset points", fontsize=9, fontweight="bold", color=ACCENT)
    ax.annotate(title, (0, 1), (-92, 5), xycoords="axes fraction", textcoords="offset points", fontsize=7.5)
save(fig, "sensitivity_other")
