"""
Image layers of the two overview figures in the README, drawn from stored results.

usage: make_layers.py <folder with the results> <folder with genes.npz and obs.npz> <output folder> <alignment | reconstruction>

The results (pair_75_76.pkl, stack_common_frame.pkl) belong to the technical report. They were written with commit 18ad7d4 and can only be
read with that version of MANTA. The files genes.npz and obs.npz hold the normalised expression of single genes and the
published annotations (brain region, cell type) of the cells in the ten sections of the stack.
"""
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

RESULTS, DATA, OUT, PART = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
SOURCE, TARGET = "#ff7f0e", "#1f77b4"
SCANPY_20 = """#1f77b4 #ff7f0e #279e68 #d62728 #aa40fc #8c564b #e377c2 #b5bd61 #17becf #aec7e8
    #ffbb78 #98df8a #ff9896 #c5b0d5 #c49c94 #f7b6d2 #dbdb8d #9edae5 #ad494a #8c6d31""".split()
from_white = lambda name: LinearSegmentedColormap.from_list(name, plt.get_cmap(name)(np.linspace(0.20, 1.0, 256)))   # palest colours still visible
MAPS = {"viridis": plt.get_cmap("viridis"), "cividis": plt.get_cmap("cividis"), "Reds": from_white("Reds"), "Blues": from_white("Blues"),
        "RdBu_r": plt.get_cmap("RdBu_r")}


def domain_colours(model, level):
    """Colours of the report: the strongest colours of scanpy go to the coarsest domains, and a coarse domain has the colour of its largest part."""
    largest = lambda level: (model.pi_[:, None] * model.membership(level)).argmax(0)
    by_size = lambda domains: sorted(domains, key=lambda k: -model.pi_[k])
    order = dict.fromkeys(int(k) for coarse in model.levels for k in by_size(largest(coarse)))
    order.update(dict.fromkeys(int(k) for k in by_size(range(model.K))))
    fine = np.empty((model.K, 3))
    fine[list(order)] = [to_rgb(c) for c in SCANPY_20[:model.K]]
    return fine[largest(level)]


def cells(name, groups, box, pixels_per_um, mask=False):
    """Cells of groups (points, colours, marker area) in box = (x0, x1, y0, y1); with mask, the tissue covers what lies behind it."""
    x0, x1, y0, y1 = box
    width, height = int(round((x1 - x0) * pixels_per_um)), int(round((y1 - y0) * pixels_per_um))
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(x0, x1), ylim=(y0, y1))
    axes.axis("off")
    points = np.concatenate([p for p, _, _ in groups])
    colours = np.concatenate([np.tile(to_rgb(c), (len(p), 1)) if isinstance(c, str) else c[:, :3] for p, c, _ in groups])
    area = np.concatenate([np.full(len(p), a) for p, _, a in groups])
    order = np.random.default_rng(0).permutation(len(points))
    axes.scatter(*points[order].T, s=area[order], c=colours[order], linewidths=0)
    figure.patch.set_alpha(0)
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba()).copy())
    plt.close(figure)
    if mask:
        counts = np.histogram2d(points[:, 1], points[:, 0], bins=(height // 5, width // 5), range=((y0, y1), (x0, x1)))[0][::-1]
        tissue = binary_fill_holes(binary_closing(counts > 0, iterations=3))
        tissue = np.asarray(Image.fromarray((255 * tissue).astype(np.uint8)).resize(image.size, Image.BILINEAR)) > 127
        back = np.full((*tissue.shape, 4), 255, np.uint8)
        back[..., 3] = 255 * tissue
        image = Image.alpha_composite(Image.fromarray(back), image)
    if name:
        image.save(OUT / f"{name}.png")
    return image


def raster(name, values, inside, colormap, low, high, zoom=4):
    """Image of values on a regular grid (rows from bottom to top), transparent outside the tissue, with a smooth outline."""
    size = (values.shape[1] * zoom, values.shape[0] * zoom)
    enlarge = lambda field: np.asarray(Image.fromarray(field[::-1].astype(np.float32)).resize(size, Image.BICUBIC))
    picture = MAPS[colormap](np.clip((enlarge(values) - low) / (high - low), 0, 1))
    picture[..., 3] = np.clip((enlarge(gaussian_filter(inside.astype(float), 1.0)) - 0.5) * 4 + 0.5, 0, 1)
    Image.fromarray((255 * picture).astype(np.uint8)).save(OUT / f"{name}.png")
    print(name, colormap, "from", round(float(low), 3), "to", round(float(high), 3))


def bars():
    """Colour bars from high (left or top) to low."""
    for name, colormap in MAPS.items():
        bar = colormap(np.linspace(1, 0, 256))[:, None, :3]
        Image.fromarray((255 * np.repeat(bar, 16, 1)).astype(np.uint8)).save(OUT / f"bar_{name}.png")


with open(RESULTS / "pair_75_76.pkl", "rb") as file:
    pair = pickle.load(file)
model = pair["domains"]

if PART == "alignment":
    bars()
    (source, target), given, result, rigid = pair["raw_coords"], pair["perturbed"], pair["result"], pair["rigid"].source_transformed
    wide, frame, scale = (-1960, 4180, -3780, 2960), (-3110, 2330, -3010, 3060), 0.2
    colours, labels = domain_colours(model, 16), [model.labels(k, 16) for k in (0, 1)]
    cells("source", [(given, SOURCE, 9.0)], wide, scale)
    cells("target", [(target, TARGET, 9.0)], frame, scale)
    cells("source_domains", [(given, colours[labels[0]], 9.0)], wide, scale)
    cells("target_domains", [(target, colours[labels[1]], 9.0)], frame, scale)

    # all cells of both sections before and after the fit
    for name, moved in (("rigid", rigid), ("point", result.transform())):
        cells(name, [(moved, SOURCE, 7.0), (target, TARGET, 7.0)], frame, scale)

    # image stage: density of one domain (cortical layers and hippocampus) in both sections, at a coarse and a fine blur width
    x0, x1, y0, y1 = frame
    pixel, coarsest = 20.0, domain_colours(model, 4)
    domain = int(np.argmin(np.abs(coarsest - to_rgb(SCANPY_20[1])).sum(1)))
    shape = (int(round((y1 - y0) / pixel)), int(round((x1 - x0) / pixel)))
    def blur(points, weights, sigma):
        return gaussian_filter(np.histogram2d(points[:, 1], points[:, 0], bins=shape, range=((y0, y1), (x0, x1)), weights=weights)[0], sigma / pixel)
    for level, sigma in (("coarse", 180.0), ("fine", 45.0)):
        images = [blur(points, model.posteriors(k, 4)[:, domain], sigma) for k, points in enumerate((rigid, target))]
        for name, points, image in zip(("source", "target"), (rigid, target), images):
            occupancy = blur(points, np.ones(len(points)), 60.0)
            tissue = binary_opening(binary_fill_holes(occupancy > 0.15 * np.median(occupancy[occupancy > 0.05 * occupancy.max()])), iterations=9)
            raster(f"{level}_{name}", image, tissue, "viridis", 0.0, np.percentile(images[1][tissue], 99.5))

    # posterior standard deviation on the tissue
    gx, gy = np.meshgrid(np.arange(x0 + pixel / 2, x1, pixel), np.arange(y0 + pixel / 2, y1, pixel))
    grid, tree = np.c_[gx.ravel(), gy.ravel()], cKDTree(result.source_coords)
    inside = binary_fill_holes((tree.query(grid)[0] < 70).reshape(gx.shape))
    deviation = np.concatenate([result.displacement_sd(part) for part in np.array_split(grid, 20)]).reshape(gx.shape)
    raster("uncertainty", deviation, inside, "cividis", 0.0, 16.0)

    # displacement at the points of a regular grid in and around the tissue
    cells("tissue", [(result.source_coords, "#cdd4dc", 5.0)], frame, scale)
    nodes = np.stack(np.meshgrid(np.linspace(x0 + 250, x1 - 450, 7), np.linspace(y0 + 350, y1 - 100, 8)), -1).reshape(-1, 2)
    move = result.displacement(nodes)
    size = np.linalg.norm(move, axis=1)
    print("displacement at the grid points: largest", round(float(size.max())), "um")
    lines = [f"\\draw[field] ({a:.0f},{b:.0f}) -- ++({3 * c:.0f},{3 * d:.0f});" for (a, b), (c, d) in zip(nodes, move)]
    for (a, b), s in zip(nodes, size):
        rgb = ",".join(f"{v:.3f}" for v in MAPS["viridis"](min(s / 400.0, 1.0))[:3])
        lines += [f"\\definecolor{{node}}{{rgb}}{{{rgb}}}", f"\\fill[node] ({a:.0f},{b:.0f}) circle[radius=0.055cm];"]
    (OUT / "displacement.tex").write_text("\n".join(lines) + "\n")
    for name, points, values, colormap, low, high in (("support", result.source_coords, result.support, "RdBu_r", 0.0, 2.0),
                                                     ("outliers", target, result.outlier_prob, "Reds", 0.0, 1.0)):
        cells(name, [(points, MAPS[colormap](np.clip((values - low) / (high - low), 0, 1)), 10.0)], frame, scale)
        print(name, "percentiles 2, 50, 98:", np.round(np.percentile(values, (2, 50, 98)), 2))

if PART == "reconstruction":
    with open(RESULTS / "stack_common_frame.pkl", "rb") as file:
        stack = pickle.load(file)
    aligned, z, expression = stack["aligned"], stack["z"], np.load(DATA / "genes.npz")
    annotation = np.load(DATA / "obs.npz")
    regions = [annotation[f"major_brain_region|{k}"] for k in range(len(aligned))]
    types = [annotation[f"cell_type|{k}"] for k in range(len(aligned))]
    # the stack has its own domain model: match its domains to those of the pair, as in the report, for equal colours
    shared = np.zeros((16, 16))
    for i, section in enumerate((75, 76)):
        np.add.at(shared, (stack["refined"][stack["sections"].index(section)], model.posteriors(i).argmax(1)), 1)
    match = linear_sum_assignment(-shared)[1]
    labels, colours = [match[g] for g in stack["refined"]], domain_colours(model, 16)

    def pile(name, sections, colour_of, step, area, scale, narrow=0.60, shear=0.20):
        """Sections one behind the other in an oblique view."""
        project = lambda points, k: np.c_[narrow * points[:, 0], points[:, 1] - shear * points[:, 0]] + k * np.array(step)
        corners = np.concatenate([project(p, k) for k, p in enumerate(sections)])
        low, high = corners.min(0) - 60, corners.max(0) + 60
        box, canvas = (low[0], high[0], low[1], high[1]), None
        for k in range(len(sections))[::-1]:
            image = cells(None, [(project(sections[k], k), colour_of(k), area)], box, scale, mask=True)
            canvas = image if canvas is None else Image.alpha_composite(canvas, image)
        canvas.save(OUT / f"{name}.png")
        print(name, canvas.size)

    rng, displaced = np.random.default_rng(3), []              # displaced on purpose, to show what is corrected
    for points in aligned:
        angle, shift = np.deg2rad(rng.uniform(-13, 13)), rng.uniform(-420, 420, 2)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        displaced.append((points - points.mean(0)) @ rotation.T + points.mean(0) + shift)
    by_domain = lambda k: colours[labels[k]]
    pile("slices", displaced, by_domain, (900, 130), 4.0, 0.15)
    pile("volume", aligned, by_domain, (900, 130), 4.0, 0.15)

    # downstream examples
    bars()
    apart = (800, 110)
    pile("gene", aligned, lambda k: MAPS["Blues"](np.clip(expression[f"Lamp5_{k}"] / 5.0, 0, 1)), apart, 5.0, 0.16)

    groups = {"glutamatergic neuron": ("glutamatergic", "#1f77b4"), "GABAergic neuron": ("GABAergic", "#d62728"), "oligodendrocyte": ("oligodendrocytes", "#ffbb78"),
              "astrocyte": ("astrocytes", "#279e68"), "endothelial cell": ("vascular", "#aa40fc"), "pericyte": ("vascular", "#aa40fc"),
              "vascular leptomeningeal cell": ("vascular", "#aa40fc"), "smooth muscle cell": ("vascular", "#aa40fc")}
    pile("types", aligned, lambda k: np.array([to_rgb(groups.get(c, ("", "#d0d0d0"))[1]) for c in types[k]]), apart, 5.0, 0.16)
    everything = np.concatenate(types)
    print("cell types", {c: round(float((everything == c).mean()), 3) for c in groups})

    # hippocampus alone: outline of every section, all its cells, and its neurons in a stronger colour
    project = lambda points, k: np.c_[0.60 * points[:, 0], points[:, 1] - 0.20 * points[:, 0]] + k * np.array(apart)
    corners = np.concatenate([project(p, k) for k, p in enumerate(aligned)])
    (x0, y0), (x1, y1) = corners.min(0) - 60, corners.max(0) + 60
    figure = plt.figure(figsize=((x1 - x0) * 0.16 / 100, (y1 - y0) * 0.16 / 100), dpi=100)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(x0, x1), ylim=(y0, y1))
    axes.axis("off")
    for k in range(len(aligned))[::-1]:
        points = project(aligned[k], k)
        edges = np.arange(x0 - 200, x1 + 200, 40.0), np.arange(y0 - 200, y1 + 200, 40.0)
        counts = gaussian_filter(np.histogram2d(points[:, 0], points[:, 1], bins=edges)[0], 1.6).T
        middle = [0.5 * (e[1:] + e[:-1]) for e in edges]
        tissue = gaussian_filter(binary_fill_holes(counts > 0.25 * np.median(counts[counts > 0.1])).astype(float), 1.0)
        axes.contourf(*middle, tissue, levels=(0.5, 2.0), colors=["#f4f6f8"], alpha=0.75, zorder=30 - 3 * k)
        axes.contour(*middle, tissue, levels=(0.5,), colors=["#aab4c0"], linewidths=1.1, zorder=30 - 3 * k)
        inside = regions[k] == "Hippocampus"
        neurons = inside & (types[k] == "glutamatergic neuron")
        axes.scatter(*points[inside & ~neurons].T, s=6.0, c="#f0b4d9", linewidths=0, zorder=61 - 3 * k)
        axes.scatter(*points[neurons].T, s=9.0, c="#c2388f", linewidths=0, zorder=62 - 3 * k)
    figure.savefig(OUT / "hippocampus.png", transparent=True)
    plt.close(figure)

    # one cell and its nearest cells in its own and in the two adjacent sections
    middle, centre, half = 6, np.array([1000.0, 1380.0]), 62.0
    neurons = aligned[middle][types[middle] == "glutamatergic neuron"]
    start = neurons[cKDTree(neurons).query(centre)[1]]
    lift = 0.98
    view = lambda p, floor: (0.030 * (p[0] - start[0]) + 0.011 * (p[1] - start[1]), 0.0088 * (p[1] - start[1]) + lift * floor)
    corners = [start + half * np.array(c) for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    back, links, front = [], [], []
    for floor, k in enumerate((middle - 1, middle, middle + 1)):
        near = np.flatnonzero((np.abs(aligned[k] - start) < half - 2).all(1))
        distance = np.linalg.norm(aligned[k][near] - start, axis=1)
        linked = near[np.argsort(distance)][1:7] if k == middle else near[np.argsort(distance)][:4]
        back.append("\\filldraw[plane] " + " -- ".join("({:.3f},{:.3f})".format(*view(c, floor)) for c in corners) + " -- cycle;")
        for i in near:
            rgb, (x, y) = ",".join(f"{v:.3f}" for v in to_rgb(groups.get(types[k][i], ("", "#b8b8b8"))[1])), view(aligned[k][i], floor)
            if i in linked:
                links.append(f"\\draw[{'link' if k == middle else 'link across'}] (0,{lift}) -- ({x:.3f},{y:.3f});")
            (front if i in linked else back).extend([f"\\definecolor{{type}}{{rgb}}{{{rgb}}}", f"\\fill[type{'' if i in linked else ',opacity=0.35'}] ({x:.3f},{y:.3f}) "
                                                     f"circle[radius={0.075 if i in linked else 0.045}cm];"])
    (OUT / "neighbours.tex").write_text("\n".join([*back, *links, *front, f"\\filldraw[focus] (0,{lift}) circle[radius=0.11cm];"]) + "\n")
    print("linked cells", len(links), "around a glutamatergic neuron")
