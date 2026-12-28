"""
Scenes of the animation of an alignment.

Only the poses, the coefficients of the displacement fields and the cells are stored. The player (``assets/player.js``)
evaluates the B-splines once for every field and lets the graphics card interpolate between two of them, so the animation is
drawn at the refresh rate of the display and can be stopped at any time.

A source cell at the centred position x is drawn at P + d(P), where P = scale * R(angle) x + shift is its rigid pose and d
the displacement field. ``poses`` and ``fields`` hold the key frames; every scene names those that it passes through. The
player decides when, within the seconds of a scene, something appears or moves.
"""
from __future__ import annotations

import base64
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from ...core.graph import median_spacing
from ...plotting import get_theme
from ...plotting._cells import cell_diameter, subsample
from ...plotting.displacement import grid_lines
from ...registration._common import _overlap
from ..steps import _angle

_CELLS = 60_000             # largest number of cells per section
_LENS = 1 / 9               # side of the enlarged region, relative to the extent


def encode(values, dtype=np.float32) -> str:
    """Array as base64 text, row by row and little-endian."""
    return base64.b64encode(np.ascontiguousarray(values, np.dtype(dtype).newbyteorder("<")).tobytes()).decode()


def _pose(rotation: np.ndarray, translation: np.ndarray, scale: float, previous: dict | None = None) -> dict[str, float]:
    """Key frame of a rigid pose; the angle is the one closest to that of the previous key frame, so that the source takes the shorter way."""
    angle = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    if previous is not None:
        angle += 2 * np.pi * round((previous["angle"] - angle) / (2 * np.pi))
    return dict(angle=angle, x=float(translation[0]), y=float(translation[1]), scale=float(scale))


def _lens_centre(result, side: float) -> np.ndarray:
    """
    Centre of the square in which the field can be judged best: the density of the target varies strongly and the source moves far.

    A misalignment cannot be seen where cells are spread evenly. How well the sections agree in the end plays no role, so that
    the enlarged region does not flatter the result.
    """
    target, moved, step = result.target_coords, result.transform(), 1.5 * median_spacing(result.target_coords)
    low = target.min(0) - side
    shape = np.ceil((np.ptp(target, axis=0) + 2 * side) / step).astype(int)
    window = max(3, round(side / step))

    def grid(points, weights=None):
        return np.histogram2d(*((points - low) / step).T, bins=shape, range=[(0, shape[0]), (0, shape[1])], weights=weights)[0]

    counts, cells = grid(target), uniform_filter(grid(moved), window)
    density, wide = gaussian_filter(counts, 1.5), gaussian_filter(counts, 4.0)
    contrast = np.sqrt(np.maximum(uniform_filter(density ** 2, window) - uniform_filter(density, window) ** 2, 0.0))
    move = uniform_filter(grid(moved, np.linalg.norm(result.displacement(), axis=1)), window) / np.maximum(cells, 1e-9)
    filled = uniform_filter((wide > 0.35 * np.median(density[density > 0.2 * density.max()])).astype(float), window)          # share of tissue
    score = np.where(filled >= min(0.95, filled.max()), contrast * move, -1.0)
    return low + (np.array(np.unravel_index(np.argmax(score), score.shape)) + 0.5) * step


def alignment_scenes(run) -> dict[str, Any]:
    """
    Data of the player for an alignment. The search for shared domains has no scene, because nothing can be seen of it,
    and the search for the pose shows the best one only.

    Parameters
    ----------
    run : AlignmentRun
        Finished alignment.

    Returns
    -------
    dict
        ``names`` and ``colors`` of the sections; ``cells``, their centred positions in random order, with ``inside``, which marks
        cells on tissue of the other section in the rigid pose; ``offsets``, the centroids that were subtracted; ``poses`` and
        ``fields``, the key frames; ``matches`` of every rigid pass; ``grid``, a regular grid on the source that moves with the
        field; ``lens``, the enlarged region; and ``scenes``.
    """
    state, theme = run.state, get_theme()
    source, target, rigid, result, passes = run.source.coords, run.target.coords, run.rigid, run.nonrigid, state["passes"]
    records = {record.name: record for record in run.records}
    in_overlap = _overlap(rigid.source_transformed, target, median_spacing(source), median_spacing(target))
    cells = []
    for seed, (coords, inside) in enumerate(zip((source, target), in_overlap)):
        shown = np.random.default_rng(seed).permutation(subsample(len(coords), _CELLS, seed))
        cells.append(dict(n=len(shown), total=len(coords), positions=encode(coords[shown]), inside=encode(inside[shown], np.uint8),
                          diameter=cell_diameter(coords) * float(np.sqrt(len(coords) / len(shown)))))

    poses, scenes = [_pose(np.eye(2), np.zeros(2), 1.0)], []

    def scene(step: str, title: str, text: str, seconds: float, **changes) -> None:
        """Add a scene. ``changes`` names what differs from a still picture, and the ``stage`` and ``option`` that the progress bar marks."""
        still = dict(pose=[len(poses) - 1], field=[0], centred=[1, 1], lens=True)
        scenes.append(dict(step=step, title=title, text=text, seconds=seconds) | still | changes)

    def move(rotation, translation, scale=1.0) -> list[int]:
        """Add a pose and return the key frames from the previous pose to the new one."""
        poses.append(_pose(np.asarray(rotation), np.asarray(translation), scale, poses[-1]))
        return [len(poses) - 2, len(poses) - 1]

    def turning(pose: list[int], seconds: float) -> dict:
        """Length of a scene in which the source turns: a large turn takes longer. ``pose`` as from ``move``."""
        return dict(pose=pose, seconds=seconds + 0.6 * abs(poses[pose[1]]["angle"] - poses[pose[0]]["angle"]))

    # Preparation
    names = state["names"]
    scene("inspect", "Input", f"{names[0]} and {names[1]} as they were given. {records['inspect'].outcome}.", 2.0, centred=[0, 0], lens=False)
    if np.any(state["offsets"]):
        scene("center", "Centre", "The centroid of every section is moved to the same point.", 2.6, centred=[0, 1], lens=False)
    scene("represent", "Joint representation", f"No cell moves in this step. {records['represent'].outcome}.", 1.8)

    # Rigid alignment: passes, poses of the search, refinement
    matches, turn = [], poses[0]
    made = [i for i, entry in enumerate(rigid.history) if entry["status"] == "ok"]
    for option, entry in zip(made, passes):
        inverse = np.linalg.inv(turn["scale"] * _rotation(turn["angle"]))
        matches.append(dict(n=len(entry["source"]), accepted=encode(entry["accepted"], np.uint8), target=encode(entry["target"]),
                            source=encode((entry["source"] - [turn["x"], turn["y"]]) @ inverse.T)))
        n_accepted = int(entry["accepted"].sum())
        scene("rigid", f"Matching pass, bins of {entry['bin_size']:,.0f} µm",
              f"Lines join bins with similar expression. {n_accepted} of {len(entry['source'])} matches agree on one "
              "transform, and the source follows them.", stage="Matching passes", option=option, matches=len(matches) - 1,
              **turning(move(entry["rotation"], entry["translation"], entry["scale"]), 2.8))
        turn = poses[-1]
    if rigid.search and rigid.search["poses"]:
        candidates = rigid.search["poses"]
        pose = candidates[0]
        scene("rigid", "Pose search",
              f"Turned by {_angle(pose['angle'], 0)}, the score of {pose['score']:.2f} is the best" + (f" of {len(candidates)}."
                                                                                                       if len(candidates) > 1 else "."),
              stage="Pose search", option=0, **turning(move(pose["rotation"], pose["translation"], rigid.scale), 1.9))
    if state["poses"]["kept_input"]:
        scene("rigid", "Input pose kept", "The sections agree better in the pose in which they were given.", stage="Input pose", option=0,
              **turning(move(rigid.rotation, rigid.translation, rigid.scale), 1.9))
    elif rigid.refinement:
        used = rigid.refinement["status"] == "ok"
        scene("rigid", "Refinement", f"The overlap moves by {rigid.refinement['shift']:.3g} µm until the local mean expression agrees best." if used
              else f"The refined pose was {rigid.refinement['status'].replace(';', ', because it was')}.", stage="Refinement", option=0 if used
              else 1, **turning(move(rigid.rotation, rigid.translation, rigid.scale), 1.9))

    # Choices before the field is fitted
    overlap = result.partial_overlap
    if overlap is not None:
        scene("nonrigid", "Overlap test",
              "Cells without tissue of the other section are faded. Settings for partial overlaps are "
              f"{'used' if overlap['used'] else 'not used'}: {overlap['reason']}.",
              2.8, stage="Overlap", option=int(overlap["used"]), fade=True)
    if result.selection:
        scores = result.selection["scores"]
        scene("nonrigid", "Flexibility test", "Fields of different flexibility are fitted without a tenth of the target and scored on it. "
              + ", ".join(f"{scale:g} scores {score:.2f}" for scale,
                          score in scores.items()) + f". The field is fitted with {result.selection['chosen']:g}.", 2.8,
              stage="Flexibility", option=list(scores).index(result.selection["chosen"]))

    # Displacement field: image stage level by level, point stage iteration by iteration
    fields = [dict(lattice=result.lattice, coefficients=np.zeros((result.lattice.n_control, 2)))]
    levels = [entry for entry in result.image_history if "noise_variance" in entry or "rotation_scan_angle" in entry]
    iterations = [0]
    for (stage, step, lattice, coefficients) in state["snapshots"]:
        fields.append(dict(lattice=lattice, coefficients=coefficients))
        now = len(fields) - 1
        if stage == "point":
            iterations = [now - 1, now] if iterations == [0] else [*iterations, now]
            continue
        entry = levels[now - 1]
        title = {"rotation": "Rotation scan", "affine": "Image stage: affine map"}.get(stage, f"Image stage: level {now}")
        scene("nonrigid", title, f"The densities of the domains, blurred by {entry['sigma']:,.0f} µm, are laid on each other. The grid shows the field.",
              2.4 if now == 1 else 1.8, stage="Image stage", option=now - 1, field=[now - 1, now], grid=True)
    if len(iterations) > 1:
        scene("nonrigid", "Point stage", f"Single cells are matched in {len(iterations) - 1} iterations, and the field follows its matches.",
              max(2.4, 0.16 * len(iterations)),
              stage="Point stage", option=0, field=iterations, grid=True)
    if not result.point_accepted:
        fields.append(dict(lattice=result.lattice, coefficients=result.coefficients))
        scene("nonrigid", "Point stage rejected", "The domains agree less after it, so the field of the image stage is used.", 1.8,
              stage="Point stage", option=1,
              field=[len(fields) - 2, len(fields) - 1], grid=True)
    scene("nonrigid", "Result", f"Final alignment. {records['nonrigid'].outcome[0].upper()}{records['nonrigid'].outcome[1:]}.", 3.0,
          field=[len(fields) - 1])
    side = float(np.ptp(target, axis=0).max()) * _LENS
    lines = grid_lines(rigid.source_transformed, result.lattice, np.zeros((result.lattice.n_control, 2)), n_lines=22)
    grid = np.c_[lines.x, lines.y]
    return dict(
        names=names, colors=[theme.source, theme.target], accents=[theme.ink, theme.context], cells=cells,
        offsets=np.asarray(state["offsets"]).tolist(),
        extent=float(max(np.ptp(source, axis=0).max(), np.ptp(target, axis=0).max())),
        poses=poses, matches=matches, scenes=scenes, grid=dict(n=len(grid), positions=encode(grid)),
        lens=dict(centre=_lens_centre(result, side).tolist(), side=side),
        fields=[dict(origin=field["lattice"].origin.tolist(), spacing=float(field["lattice"].spacing), shape=list(field["lattice"].shape),
                     coefficients=encode(field["coefficients"])) for field in fields])


def _rotation(angle: float) -> np.ndarray:
    """Matrix of a counterclockwise rotation in radians."""
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
