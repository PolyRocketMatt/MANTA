"""Signs of a failed registration."""
from __future__ import annotations

import warnings

from contextlib import contextmanager

import numpy as np

from scipy.spatial import cKDTree

from ._common import _overlap


# Limits halfway between good and failed registrations of ten partial overlaps of two mouse-brain sections. The good ones
# shifted the source by up to 0.06 of the extent and lost up to 0.05 of the agreement; the failed ones 0.09 and 0.13 or more.
_LARGEST_SHIFT = 0.075
_LARGEST_LOSS = 0.1
_SMALLEST_OVERLAP = 0.02

# A rigid pose is uncertain if the score of another one is not lower by this fraction. In 122 partial overlaps of 15 pairs
# of mouse-brain sections, this was so for all 6 wrong poses and for 17 of the 116 good ones, mostly at 10 to 20 % overlap.
_SMALLEST_MARGIN = 0.25

# A field was set too stiff if the point stage learned a flexibility more than this many times the default deformation scale.
# Slice 75 of the mouse brain warped by 100 to 500 um: the good fits with the default ended at 1.6 to 5.0, the failed ones
# at 12.7 and 13.4. Slices 75 and 76 ended at 4.4. The ratio falls again if the scale is far too small for the warp
# (2.5 for 500 um and a tenth of the default), so a much stronger warp than these can pass.
_LARGEST_FLEXIBILITY = 8.0


class AlignmentWarning(UserWarning):
    """A registration finished, but its result may be wrong."""


def _agreement(points, target, source_posteriors, target_posteriors, in_overlap) -> float:
    """
    Agreement of the domains of the source cells in the overlap and their nearest target cells, corrected for chance.

    1 is perfect agreement, 0 is that of cells drawn at random from the overlap. NaN if there is nothing to compare.
    """
    if not in_overlap.any() or source_posteriors.shape[1] == 1:
        return float("nan")
    _, nearest = cKDTree(target).query(points[in_overlap])
    source_domains, target_domains = source_posteriors[in_overlap], target_posteriors[nearest]
    observed = float((source_domains * target_domains).sum(1).mean())
    chance = float(source_domains.mean(0) @ target_domains.mean(0))
    return (observed - chance) / (1.0 - chance) if chance < 1.0 else float("nan")


def _check(start, warped_source, target, source_posteriors, target_posteriors, extent: float, spacings) -> tuple[dict, list[str]]:
    """
    Compare the source before (``start``) and after the non-rigid registration: (measurements, messages).

    A field that slides the whole source over the target looks smooth and certain, and increases the overlap. It is
    recognised by the shift, and by domains that agree less than before.
    """
    checks = {"shift": float(np.linalg.norm((warped_source - start).mean(0)) / extent)}
    for name, points in (("before", start), ("after", warped_source)):
        in_overlap, _ = _overlap(points, target, *spacings)
        checks[f"overlap_{name}"] = float(in_overlap.mean())
        checks[f"agreement_{name}"] = _agreement(points, target, source_posteriors, target_posteriors, in_overlap)

    messages = []
    if checks["shift"] > _LARGEST_SHIFT:
        messages.append(f"the non-rigid step moved the whole source by {100 * checks['shift']:.0f} % of the tissue extent "
                        f"(share of the source on target tissue: {checks['overlap_before']:.2f} before, {checks['overlap_after']:.2f} after)")
    if checks["agreement_before"] - checks["agreement_after"] > _LARGEST_LOSS:
        messages.append(f"the domains of the two sections agree less than before the non-rigid step "
                        f"({checks['agreement_before']:.2f} before, {checks['agreement_after']:.2f} after)")
    if checks["overlap_after"] < _SMALLEST_OVERLAP:
        messages.append(f"the sections hardly overlap ({100 * checks['overlap_after']:.1f} % of the source lies on target tissue)")
    return checks, messages


def _check_pose(search: dict | None) -> list[str]:
    """Messages about the rigid pose: whether another pose agrees almost as well."""
    if search is None or not search["margin"] < _SMALLEST_MARGIN:
        return []
    first, second = search["poses"][:2]
    turn = (second["angle"] - first["angle"] + 180.0) % 360.0 - 180.0
    return [f"the rigid pose is uncertain, because the sections agree about as well at another one, turned by {turn:.0f} degrees "
            f"(score {first['score']:.2f} and {second['score']:.2f})"]


def _warn(messages: list[str], name: str = "", stacklevel: int = 2, advice: str = "") -> None:
    """Issue one :class:`AlignmentWarning` with all messages."""
    if messages:
        advice = advice or ("Check the overlay. For partially overlapping sections, PairwiseConfig(partial_overlap=\"always\") "
                            "keeps the source closer to its rigid pose.")
        warnings.warn(f"The alignment{name} may have failed: {'; '.join(messages)}. {advice}", AlignmentWarning, stacklevel=stacklevel + 1)


@contextmanager
def _without_warnings():
    """Leave out the warnings of registrations that are only an intermediate step, or whose warnings are repeated later."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AlignmentWarning)
        yield
