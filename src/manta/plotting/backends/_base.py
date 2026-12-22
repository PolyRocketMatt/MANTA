"""Interface of the plotting backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from .._layout import Layout
from .._marks import Arrows


MM_PER_POINT = 25.4 / 72.0


class Renderer(ABC):
    """Turns a solved :class:`~manta.plotting._layout.Layout` into a figure of one plotting library."""

    name: str = "abstract"
    formats: tuple[str, ...] = ()

    @abstractmethod
    def render(self, layout: Layout, scale: float = 1.0) -> tuple[Any, list]:
        """Draw all panels; returns the native figure and one handle per panel. ``scale`` magnifies the figure."""

    @abstractmethod
    def save(self, figure: Any, path: Path, dpi: int = 600) -> None:
        """Write a native figure to ``path``; the suffix selects the format."""


def arrow_polygons(arrows: Arrows, units_per_mm: float) -> np.ndarray:
    """
    Closed outlines (N, 8, 2) of filled arrows in data units.

    ``units_per_mm`` converts the shaft width from paper to data units. The head is 3.2 shafts wide and 3.6 long and
    shrinks for arrows that are shorter than their head.
    """
    shaft = arrows.width * MM_PER_POINT * units_per_mm
    start = np.c_[np.asarray(arrows.x, float).ravel(), np.asarray(arrows.y, float).ravel()]
    vector = np.c_[np.asarray(arrows.u, float).ravel(), np.asarray(arrows.v, float).ravel()]
    length = np.linalg.norm(vector, axis=1)
    keep = np.isfinite(length) & (length > 1e-12)
    start, vector, length = start[keep], vector[keep], length[keep, None]
    along = vector / length
    across = np.c_[-along[:, 1], along[:, 0]]
    head = np.minimum(3.6 * shaft, 0.6 * length)
    wide, thin = head / 3.6 * 1.6, np.minimum(shaft, head / 3.6) / 2
    neck, tip = start + along * (length - head), start + vector
    return np.stack([start + across * thin, neck + across * thin, neck + across * wide, tip, neck - across * wide,
                     neck - across * thin, start - across * thin, start + across * thin], 1)
