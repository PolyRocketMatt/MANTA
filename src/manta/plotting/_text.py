"""Labels and ticks that look the same in every backend.

Labels are written with four HTML tags, ``<i> <b> <sub> <sup>``. Plotly understands them directly, and
:func:`to_mathtext` translates them for Matplotlib.
"""
from __future__ import annotations

import re

import matplotlib as mpl
import numpy as np

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import text_to_path
from matplotlib.ticker import MaxNLocator

from ._theme import get_theme


__all__ = ["to_mathtext", "plain", "text_size", "nice_ticks", "format_ticks"]

MM_PER_POINT = 25.4 / 72.0
_TAG = re.compile(r"<(/?)(i|b|sub|sup)>")
_OPEN = {"i": r"$\mathit{%s}$", "b": r"$\mathbf{%s}$", "sub": r"$_{\mathrm{%s}}$", "sup": r"$^{\mathrm{%s}}$"}


def to_mathtext(label: str) -> str:
    """Translate a label with HTML tags into Matplotlib's text syntax."""
    out, position, tag = [], 0, None
    for match in _TAG.finditer(label):
        piece = label[position:match.start()]
        position = match.end()
        if tag is None:
            out.append(piece.replace("$", r"\$"))
            if match[1]:
                raise ValueError(f"unexpected closing tag in label {label!r}")
            tag = match[2]
        else:
            if not match[1] or match[2] != tag:
                raise ValueError(f"tags must not be nested: {label!r}")
            escaped = re.sub(r"([_%#&{}$])", r"\\\1", piece).replace(" ", r"\ ").replace("−", "-")
            out.append(_OPEN[tag] % escaped)
            tag = None
    if tag is not None:
        raise ValueError(f"tag <{tag}> is not closed in label {label!r}")
    out.append(label[position:].replace("$", r"\$"))
    return "".join(out)


def plain(label: str) -> str:
    """The label without tags."""
    return _TAG.sub("", label)


def text_size(label: str, size: float, bold: bool = False) -> tuple[float, float]:
    """Width and height in mm of a label (lines separated by a newline) set at ``size`` points."""
    theme = get_theme()
    font = FontProperties(family=theme.fonts, size=size, weight="bold" if bold else "normal")
    widths, lines = [0.0], label.split("\n")
    with mpl.rc_context(theme.rc()):
        for line in lines:
            text = to_mathtext(line)
            if text:
                widths.append(text_to_path.get_text_width_height_descent(text, font, ismath="$" in text.replace(r"\$", ""))[0])
    return max(widths) * MM_PER_POINT, 1.2 * size * len(lines) * MM_PER_POINT


def nice_ticks(low: float, high: float, n: int = 5, log: bool = False) -> np.ndarray:
    """Round tick positions within [low, high]."""
    if log:
        decades = np.arange(np.ceil(np.log10(low) - 1e-9), np.floor(np.log10(high) + 1e-9) + 1)
        if len(decades) >= 2:
            return 10.0 ** decades[::max(1, int(np.ceil(len(decades) / max(n, 1))))]
        candidates = np.array([m * 10.0 ** e for e in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)
                               for m in (1, 2, 5)])
        candidates = candidates[(candidates >= low * (1 - 1e-9)) & (candidates <= high * (1 + 1e-9))]
        return candidates if len(candidates) >= 2 else nice_ticks(low, high, n)      # less than one octave: linear steps
    if not high > low:
        return np.array([low])
    ticks = MaxNLocator(nbins=max(n, 1), steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    tolerance = 1e-9 * (high - low)
    ticks = ticks[(ticks >= low - tolerance) & (ticks <= high + tolerance)]
    return np.where(np.abs(ticks) < tolerance, 0.0, ticks)


def format_ticks(ticks, log: bool = False) -> list[str]:
    """Tick labels with a common number of decimals and a true minus sign."""
    ticks = np.asarray(ticks, float)
    if len(ticks) == 0:
        return []
    largest = np.abs(ticks).max()
    if log or largest >= 1e5 or (0 < largest < 1e-3):
        labels = []
        for value in ticks:
            exponent = int(np.floor(np.log10(abs(value)) + 1e-9)) if value else 0
            mantissa = value / 10.0 ** exponent
            if -3 <= exponent <= 3 and log:
                labels.append(f"{value:g}")
            elif value == 0:
                labels.append("0")
            else:
                power = f"10<sup>{exponent}</sup>".replace("-", "−")
                labels.append(power if abs(mantissa - 1) < 1e-9 else f"{mantissa:g}×{power}")
        return [label.replace("-", "−") for label in labels]
    for decimals in range(7):
        if np.allclose(ticks, np.round(ticks, decimals), atol=1e-6 * max(largest, 1e-12), rtol=0):
            break
    return [f"{value:.{decimals}f}".replace("-", "−") for value in ticks]
