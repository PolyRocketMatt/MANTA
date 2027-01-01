"""The spectrum: eight colours that fit together, and a gradient from each of them to one common grey.

The colours are built in OKLCH (lightness, chroma, hue), in which equal steps look equally large. All gradients end in the same grey, so gradients of
different hues can be mixed in one figure. Importing this module registers the gradients with Matplotlib as ``"manta_blue"``, ``"manta_magenta"``, ...,
and all hues in one map as ``"manta_spectrum"``, so that every function with an argument ``cmap`` accepts these names.
"""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, to_hex

__all__ = ["SPECTRUM", "shades"]

# Lightness, chroma and hue, in the order in which groups get their colour. Lightness and hue were searched within the natural range of every colour
# for the largest distance of the closest pair, in normal vision and with red-green colour blindness.
_HUES = {
    "blue": (0.561, 0.150, 252.0),
    "magenta": (0.539, 0.190, 345.0),
    "green": (0.511, 0.130, 152.0),
    "orange": (0.692, 0.165, 50.0),
    "violet": (0.430, 0.170, 295.0),
    "cyan": (0.685, 0.105, 213.5),
    "red": (0.559, 0.190, 30.0),
    "gold": (0.775, 0.145, 95.0),
}
_GREY = 0.80                                                # lightness of the common grey, dark enough to be seen as a line on white
_BY_HUE = ("violet", "blue", "cyan", "green", "gold", "orange", "red", "magenta")


def _oklch_to_rgb(lightness: float, chroma: float, hue: float) -> np.ndarray:
    """sRGB colour (0..1) of an OKLCH triple; the chroma is reduced until the colour can be displayed."""
    while True:
        a, b = chroma * np.cos(np.deg2rad(hue)), chroma * np.sin(np.deg2rad(hue))
        l, m, s = (np.array([lightness + 0.3963377774 * a + 0.2158037573 * b, lightness - 0.1055613458 * a - 0.0638541728 * b,
                             lightness - 0.0894841775 * a - 1.2914855480 * b])) ** 3
        linear = np.array([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                           -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                           -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s])
        if chroma < 1e-3 or (linear.min() >= -1e-4 and linear.max() <= 1 + 1e-4):
            linear = np.clip(linear, 0, 1)
            return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        chroma *= 0.98


def _fade(hue: str, t) -> np.ndarray:
    """Colours at the positions ``t`` from the full colour (0) to the grey (1). The chroma fades later than the lightness, which keeps the middle clean."""
    lightness, chroma, angle = _HUES[hue]
    return np.array([_oklch_to_rgb(lightness + (_GREY - lightness) * x, chroma * (1 - x) ** 0.8, angle) for x in t])


SPECTRUM = {hue: to_hex(_fade(hue, [0.0])[0]) for hue in _HUES}


def shades(hue: str, n: int) -> list[str]:
    """
    Shades of one colour for ordered groups, such as the sections of a donor or the values of a parameter.

    The shades end just before the grey, so that the last one still shows its hue. Gold, orange and cyan are light themselves and give about
    three shades that are easy to tell apart, the other colours about five.

    Parameters
    ----------
    hue : str
        Name of a colour in ``SPECTRUM``.
    n : int
        Number of shades.

    Returns
    -------
    list of str
        Hexadecimal colours from the full colour towards grey.

    Examples
    --------
    >>> shades("blue", 3)
    ['#2176c9', '#6a98cd', '#acb8c5']
    """
    if hue not in _HUES:
        raise ValueError(f"unknown colour {hue!r}; choose from {list(_HUES)}")
    return [to_hex(color) for color in _fade(hue, np.linspace(0, 0.9, n))]


def _register() -> None:
    """Add the colour maps to Matplotlib: from grey (low) to each colour (high), and through all hues."""
    maps = {f"manta_{hue}": _fade(hue, np.linspace(1, 0, 33)) for hue in _HUES}
    maps["manta_spectrum"] = [SPECTRUM[hue] for hue in _BY_HUE]
    for name, colors in maps.items():
        if name not in colormaps:                                                       # the module may be loaded twice
            colormaps.register(LinearSegmentedColormap.from_list(name, colors))


_register()
