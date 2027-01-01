"""Theme shared by all plotting backends: fonts, sizes, palettes and the meaning of every colour.

Sizes are in points and refer to the printed figure (89 or 180 mm wide). Backends multiply all of them with the scale of
a figure, so an enlarged figure is an exact magnification of the printed one.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import matplotlib as mpl
import numpy as np

from matplotlib import font_manager
from matplotlib.colors import ListedColormap

from ._spectrum import SPECTRUM


__all__ = ["Theme", "get_theme", "set_theme", "domain_colors", "domain_palette"]

# Default palettes of scanpy for 20, 28 and 102 groups (scanpy.plotting.palettes), copied because scanpy is not a dependency
_SCANPY = (
    tuple("""#1f77b4 #ff7f0e #279e68 #d62728 #aa40fc #8c564b #e377c2 #b5bd61 #17becf #aec7e8 #ffbb78 #98df8a #ff9896 #c5b0d5
             #c49c94 #f7b6d2 #dbdb8d #9edae5 #ad494a #8c6d31""".split()),
    tuple("""#023fa5 #7d87b9 #bec1d4 #d6bcc0 #bb7784 #8e063b #4a6fe3 #8595e1 #b5bbe3 #e6afb9 #e07b91 #d33f6a #11c638 #8dd593
             #c6dec7 #ead3c6 #f0b98d #ef9708 #0fcfc0 #9cded6 #d5eae7 #f3e1eb #f6c4e1 #f79cd4 #7f7f7f #c7c7c7 #1ce6ff #336600""".split()),
    tuple("""#ffff00 #1ce6ff #ff34ff #ff4a46 #008941 #006fa6 #a30059 #ffdbe5 #7a4900 #0000a6 #63ffac #b79762 #004d43 #8fb0ff
             #997d87 #5a0007 #809693 #6a3a4c #1b4400 #4fc601 #3b5dff #4a3b53 #ff2f80 #61615a #ba0900 #6b7900 #00c2a0 #ffaa92
             #ff90c9 #b903aa #d16100 #ddefff #000035 #7b4f4b #a1c299 #300018 #0aa6d8 #013349 #00846f #372101 #ffb500 #c2ffed
             #a079bf #cc0744 #c0b9b2 #c2ff99 #001e09 #00489c #6f0062 #0cbd66 #eec3ff #456d75 #b77b68 #7a87a1 #788d66 #885578
             #fad09f #ff8a9a #d157a0 #bec459 #456648 #0086ed #886f4c #34362d #b4a8bd #00a6aa #452c2c #636375 #a3c8c9 #ff913f
             #938a81 #575329 #00fecf #b05b6f #8cd0ff #3b9700 #04f757 #c8a1a1 #1e6e00 #7900d7 #a77500 #6367a9 #a05837 #6b002c
             #772600 #d790ff #9b9700 #549e79 #fff69f #201625 #72418f #bc23ff #99adc0 #3a2465 #922329 #5b4534 #fde8dc #404e55
             #0089a3 #cb7e98 #a4e804 #324e72""".split()),
)


@dataclass(frozen=True)
class Theme:
    """
    Visual constants of all figures. Change them with :func:`set_theme`.

    Sizes and widths are in points and refer to the printed figure; colours are hexadecimal.

    Attributes
    ----------
    font_family : tuple of str
        Fonts in order of preference; those that are not installed are skipped.
    text_size, small_size, letter_size : float
        Text size of axis labels and panel titles; of tick labels, legends and annotations; and of the panel letters.
    axis_width, line_width : float
        Width of the axes with their ticks, and of lines.
    marker_size : float
        Diameter of markers.
    tick_length : float
        Length of the ticks.
    source, target : str
        Colours of the moving and the fixed section.
    primary, accent, secondary, tertiary : str
        Colours of the main result, of its contrast, and of a third and a fourth group.
    context, faint : str
        Colours of reference values, and of cells in the background.
    highlight : str
        Colour of frames and lines drawn on top of the data.
    ink : str
        Colour of text and axes.
    sequential, uncertainty, diverging, cyclic : str
        Matplotlib colour maps of magnitudes, of standard deviations and similar quantities, of signed values, and of
        angles.
    """
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
    text_size: float = 7.0                  # axis labels and panel titles
    small_size: float = 6.0                 # tick labels, legends, annotations
    letter_size: float = 8.0                # bold panel letters
    axis_width: float = 0.6
    line_width: float = 1.0
    marker_size: float = 3.0
    tick_length: float = 2.0

    source: str = "#E69F00"                 # moving section
    target: str = "#0072B2"                 # fixed section
    primary: str = SPECTRUM["blue"]         # main result
    accent: str = SPECTRUM["magenta"]       # contrast to the main result
    secondary: str = SPECTRUM["green"]
    tertiary: str = SPECTRUM["orange"]
    context: str = "#8C8C8C"                # reference values, earlier states
    faint: str = "#D9D9D9"                  # cells in the background
    highlight: str = "#D50032"              # frames and lines drawn on top of data
    ink: str = "#1A1A1A"                    # text and axes

    sequential: str = "viridis"
    uncertainty: str = "cividis"
    diverging: str = "RdBu_r"
    cyclic: str = "twilight"

    @property
    def categories(self) -> tuple[str, str, str, str]:
        """Colours of up to four groups, strongest first."""
        return self.primary, self.accent, self.secondary, self.tertiary

    @property
    def fonts(self) -> list[str]:
        """Installed fonts of ``font_family``, in order of preference."""
        installed = {font.name for font in font_manager.fontManager.ttflist}
        return [name for name in self.font_family if name in installed] or ["DejaVu Sans"]

    def rc(self, scale: float = 1.0) -> dict:
        """The theme as Matplotlib settings."""
        return {
            "font.family": "sans-serif", "font.sans-serif": self.fonts,
            "font.size": self.text_size * scale, "axes.labelsize": self.text_size * scale,
            "axes.titlesize": self.text_size * scale, "legend.fontsize": self.small_size * scale,
            "xtick.labelsize": self.small_size * scale, "ytick.labelsize": self.small_size * scale,
            "axes.linewidth": self.axis_width * scale, "lines.linewidth": self.line_width * scale,
            "xtick.major.width": self.axis_width * scale, "ytick.major.width": self.axis_width * scale,
            "xtick.major.size": self.tick_length * scale, "ytick.major.size": self.tick_length * scale,
            "lines.markersize": self.marker_size * scale, "legend.frameon": False,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": self.ink, "axes.labelcolor": self.ink, "text.color": self.ink,
            "xtick.color": self.ink, "ytick.color": self.ink,
            "axes.prop_cycle": mpl.cycler(color=self.categories), "image.cmap": self.sequential,
            "image.interpolation": "nearest",
            "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold", "mathtext.cal": "sans",
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
        }


_THEME = Theme()


def get_theme() -> Theme:
    """The active theme."""
    return _THEME


def set_theme(theme: Theme | None = None, **changes) -> Theme:
    """
    Replace the active theme, or change single values of it.

    Parameters
    ----------
    theme : Theme, optional
        New theme (default: the active one).
    **changes
        Fields of :class:`Theme` with their new values.

    Returns
    -------
    Theme
        The active theme.

    Examples
    --------
    >>> set_theme(font_family=("Inter",), source=SPECTRUM["orange"])
    >>> set_theme(Theme())                                      # back to the defaults
    """
    global _THEME
    unknown = set(changes) - {f.name for f in fields(Theme)}
    if unknown:
        raise TypeError(f"unknown theme values: {sorted(unknown)}")
    _THEME = replace(theme or _THEME, **changes)
    return _THEME


# ---------------------------------------------------------------- colours of the domains
def domain_colors(n: int, domain_model=None, level: int | None = None) -> list[str]:
    """
    One colour per domain, from scanpy's default palettes.

    With a fitted :class:`manta.DomainModel`, a domain of a coarser level has the colour of the largest domain that was merged into it, so the
    levels of the hierarchy can be compared.

    Parameters
    ----------
    n : int
        Number of domains (not used if ``domain_model`` is given). Above 102 the colours repeat.
    domain_model : DomainModel, optional
        Fitted domains.
    level : int, optional
        Hierarchy level of ``domain_model``, given as its number of domains (default: the finest).

    Returns
    -------
    list of str
        Hexadecimal colours in the order of the domains.
    """
    if domain_model is None:
        return slice_colors(max(int(n), 1))
    colors = slice_colors(domain_model.n_domains)
    shares = np.where(domain_model.membership(level) > 0, domain_model.frequencies_[:, None], -1.0)          # (fine domain, domain of the level)
    return [colors[k] for k in shares.argmax(0)]


def slice_colors(n: int) -> list[str]:
    """One colour per slice: the first ``n`` of scanpy's smallest default palette that is large enough; above 102 the colours repeat."""
    colors = next((palette for palette in _SCANPY if n <= len(palette)), _SCANPY[-1])
    return [colors[k % len(colors)] for k in range(n)]


def domain_palette(n: int, domain_model=None, level: int | None = None) -> ListedColormap:
    """
    The colours of :func:`domain_colors` as a Matplotlib colour map.

    Parameters
    ----------
    n, domain_model, level : see :func:`domain_colors`
        Number of domains, and optionally the fitted domains and a hierarchy level.

    Returns
    -------
    matplotlib.colors.ListedColormap
        Colour map with one entry per domain.
    """
    return ListedColormap(domain_colors(n, domain_model, level), name=f"manta_domains_{n}")
