"""Figure style of the report: MANTA's plotting functions with the report's fonts, sizes and colours."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import font_manager

import manta
import manta.plotting.alignment as _alignment
from common import RAW, REPORT

for _font in (RAW / "fonts").glob("Inter-*.ttf"):                 # written by fonts.py: same typeface as the document
    font_manager.fontManager.addfont(_font)

SOURCE, TARGET = "#E69F00", "#0072B2"          # moving section / reference section, everywhere in the report
ACCENT, MID, GREY, RED, GREEN = "#1F3A5F", "#2E6DA4", "#5A5A5A", "#D50032", "#009E73"
STAGES = {"representation": "#56B4E9", "domains": "#009E73", "rigid": "#CC79A7", "image": "#0072B2", "point": "#E69F00",
          "posterior": "#5A5A5A"}
WIDTH = 6.3                                    # text width in inches

manta.plotting.set_style(8)
_alignment.SOURCE_COLOR, _alignment.TARGET_COLOR = SOURCE, TARGET
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "pdf.fonttype": 42, "savefig.dpi": 450, "axes.titlepad": 6, "mathtext.fontset": "stixsans"})


def save(fig, name):
    path = REPORT / "figures" / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name, round(path.stat().st_size / 1e6, 2), "MB", flush=True)


def letters(axes, dx=0, start=0):
    """Bold panel letter at the upper-left corner, followed by the (left-aligned) panel title. dx in points."""
    for i, ax in enumerate(np.ravel(axes)):
        title = ax.get_title()
        ax.set_title("")
        ax.annotate("abcdefghijklmnopqrstuvwxyz"[start + i], (0, 1), (dx, 4), xycoords="axes fraction", textcoords="offset points",
                    fontsize=9, fontweight="bold", ha="left", va="baseline", color=ACCENT)
        if title:
            ax.annotate(title, (0, 1), (dx + 11, 4), xycoords="axes fraction", textcoords="offset points", fontsize=7.5, ha="left", va="baseline")


def scalebar(ax, length=1000, label=None, loc=(0.07, 0.04), color="k"):
    """Horizontal bar of ``length`` data units, anchored in axes coordinates."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    x, y = x0 + loc[0] * (x1 - x0), y0 + loc[1] * (y1 - y0)
    ax.plot([x, x + length], [y, y], color=color, lw=1.4, solid_capstyle="butt", zorder=20)
    ax.text(x + length / 2, y + 0.015 * (y1 - y0), label or (f"{length / 1000:g} mm" if length >= 1000 else f"{length:g} µm"),
            ha="center", va="bottom", fontsize=6, color=color, zorder=20, bbox=dict(fc="w", ec="none", alpha=0.8, pad=0.5))
