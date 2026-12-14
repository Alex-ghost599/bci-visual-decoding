"""Shared matplotlib style for the report figures (report/figs/fig_*.py -> report/figures/*.pdf).

Text width of report/main.tex (A4, 2.3 cm margins) is 16.4 cm = 6.46 in; full-width figures use FULL_W, half-width HALF_W.
Palette: validated categorical slots from the earlier report figure (report/make_figures.py), plus neutral greys.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL_W, HALF_W = 6.46, 3.15
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # slots 1-3: zero track / cal300 (or posterior on) / third series
PURPLE, GREY, LIGHT = "#8e5bd6", "#6b6b6b", "#c9c9c9"  # slot 4, reference lines / chance, faint per-user lines
CHANCE = 0.5  # Top-1 chance (%) for 200-way retrieval

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def panel_label(ax, s):
    ax.text(-0.14, 1.04, f"({s})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
