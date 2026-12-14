#!/usr/bin/env python3
"""Charts for the defence slides (report/slides.tex), drawn from numbers in the report's tables.

The numbers are copied here, so the figures rebuild without the result files:
  slide_ladder.pdf  test Top-1 from a known user with 80 averaged repetitions to a consumer headset, single trial;
  slide_reps.pdf    test Top-1 against repetitions averaged per query k (report Table "viewings", n = 1000);
  slide_labels.pdf  validation single-trial Top-1 against labeled trials m (report Table "ladder", n = 1000);
  slide_users.pdf   validation single-trial Top-1 against training users U, with the log-linear fit extrapolated
                    to 18 and 36 users (report Table "users", 4 held-out users).

Usage: python report/make_slide_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, GRID = "#14213D", "#5F6B7A", "#E2E6EC"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#A0AAB8"  # validated categorical pair (dataviz reference palette)

plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                     "ytick.left": False, "pdf.fonttype": 42, "savefig.transparent": True})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUT / name}.pdf")


def ladder():
    rows = [("Known user,\n80 repetitions", 60.7, BLUE),
            ("New user,\n80 repetitions", 50.7, BLUE),
            ("New user,\nsingle trial", 9.5, ORANGE),
            ("New user, single trial,\nconsumer headset", 1.5, ORANGE),
            ("Chance", 0.5, GRAY)]
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 0.8, yi, f"{v:g}%", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows], color=INK)
    ax.set_xlim(0, 75)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    save(fig, "slide_ladder")


def labels():
    ms = (0, 30, 100, 300, 1000)
    M4 = (9.42, 10.22, 11.04, 11.73, 12.24)
    M3 = (9.44, 9.47, 10.10, 10.69, 11.21)
    x = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for ys, col, lab in ((M3, BLUE, "without\ncorrection"), (M4, ORANGE, "with per-user\ncorrection")):
        ax.plot(x, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        ax.annotate(lab, (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks(x, [f"{m}\n{t}" for m, t in zip(ms, ("0 s", "6 s", "20 s", "1 min", "3.3 min"))])
    ax.set_xlim(-0.3, len(ms) - 0.6)
    ax.set_ylim(9, 12.6)
    ax.set_yticks([9, 10, 11, 12])
    ax.set_xlabel("Calibration trials from the new user (presentation time)")
    ax.set_ylabel("Top-1 (%)")
    save(fig, "slide_labels")


def users():
    U = np.array([2, 4, 6, 9])
    series = (("no\ncalibration", (4.04, 6.64, 7.37, 8.47), BLUE),
              ("1 min of\ncalibration", (6.56, 8.65, 9.90, 10.77), ORANGE))
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axvspan(11.5, 50, color="#EEF1F6", lw=0)
    ax.text(13, 3.6, "extrapolated", fontsize=9, color=MUTED)
    for lab, ys, col in series:
        b, a = np.polyfit(np.log2(U), ys, 1)
        f = lambda u: a + b * np.log2(u)
        uu = np.array([2, 36])
        ax.plot(uu, f(uu), color=col, lw=1.5, ls=(0, (4, 3)))
        ax.plot(U, ys, "o", color=col, ms=6, mec="white", mew=1.2)
        for u in (18, 36):
            ax.plot(u, f(u), "o", color="white", mec=col, mew=1.8, ms=6)
            ax.annotate(f"{f(u):.1f}", (u, f(u)), xytext=(0, 7 if col == ORANGE else -14),
                        textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
        ax.annotate(lab, (36, f(36)), xytext=(14, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 6, 9, 18, 36], ["2", "4", "6", "9", "18", "36"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 50)
    ax.set_ylim(3, 16.5)
    ax.set_yticks([4, 8, 12, 16])
    ax.set_xlabel("Training users (log scale)")
    ax.set_ylabel("Top-1 (%)")
    save(fig, "slide_users")


def reps():
    ks = (1, 2, 3, 5, 10, 20, 80)
    cal = (9.5, 15.8, 20.6, 27.3, 36.1, 43.4, 50.9)
    zero = (7.9, 13.1, 17.2, 23.0, 31.1, 37.6, 44.8)
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for ys, col, lab in ((zero, BLUE, "no calibration"), (cal, ORANGE, "1 min of\ncalibration")):
        ax.plot(ks, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        ax.annotate(lab, (ks[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xscale("log")
    shown = (1, 5, 20, 80)
    ax.set_xticks(shown, [f"{k}\n{0.2 * k:g} s" for k in shown])
    ax.minorticks_off()
    ax.set_xlim(0.8, 400)
    ax.set_ylim(0, 55)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Repetitions averaged per query (presentation time)")
    ax.set_ylabel("Top-1 (%)")
    save(fig, "slide_reps")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
    labels()
    users()
    reps()
