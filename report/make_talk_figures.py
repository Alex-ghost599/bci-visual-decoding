#!/usr/bin/env python3
"""Charts made only for the 10-slide talk (report/talk.tex); the other talk charts come from make_slide_figures.py.

  talk_staircase.pdf known person, 80 repetitions: ATM-S baseline -> improved recipe -> one shared model ->
                    middle-CLIP-layer target -> + hubness correction (docs/RESULTS.md on branch main, test Top-1).
  talk_teachers.pdf  known person: which image representation the EEG is matched to (docs/RESULTS.md, main).
  talk_reps.pdf      Top-1 against repetitions averaged: known-person ATM-S baseline (repetition_curve_results.md)
                     and our new-person decoder with its fit 1/d'^2 = a/k + b (kcurve_stats.json, as slide_reps).
  talk_users.pdf    forecast: new-person Top-1 (validation, single trials, 300 calibration trials, 4 held-out people)
                    against training people U in {2, 4, 6, 9}, with a log-linear fit a + b log2 U and a saturating fit
                    A - B/U extrapolated to 36 people (report Fig. "budget" (c); means as make_slide_figures.users).
  talk_peruser.pdf  test single-trial Top-1 with 300 calibration trials, per held-out user: the cross-user baseline
                    (ATM-S trained on the other 9 users, result tag "base") against the final model (tags STACKkP,
                    STACKkP-rep, STACKkP-final, mean of 3 runs), as in scripts/final_tables.py.

Usage: python report/make_talk_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
RES = Path("/workspace/data/bci/autoresearch")
SUBJ = [f"sub-{i:02d}" for i in range(1, 11)]
KEY = "test_single_top1_descriptive"
INK, MUTED, GRID = "#14213D", "#5F6B7A", "#E2E6EC"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#A0AAB8"

plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                     "ytick.left": False, "pdf.fonttype": 42, "savefig.transparent": True})


def score(tag: str, s: str, track: str) -> float:
    return float(json.loads((RES / f"loso-{tag}-{s}.json").read_text())[track][KEY])


def peruser():
    base = np.array([score("base", s, "cal300") for s in SUBJ])
    final = np.array([np.mean([score(t, s, "cal300") for t in ("STACKkP", "STACKkP-rep", "STACKkP-final")])
                      for s in SUBJ])
    print("baseline", base.round(2), base.mean().round(2))
    print("final   ", final.round(2), final.mean().round(2))
    order = np.argsort(final)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    x = np.arange(len(SUBJ))
    for xi, j in zip(x, order):
        ax.plot([xi, xi], [base[j], final[j]], color=GRID, lw=2.2, zorder=1)
    ax.plot(x, base[order], "o", color=BLUE, ms=6.5, mec="white", mew=1.2, zorder=2, label="baseline")
    ax.plot(x, final[order], "o", color=ORANGE, ms=6.5, mec="white", mew=1.2, zorder=2, label="our decoder")
    ax.axhline(0.5, color=GRAY, ls=(0, (4, 3)), lw=1)
    ax.text(len(SUBJ) - 1.5, 0.75, "chance 0.5%", color=MUTED, fontsize=8.5, ha="right", va="bottom")
    for v, col in ((final.mean(), ORANGE), (base.mean(), BLUE)):
        ax.plot([-0.4, len(SUBJ) - 0.6], [v, v], color=col, lw=0.9, ls=(0, (1, 2)), zorder=0)
        ax.text(len(SUBJ) - 0.4, v, f"mean\n{v:.1f}%", color=col, fontsize=9, fontweight="bold", va="center")
    ax.set_xticks(x, [str(i + 1) for i in range(len(SUBJ))])
    ax.set_xlabel("Held-out person (sorted by our accuracy)")
    ax.set_ylabel("Top-1 (%)")
    ax.set_ylim(0, 15)
    ax.set_xlim(-0.6, len(SUBJ) + 0.6)
    ax.set_yticks([0, 5, 10, 15])
    ax.legend(loc="upper left", frameon=False, fontsize=9, handletextpad=0.2)
    fig.savefig(OUT / "talk_peruser.pdf", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUT / 'talk_peruser.pdf'}")


def staircase():
    steps = [("ATM-S\nbaseline", 25.2), ("better\ntraining\nrecipe", 38.6), ("one model\nfor all\npeople", 42.5),
             ("middle\nCLIP layer\nas target", 49.0), ("+ hubness\ncorrection", 60.7)]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    prev = 0
    for i, (lab, v) in enumerate(steps):
        col = BLUE if i < 3 else ORANGE
        if i == 0:
            ax.bar(i, v, color=GRAY, width=0.62)
        else:
            ax.bar(i, prev, color=GRID, width=0.62)
            ax.bar(i, v - prev, bottom=prev, color=col, width=0.62)
            ax.text(i, v + 1.2, f"+{v - prev:.1f}", ha="center", fontsize=8.5, color=col, fontweight="bold")
        ax.text(i, -2.5, f"{v:.1f}%", ha="center", va="top", fontsize=9.5, color=INK, fontweight="bold")
        prev = v
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=8, color=MUTED)
    ax.tick_params(axis="x", length=0, pad=16)
    ax.set_ylim(0, 68)
    ax.set_axisbelow(True)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Top-1 (%)")
    ax.spines["bottom"].set_visible(False)
    fig.savefig(OUT / "talk_staircase.pdf", bbox_inches="tight", pad_inches=0.02)


def teachers():
    rows = [("DINOv2, final token", 31.2, GRAY), ("CLIP on blurred images", 39.8, GRAY),
            ("CLIP, final embedding", 42.5, BLUE), ("CLIP, 4th block from the end", 49.0, ORANGE)]
    fig, ax = plt.subplots(figsize=(3.9, 1.9))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 1, yi, f"{v:.1f}%", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows], color=INK, fontsize=9)
    ax.set_xlim(0, 60)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    fig.savefig(OUT / "talk_teachers.pdf", bbox_inches="tight", pad_inches=0.02)


def reps():
    from scipy.stats import norm
    z = np.linspace(-10, 30, 40001)
    dz = z[1] - z[0]
    logphi = 199 * norm.logcdf(z)
    dg = np.linspace(0, 12, 2401)
    pg = np.array([np.sum(norm.pdf(z - c) * np.exp(logphi)) * dz for c in dg])
    keep = np.r_[True, np.diff(pg) > 0] & (pg < 1 - 1e-9)
    dg, pg = dg[keep], pg[keep]
    fit = json.loads(Path("/workspace/data/bci/data_nature/kcurve_stats.json").read_text())["M4_fit"]["cal300"]["pooled"]
    kk = np.geomspace(1, 80, 200)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    known = ([1, 2, 5, 10, 20, 40, 80], [8.32, 12.21, 17.92, 20.96, 23.29, 24.54, 25.15])
    ax.plot(known[0], known[1], "-o", color=BLUE, lw=1.8, ms=5.5, mec="white", mew=1.1)
    ax.annotate("baseline,\nknown person", (80, 25.15), xytext=(8, -4), textcoords="offset points", va="center",
                fontsize=9, color=BLUE)
    pure = 100 * np.interp(fit["dprime"][0] * np.sqrt(kk), dg, pg)
    ax.plot(kk, pure, color=GRAY, lw=1.3, ls=(0, (4, 3)))
    ax.text(5.6, 57, "if averaging only\nremoved noise", ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.plot(kk, 100 * np.interp(1 / np.sqrt(fit["a"] / kk + fit["b"]), dg, pg), color=ORANGE, lw=1.8)
    ax.plot(fit["k"], fit["acc"], "o", color=ORANGE, ms=5.5, mec="white", mew=1.1)
    ax.annotate("ours,\nnew person", (80, fit["acc"][-1]), xytext=(8, 2), textcoords="offset points", va="center",
                fontsize=9, color=ORANGE)
    ax.set_xscale("log")
    shown = (1, 5, 20, 80)
    ax.set_xticks(shown, [f"{k}\n{0.2 * k:g} s" for k in shown])
    ax.minorticks_off()
    ax.set_xlim(0.8, 400)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Repetitions averaged per decision (stimulus time)")
    ax.set_ylabel("Top-1 (%)")
    fig.savefig(OUT / "talk_reps.pdf", bbox_inches="tight", pad_inches=0.02)


def users():
    U = np.array([2, 4, 6, 9])
    ys = np.array([6.5625, 8.65, 9.9, 10.775])
    b, a = np.polyfit(np.log2(U), ys, 1)
    negB, A = np.polyfit(1.0 / U, ys, 1)
    f_log = lambda u: a + b * np.log2(u)
    f_sat = lambda u: A + negB / u
    print("log-linear 18/36:", f_log(18).round(1), f_log(36).round(1), " saturating:", f_sat(18).round(1),
          f_sat(36).round(1), " slope per doubling:", round(b, 2))
    fig, ax = plt.subplots(figsize=(4.7, 2.9))
    ax.axvspan(10.5, 60, color="#EEF1F6", lw=0)
    ax.text(13, 5.0, "forecast (not measured)", fontsize=8.5, color=MUTED)
    ax.text(2.0, 5.0, "measured", fontsize=8.5, color=MUTED)
    uu = np.geomspace(9, 36, 60)
    um = np.geomspace(2, 9, 40)
    ax.plot(um, f_log(um), color=ORANGE, lw=1.0, alpha=0.5)
    ax.plot(uu, f_log(uu), color=ORANGE, lw=1.8, ls=(0, (4, 3)))
    ax.plot(uu, f_sat(uu), color=ORANGE, lw=1.8, ls=(0, (1, 2)))
    ax.plot(U, ys, "o", color=ORANGE, ms=7, mec="white", mew=1.2, zorder=3)
    for f, lab in ((f_log, "if the trend continues"), (f_sat, "if it levels off")):
        ax.plot([36], [f(36)], "o", color="white", mec=ORANGE, mew=1.6, ms=6.5, zorder=3)
        ax.annotate(f"{f(36):.1f}%  {lab}", (36, f(36)), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK, fontweight="bold")
    ax.annotate(f"{ys[-1]:.1f}% today", (9, ys[-1]), xytext=(-6, 9), textcoords="offset points", ha="right",
                fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xscale("log", base=2)
    ticks = [2, 4, 9, 18, 36]
    ax.set_xticks(ticks, ["2\n19 h", "4\n39 h", "9\n87 h", "18\n175 h", "36\n350 h"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 150)
    ax.set_ylim(4, 16.5)
    ax.set_yticks([5, 10, 15])
    ax.set_xlabel("Training people (lab time to record them)")
    ax.set_ylabel("Top-1, new person (%)")
    fig.savefig(OUT / "talk_users.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    users()
    peruser()
    staircase()
    teachers()
    reps()
