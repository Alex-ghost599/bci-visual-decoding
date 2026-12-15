#!/usr/bin/env python3
"""Charts for the defence slides (report/slides.tex), drawn from numbers in the report (report/main.tex).

Most numbers are copied here (each with its source); slide_reps and slide_signal read the data_nature JSONs:
  slide_ladder.pdf   test Top-1 from a known user with 80 averaged repetitions to a consumer headset, single trial;
  slide_signal.pdf   within-user template-matching Top-1 per 20-ms bin, k = 1 and k = 10 (ceiling.json, as
                     report/figs/fig_signal.py reads it);
  slide_reps.pdf     test Top-1 against repetitions averaged per query k, with the pooled fit 1/d'^2 = a/k + b and
                     the pure-averaging curve (kcurve_stats.json M4_fit.*.pooled; report Table "viewings");
  slide_labels.pdf   validation single-trial Top-1 against calibration trials m, room time (report Table "ladder");
  slide_sessions.pdf variance shares of a user's embedding offset (report Fig. 6a, varcomp.json);
  slide_users.pdf    validation single-trial Top-1 against training users U, with the log-linear and saturating
                     A - B/U fits extrapolated to 18 and 36 users (report Fig. "budget" (c), 4 held-out users).

Usage: python report/make_slide_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

OUT = Path(__file__).resolve().parent / "figures"
DN = Path("/workspace/data/bci/data_nature")
INK, MUTED, GRID = "#14213D", "#5F6B7A", "#E2E6EC"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#A0AAB8"  # validated categorical pair (dataviz reference palette)
AQUA = "#00b894"  # third series slot, as report/figs/style.py
SHADE = "#EEF1F6"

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
    room = ("0 s", "10 s", "35 s", "1.7 min", "5.8 min")  # 0.346 s of room time per presentation (report)
    x = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for ys, col, lab in ((M3, BLUE, "adapter only\n(M3)"), (M4, ORANGE, "+ per-user\ncorrection (M4)")):
        ax.plot(x, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        ax.annotate(lab, (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks(x, [f"{m}\n{t}" for m, t in zip(ms, room)])
    ax.set_xlim(-0.3, len(ms) - 0.6)
    ax.set_ylim(9, 12.6)
    ax.set_yticks([9, 10, 11, 12])
    ax.set_xlabel("Calibration trials from the new user (time in the room)")
    ax.set_ylabel("Top-1 (%)")
    save(fig, "slide_labels")


def users():
    U = np.array([2, 4, 6, 9])
    # Means over the 4 held-out users at full precision (report/make_figures.py per_user, as report/figs/fig_budget.py;
    # rounded: 4.04, 6.64, 7.37, 8.47 and 6.56, 8.65, 9.90, 10.77). Predictions at 18 / 36 users are printed as in
    # report/main.tex (log-linear 10.6 / 12.7 and 12.9 / 14.8; saturating 8.8 / 9.1 and 11.1 / 11.4).
    series = (("no calibration", (4.0375, 6.6375, 7.375, 8.475), BLUE, ("10.6", "12.7"), ("8.8", "9.1")),
              ("300 calibration trials", (6.5625, 8.65, 9.9, 10.775), ORANGE, ("12.9", "14.8"), ("11.1", "11.4")))
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axvspan(11.5, 70, color=SHADE, lw=0)
    ax.text(12.3, 3.5, "extrapolated", fontsize=9, color=MUTED)
    uu = np.geomspace(2, 36, 100)
    for lab, ys, col, txt_log, txt_sat in series:
        b, a = np.polyfit(np.log2(U), ys, 1)
        negB, A = np.polyfit(1.0 / U, ys, 1)
        f_log = lambda u: a + b * np.log2(u)
        f_sat = lambda u: A + negB / u
        ax.plot(uu, f_log(uu), color=col, lw=1.5, ls=(0, (4, 3)))
        ax.plot(uu, f_sat(uu), color=col, lw=1.5, ls=(0, (1, 2)))
        ax.plot(U, ys, "o", color=col, ms=6, mec="white", mew=1.2, label=lab.replace("\n", " "))
        for f in (f_log, f_sat):
            ax.plot([18, 36], [f(18), f(36)], "o", color="white", mec=col, mew=1.6, ms=5.5, zorder=3)
        for f, t in ((f_log, txt_log[1]), (f_sat, txt_sat[1])):
            ax.annotate(t, (36, f(36)), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5,
                        fontweight="bold", color=INK)
    ax.plot([], [], color=MUTED, lw=1.5, ls=(0, (4, 3)), label="log-linear fit")
    ax.plot([], [], color=MUTED, lw=1.5, ls=(0, (1, 2)), label="saturating $A - B/U$")
    ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=2.2, labelspacing=0.3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 6, 9, 18, 36], ["2", "4", "6", "9", "18", "36"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 70)
    ax.set_ylim(3, 16.5)
    ax.set_yticks([4, 8, 12, 16])
    ax.set_xlabel("Training users (log scale)")
    ax.set_ylabel("Top-1 (%)")
    save(fig, "slide_users")


# 200-alternative equal-variance model, exactly as scripts/data_nature/kcurve_stats.py: P_c(d') tabulated and inverted.
_z = np.linspace(-10, 30, 40001)
_dz = _z[1] - _z[0]
_logPhiN = (200 - 1) * norm.logcdf(_z)
_DG = np.linspace(0, 12, 4801)
_PG = np.concatenate([np.sum(norm.pdf(_z[None] - c[:, None]) * np.exp(_logPhiN)[None], 1) * _dz
                      for c in np.array_split(_DG, 60)])
_keep = np.r_[True, np.diff(_PG) > 0] & (_PG < 1 - 1e-9)
_DG, _PG = _DG[_keep], _PG[_keep]


def d2acc(d):
    return np.interp(d, _DG, _PG)


def reps():
    # Points and pooled fits: kcurve_stats.json M4_fit.{zero,cal300}.pooled (zero a = 0.513, b = 0.154;
    # cal300 a = 0.431, b = 0.137); test set, new users, mean of 10 users.
    fit = json.loads((DN / "kcurve_stats.json").read_text())["M4_fit"]
    kk = np.geomspace(1, 80, 200)
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for track, col, lab in (("zero", BLUE, "no calibration"), ("cal300", ORANGE, "300 calibration\ntrials")):
        P = fit[track]["pooled"]
        ks, acc = np.array(P["k"]), np.array(P["acc"])
        ax.plot(kk, 100 * d2acc(1 / np.sqrt(P["a"] / kk + P["b"])), color=col, lw=1.8)
        if track == "cal300":
            pure = 100 * d2acc(P["dprime"][0] * np.sqrt(kk))
            ax.plot(kk, pure, color=GRAY, lw=1.4, ls=(0, (4, 3)))
            j = int(np.searchsorted(kk, 3))
            ax.annotate("pure averaging\n(noise only)", (kk[j], pure[j]), xytext=(-8, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=MUTED)
        ax.plot(ks, acc, "o", color=col, ms=6, mec="white", mew=1.2)
        ax.annotate(lab, (ks[-1], acc[-1]), xytext=(8, 5 if track == "cal300" else -3), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_xscale("log")
    shown = (1, 5, 20, 80)
    ax.set_xticks(shown, [f"{k}\n{0.2 * k:g} s" for k in shown])
    ax.minorticks_off()
    ax.set_xlim(0.8, 400)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Repetitions averaged per query (presentation time)")
    ax.set_ylabel("Top-1 (%)")
    save(fig, "slide_reps")


def signal():
    # ceiling.json per_user D4_top1_k1 / D4_top1_k10 (as report/figs/fig_signal.py); peak bin from
    # summary.D4_k1.mean_curve_stats (100-120 ms).
    ceil = json.loads((DN / "ceiling.json").read_text())
    users = ceil["summary"]["users"]
    t0 = np.array(ceil["per_user"][users[0]]["D4_bin_ms_start"], float)
    tc = t0 + (t0[1] - t0[0]) / 2
    st = ceil["summary"]["D4_k1"]["mean_curve_stats"]
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axvspan(st["peak_ms_start"], st["peak_ms_start"] + 20, color=SHADE, lw=0)
    for key, col, lab in (("D4_top1_k10", AQUA, "10 repetitions"), ("D4_top1_k1", BLUE, "single trial")):
        m = np.array([ceil["per_user"][u][key] for u in users]).mean(0)
        ax.plot(tc, m, color=col, lw=2)
        j = int(np.argmax(m))
        ax.annotate(f"{lab}: peak {m[j]:.1f}%", (tc[j], m[j]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.text(st["peak_ms_start"] + 24, 0.36, f"peak {st['peak_ms_start']}–{st['peak_ms_start'] + 20} ms",
            fontsize=8.5, color=MUTED, va="center")
    ax.axhline(0.5, color=GRAY, ls=(0, (4, 3)), lw=1)
    ax.text(1000, 0.5 * 0.85, "chance 0.5%", color=MUTED, fontsize=8.5, ha="right", va="top")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 45)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlim(0, 1000)
    ax.set_xlabel("Time after image onset (ms)")
    ax.set_ylabel("Top-1 within a person (%, log)")
    save(fig, "slide_signal")


def sessions():
    # Variance shares of a user's embedding offset: report Fig. 6a (varcomp.json): 93.5 / 6.5 / 0.05 %.
    rows = [("Between users", 93.5, BLUE), ("Between sessions,\nsame day", 6.5, ORANGE),
            ("Between days", 0.05, INK)]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 1.5, yi, f"{v:g}%", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows], color=INK)
    ax.set_xlim(0, 110)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Variance of a user's embedding offset", fontsize=10, color=MUTED, loc="left")
    save(fig, "slide_sessions")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
    labels()
    users()
    reps()
    signal()
    sessions()
