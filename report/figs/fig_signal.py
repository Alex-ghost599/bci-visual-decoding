#!/usr/bin/env python3
"""Figure "signal" (report/figures/fig_signal.pdf): where and how much image information a single trial carries.

(a) within-user 200-way template matching, Top-1 per 20-ms bin (ceiling.json per_user D4_top1_k1 / D4_top1_k10),
    k = number of averaged viewings of the probe; 10-user mean +- SE (ddof=1), log y-axis, onset / peak from
    summary.D4_k1.mean_curve_stats;
(b) occlusion of the trained M4 model (occlusion.json): relative drop of zero-track val Top-1, per user
    100 * drop_pp / Top-1(none); mean with 95% percentile bootstrap CI over users (10k, seed 0), per-user dots;
(c) per user, 63-channel template reference at k=1 (ceiling.json per_user D2_ceiling_k1_orig) vs M4 cal300 test
    single-trial Top-1 (3-run mean over loso-STACKkP, -rep, -final); Spearman rho from summary.D3.

Usage: python report/figs/fig_signal.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "/workspace/projects/bci-visual-decoding/report/figs")
from style import *  # noqa: F401,F403

DN = Path("/workspace/data/bci/data_nature")
RES = Path("/workspace/data/bci/autoresearch")
OUT = Path("/workspace/projects/bci-visual-decoding/report/figures")
E_TAGS = ("STACKkP", "STACKkP-rep", "STACKkP-final")
INK = "#191919"

ceil = json.loads((DN / "ceiling.json").read_text())
occ = json.loads((DN / "occlusion.json").read_text())
users = ceil["summary"]["users"]
n = len(users)


def boot_ci(x, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


fig = plt.figure(figsize=(FULL_W, 2.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.15, 0.95], wspace=0.55, left=0.075, right=0.985, bottom=0.19, top=0.93)

# ---------------- (a) time-resolved template matching ----------------
ax = fig.add_subplot(gs[0])
t0 = np.array(ceil["per_user"][users[0]]["D4_bin_ms_start"], float)
tc = t0 + (t0[1] - t0[0]) / 2
stats = ceil["summary"]["D4_k1"]["mean_curve_stats"]
for key, col, lab in (("D4_top1_k10", AQUA, "$k=10$"), ("D4_top1_k1", BLUE, "$k=1$")):
    Y = np.array([ceil["per_user"][u][key] for u in users])
    m, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(n)
    ax.fill_between(tc, np.maximum(m - se, 0.05), m + se, color=col, alpha=0.25, lw=0)
    ax.plot(tc, m, color=col, lw=1.2)
    j = int(np.searchsorted(tc, 330))
    ax.annotate(lab, (tc[j], m[j]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK, va="bottom")
ax.axhline(CHANCE, color=GREY, ls="--", lw=0.8)
ax.text(1000, CHANCE * 0.88, "chance", color=GREY, fontsize=6.5, ha="right", va="top")
ax.set_yscale("log")
ax.set_ylim(0.3, 45)
ax.set_yticks([0.5, 1, 2, 5, 10, 20])
ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
ax.set_xlim(0, 1000)
on, pk = stats["onset_ms_start"], stats["peak_ms_centre"]
for x in (on, pk):
    ax.axvline(x, color=GREY, lw=0.5, ls=":")
ax.text(pk + 8, 44, f"onset {on} ms, peak {pk} ms", fontsize=6, color=INK, ha="left", va="top")
ax.set_xlabel("time after onset (ms)")
ax.set_ylabel("template Top-1 (%, log)")
panel_label(ax, "a")

# ---------------- (b) occlusion of M4 ----------------
ax = fig.add_subplot(gs[1])
S, PU = occ["summary"], occ["per_user"]
rows = [("t0-100", "0–100 ms"), ("t100-200", "100–200 ms"), ("t200-300", "200–300 ms"),
        ("t300-400", "300–400 ms"), ("t400-500", "400–500 ms"), ("t500-1000", "500–1000 ms"),
        None,
        ("post17", "post. 17 ch"), ("rand17", "random 17 ch"), ("front17", "frontal 17 ch"),
        ("fp12", "Fp1, Fp2")]
base = np.array([PU[u]["cond"]["none"]["top1"] for u in users])
ypos, labels, occ_rows = [], [], {}
y = 0.0
for r in rows:
    if r is None:
        y += 0.6
        continue
    key, lab = r
    pp = np.array([S[key]["drop_pp_per_user"][u] for u in users])
    rel = 100 * pp / base
    m, ci = rel.mean(), boot_ci(rel)
    occ_rows[key] = (m, ci, 100 * S[key]["rel_drop_of_mean"], S[key]["drop_pp_mean"], S[key]["drop_pp_ci95"])
    col = LIGHT if key == "rand17" else BLUE
    jit = (np.arange(n) - (n - 1) / 2) * 0.035
    ax.scatter(rel, y + jit, s=5, color=GREY, alpha=0.55, lw=0, zorder=2)
    ax.plot(ci, [y, y], color=INK if key != "rand17" else GREY, lw=1.0, zorder=3)
    ax.scatter([m], [y], s=22, color=col, edgecolor="white", lw=0.8, zorder=4)
    ypos.append(y)
    labels.append(lab)
    y += 1
ax.axvline(0, color=GREY, lw=0.6)
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(-10, 100)
ax.set_xlabel("Top-1 drop (% of unoccluded)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
panel_label(ax, "b")
ax.texts[-1].set_x(-0.55)

# ---------------- (c) per-user ceiling vs M4 ----------------
ax = fig.add_subplot(gs[2])
xk = np.array([ceil["per_user"][u]["D2_ceiling_k1_orig"] for u in users])
runs = {u: [json.loads((RES / f"loso-{t}-{u}.json").read_text())["cal300"]["test_single_top1_descriptive"]
            for t in E_TAGS if (RES / f"loso-{t}-{u}.json").exists()] for u in users}
yk = np.array([np.mean(runs[u]) for u in users])
nruns = sorted({len(v) for v in runs.values()})
xx = np.array([0, 42])
ax.plot(xx, xx, color=GREY, ls="-", lw=0.6)
ax.plot(xx, 0.5 * xx, color=GREY, ls="--", lw=0.6)
ax.text(15.5, 20.3, "$y=x$", fontsize=6.5, color=GREY, ha="right")
ax.text(40, 20.6, "$y=0.5x$", fontsize=6.5, color=GREY, ha="right", va="bottom")
ax.scatter(xk, yk, s=22, color=ORANGE, edgecolor="white", lw=0.8, zorder=3)
for u, a, b in zip(users, xk, yk):
    left = u in ("sub-05", "sub-06")  # avoid collisions with sub-01 / sub-03
    ax.annotate(u[-2:], (a, b), xytext=(-3 if left else 3, -1), textcoords="offset points", fontsize=5.5,
                color=GREY, ha="right" if left else "left")
D3 = ceil["summary"]["D3"]
ax.text(0.97, 0.04, f"Spearman $\\rho={D3['rho_k1']:.2f}$\n$p={D3['p_k1']:.2f}$, $n={n}$", transform=ax.transAxes,
        fontsize=6.5, va="bottom", ha="right", color=INK)
ax.set_xlim(0, 42)
ax.set_ylim(0, 22)
ax.set_xlabel("template Top-1, $k$=1 (%)", x=0.42)
ax.set_ylabel("M4 test Top-1, $m=300$ (%)")
panel_label(ax, "c")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_signal.pdf", bbox_inches=None)  # fixed canvas: tight bbox clipped the (c) x-label
fig.savefig(OUT / "fig_signal.png", dpi=200, bbox_inches=None)

# ---------------- numbers for the caption ----------------
rho_here = spearmanr(xk, yk)
print("runs per user:", nruns)
print("(a) onset start / peak centre (ms):", on, pk, "| peak k1 / k10:", stats["peak_top1"],
      ceil["summary"]["D4_k10"]["mean_curve_stats"]["peak_top1"],
      "| late/peak above chance k1:", stats["late_over_peak_above_chance"],
      "| per-user peak k1 min/max:", ceil["summary"]["D4_k1"]["peak_top1"]["min"], ceil["summary"]["D4_k1"]["peak_top1"]["max"])
print("(b) unoccluded zero-track val Top-1 mean:", base.mean(), "min/max", base.min(), base.max())
for k, (m, ci, rm, pp, ppci) in occ_rows.items():
    print(f"  {k:10s} mean per-user rel drop {m:6.1f}% CI [{ci[0]:.1f}, {ci[1]:.1f}] | rel of means {rm:6.1f}% | "
          f"drop {pp:.2f} pp CI [{ppci[0]:.2f}, {ppci[1]:.2f}]")
print("  t0-400 rel of means:", 100 * S["t0-400"]["rel_drop_of_mean"], "drop pp", S["t0-400"]["drop_pp_mean"])
print("(c) ceiling k1 mean/min/max:", xk.mean(), xk.min(), xk.max(), "| M4 mean/min/max:", yk.mean(), yk.min(), yk.max())
print("  ratio M4/ceiling mean/min/max:", (yk / xk).mean(), (yk / xk).min(), (yk / xk).max(),
      "| D3 m4_over_ceiling:", D3["m4_over_ceiling_k1"])
print("  rho here:", rho_here, "| D3 rho_k1:", D3["rho_k1"], "p", D3["p_k1"], "CI", D3["bootstrap"]["ci_rho_k1"])
print("  crosscheck max |y - D3.json_crosscheck|:", max(abs(yk[i] - D3["json_crosscheck"][u]["k1"]) for i, u in enumerate(users)))
