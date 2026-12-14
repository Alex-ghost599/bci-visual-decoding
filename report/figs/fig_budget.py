#!/usr/bin/env python3
"""Figure "budget": what each user-side and developer-side resource buys (val single-trial Top-1, %).

(a) labelled trials m at n = 4000 unlabelled: recentring only, pooled posterior, per-user LOO-tuned posterior,
    full hypernetwork posterior (posterior_STACKk.json, cells n4000_m{m}_k1; 10 users), and the (n, m)-only
    hypernetwork (ablations.json summary.G2.n4000_m{300,1000}_k1.acc.nm; 10 users).
(b) unlabelled trials n, recentring only, zero labels (ablations.json summary.G1.acc); per-user lines + mean.
(c) training users U for the 4 held-out users sub-01/03/05/07, M4 zero / cal300 (SU-STACKkP-U{U}, U = 9 from
    the STACKkP runs, as report/make_figures.py), fits y = a + b log2 U and y = A - B/U on the 4 means,
    extended to U = 36; top axis = U x mean room hours per user (structure.json summary.per_user.room_h.mean).
Error bars: mean +- SE over held-out users (population SD / sqrt(n_users)), as in make_figures.py.

Usage: python report/figs/fig_budget.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/projects/bci-visual-decoding/report/figs")
sys.path.insert(0, "/workspace/projects/bci-visual-decoding/report")
from style import *  # noqa: F401,F403
from make_figures import LITE, SUBJ, per_user  # reuse the users-scaling loaders exactly

RES = Path("/workspace/data/bci/autoresearch")
DN = Path("/workspace/data/bci/data_nature")
OUT = Path("/workspace/projects/bci-visual-decoding/report/figures/fig_budget.pdf")
INK = "#191919"


def mse(Y):
    Y = np.asarray(Y, float)
    return Y.mean(0), Y.std(0) / np.sqrt(len(Y))


def main():
    post = json.loads((RES / "posterior_STACKk.json").read_text())
    abl = json.loads((DN / "ablations.json").read_text())
    struct = json.loads((DN / "structure.json").read_text())
    room_h = struct["summary"]["per_user"]["room_h"]["mean"]
    assert abl["users"] == SUBJ and list(post["users"]) == SUBJ
    report = {}

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), gridspec_kw={"width_ratios": [1.15, 0.8, 1.25]})

    # ---------------- (a) labels m
    ax = axes[0]
    ms = (0, 30, 100, 300, 1000)
    x = np.arange(len(ms))
    meth = (("recentre", "recentring only", BLUE, "o", -0.15),
            ("pooled", "pooled posterior", AQUA, "v", -0.05),
            ("loo", "per-user LOO posterior", PURPLE, "D", 0.05),
            ("hyper", "hypernetwork posterior", ORANGE, "s", 0.15))
    for key, lab, col, mk, dx in meth:
        Y = [[post["users"][s]["cells"][f"n4000_m{m}_k1"][key] for m in ms] for s in SUBJ]
        mu, se = mse(Y)
        report[f"a_{key}"] = dict(zip(ms, zip(mu.round(3), se.round(3))))
        ax.errorbar(x + dx, mu, yerr=se, color=col, marker=mk, ms=3.2, lw=1.2, capsize=1.2, label=lab)
    nm_m = (300, 1000)
    Ynm = np.array([abl["summary"]["G2"][f"n4000_m{m}_k1"]["acc"]["nm"]["per_user"] for m in nm_m]).T
    mu, se = mse(Ynm)
    report["a_nm"] = dict(zip(nm_m, zip(mu.round(3), se.round(3))))
    ax.errorbar(np.array([3, 4]) + 0.25, mu, yerr=se, color=ORANGE, marker="s", mfc="white", ms=3.2, lw=0,
                elinewidth=1.0, capsize=1.2, label="hypernetwork, $(n,m)$ only")
    ax.set_xticks(x, [str(m) for m in ms])
    ax.set_xlim(-0.4, len(ms) - 0.5)
    ax.set_xlabel("labelled trials $m$ ($n=4000$)")
    ax.set_ylabel("val single-trial Top-1 (%)")
    ax.set_ylim(8.3, 13.6)
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.4, borderaxespad=0.1, labelspacing=0.2,
              handletextpad=0.4)
    panel_label(ax, "a")

    # ---------------- (b) unlabelled n, recentring only
    ax = axes[1]
    ns = ("n0", "n50", "n200", "n4000")
    xb = np.arange(len(ns))
    Yb = np.array([abl["summary"]["G1"]["acc"][k]["per_user"] for k in ns]).T
    for row in Yb:
        ax.plot(xb, row, color=LIGHT, lw=0.7, zorder=1)
    mu, se = mse(Yb)
    report["b"] = dict(zip(ns, zip(mu.round(3), se.round(3))))
    ax.errorbar(xb, mu, yerr=se, color=BLUE, marker="o", ms=3.2, lw=1.6, capsize=1.2, zorder=3)
    ax.text(0.03, 0.99, "grey: each user\nblue: mean", transform=ax.transAxes, fontsize=6, color=INK, va="top")
    ax.set_xticks(xb, [k[1:] for k in ns])
    ax.set_xlim(-0.3, len(ns) - 0.4)
    ax.set_ylim(top=Yb.max() + 2.2)  # headroom so the key text clears the top user's line
    ax.set_xlabel("unlabelled trials $n$ ($m=0$)")
    ax.set_ylabel("Top-1 (%)")
    panel_label(ax, "b")

    # ---------------- (c) training users U (make_figures.py logic: STACKkP for U = 9, SU-STACKkP-U{U} otherwise)
    ax = axes[2]
    Us = np.array([2, 4, 6, 9])
    Uf = np.geomspace(2, 36, 200)
    for track, col, mk, lab in (("zero", BLUE, "o", "M4, $m=0$"), ("cal300", ORANGE, "s", "M4, $m=300$")):
        cols = []
        for U in Us:
            tags = ("STACKkP",) if U == 9 else (f"SU-STACKkP-U{U}",)
            cols.append(per_user(RES, tags, LITE, lambda r: r[track]["val_single_top1"]))
        Y = np.stack(cols, 1)
        mu, se = mse(Y)
        ax.errorbar(Us, mu, yerr=se, color=col, marker=mk, ms=3.2, lw=1.6, capsize=1.2, zorder=3)
        b_log, a_log = np.polyfit(np.log2(Us), mu, 1)
        negB, A = np.polyfit(1.0 / Us, mu, 1)
        f_log = lambda u: a_log + b_log * np.log2(u)
        f_sat = lambda u: A + negB / u
        for f, ls in ((f_log, "--"), (f_sat, ":")):
            ax.plot(Uf, f(Uf), color=col, lw=0.9, ls=ls, zorder=2)
            for u in (18, 36):
                ax.plot([u], [f(u)], marker="o", ms=2.2, color=col, zorder=3)
                up = track == "cal300"
                off, ha, va = ((3, 0), "left", "center") if u == 36 else ((-1, 4 if up else -4), "right",
                                                                         "bottom" if up else "top")
                ax.annotate(f"{f(u):.1f}", (u, f(u)), xytext=off, textcoords="offset points",
                            fontsize=5.8, color=INK, ha=ha, va=va)
        res_log = mu - f_log(Us)
        res_sat = mu - f_sat(Us)
        report[f"c_{track}"] = dict(
            mean_se=dict(zip(Us.tolist(), zip(mu.round(3), se.round(3)))),
            per_user=dict(zip(LITE, Y.round(3).tolist())),
            log2=dict(a=round(a_log, 3), b_per_doubling=round(b_log, 3), U18=round(f_log(18), 3),
                      U36=round(f_log(36), 3), rmse=round(float(np.sqrt(np.mean(res_log ** 2))), 3)),
            sat=dict(A=round(A, 3), B=round(-negB, 3), U18=round(f_sat(18), 3), U36=round(f_sat(36), 3),
                     rmse=round(float(np.sqrt(np.mean(res_sat ** 2))), 3)))
        if track == "cal300":  # above the orange line, clear of the y axis
            ax.text(0.03, 0.93, lab, transform=ax.transAxes, fontsize=6.2, color=INK, ha="left", va="top")
        else:
            ax.annotate(lab, (3.0, f_log(3.0)), xytext=(3, -6), textcoords="offset points", fontsize=6.2,
                        color=INK, ha="left", va="top")
    ax.plot([], [], color=GREY, lw=0.9, ls="--", label=r"$a + b\,\log_2 U$")
    ax.plot([], [], color=GREY, lw=0.9, ls=":", label=r"$A - B/U$")
    ax.legend(loc="lower right", fontsize=5.8, handlelength=2.0, borderaxespad=0.1)
    ax.axvspan(9.5, 58, color="#f3f3f3", zorder=0, lw=0)
    ax.set_xscale("log", base=2)
    ticks = [2, 4, 6, 9, 18, 36]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1.8, 58)
    ax.set_xlabel("training users $U$")
    ax.set_ylabel("Top-1 (%)")
    top = ax.secondary_xaxis("top", functions=(lambda u: u * room_h, lambda h: h / room_h))
    top.set_xticks([t * room_h for t in ticks], [f"{t * room_h:.0f}" for t in ticks])
    top.minorticks_off()
    top.tick_params(labelsize=6)
    top.set_xlabel(f"training-data room time (h; {room_h:.1f} h/user)", fontsize=6.2, labelpad=2)
    panel_label(ax, "c")

    fig.tight_layout(w_pad=0.8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    report["room_h_per_user"] = room_h
    print(json.dumps(report, indent=1, default=float))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
