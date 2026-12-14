#!/usr/bin/env python3
"""Figure 1 of the report (report/figures/budget.pdf) from the 10-fold LOSO result JSONs.

(a) val single-trial Top-1 vs labelled trials m (n = 1000 unlabelled), models M3 and M4, 10 users;
(b) test Top-1 vs viewings averaged k, model M4, m = 0 and m = 300, 10 users;
(c) val single-trial Top-1 vs training users U, 4 held-out users (same user subsets per fold).
Mean over held-out users with standard-error bars; model E pooled over its runs per user.

Usage: python report/make_figures.py [--res /workspace/data/bci/autoresearch]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUBJ = [f"sub-{i:02d}" for i in range(1, 11)]
LITE = ["sub-01", "sub-03", "sub-05", "sub-07"]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3 (dataviz reference palette)
E_TAGS = ("STACKkP", "STACKkP-rep", "STACKkP-final")


def load(res, tag, s):
    p = res / f"loso-{tag}-{s}.json"
    return json.loads(p.read_text()) if p.exists() else None


def per_user(res, tags, subj, get):
    """(users, ...) array: per user, the mean of get(result) over the runs that have it."""
    out = []
    for s in subj:
        vals = []
        for t in tags:
            r = load(res, t, s)
            if r is not None:
                try:
                    vals.append(get(r))
                except KeyError:
                    pass
        out.append(np.mean(vals, 0))
    return np.array(out)


def curve(ax, x, Y, color, marker, label, dy=0.0):
    m, se = Y.mean(0), Y.std(0) / np.sqrt(len(Y))
    ax.errorbar(x, m, yerr=se, color=color, marker=marker, ms=3.5, lw=1.6, capsize=1.5)
    ax.annotate(label, (x[-1], m[-1] + dy), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7,
                color="#191919")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="/workspace/data/bci/autoresearch")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures" / "budget.pdf"))
    args = ap.parse_args()
    res = Path(args.res)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))

    ms = (0, 30, 100, 300, 1000)
    lad = lambda m, key="val_k1": (lambda r: r["ladder"][f"n1000_m{m}"][key])
    ax = axes[0]
    x = np.arange(len(ms))
    D = per_user(res, ("STACKk",), SUBJ, lambda r: [lad(m)(r) for m in ms])
    E = per_user(res, E_TAGS, SUBJ, lambda r: [lad(m)(r) for m in ms])
    curve(ax, x, D, BLUE, "o", "M3")
    curve(ax, x, E, ORANGE, "s", "M4")
    ax.set_xticks(x, [str(m) for m in ms])
    ax.set_xlim(-0.3, len(ms) - 0.4)
    ax.set_xlabel("$m$")
    ax.set_ylabel("Top-1 (%)")
    ax.set_title("(a)", loc="left", fontsize=8)

    ks = (1, 2, 3, 5, 10, 20, 80)
    ax = axes[1]
    for m, col, mk, lab in ((0, BLUE, "o", "$m=0$"), (300, ORANGE, "s", "$m=300$")):
        Y = per_user(res, E_TAGS, SUBJ, lambda r: [r["ladder"][f"n1000_m{m}"][f"test_k{k}"] for k in ks])
        curve(ax, ks, Y, col, mk, lab)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlim(0.8, 300)
    ax.set_xlabel("$k$")
    ax.set_title("(b)", loc="left", fontsize=8)

    Us = (2, 4, 6, 9)
    ax = axes[2]
    series = (("C", "zero", "SU-U{U}-f1.0", ("STACKc2",), BLUE, "o", "M2, $m=0$", -0.25),
              ("E", "zero", "SU-STACKkP-U{U}", ("STACKkP",), AQUA, "^", "M4, $m=0$", 0.25),
              ("E", "cal300", "SU-STACKkP-U{U}", ("STACKkP",), ORANGE, "s", "M4, $m=300$", 0.0))
    for _, track, su, nine, col, mk, lab, dy in series:
        cols = []
        for U in Us:
            tags = nine if U == 9 else (su.format(U=U),)
            cols.append(per_user(res, tags, LITE, lambda r: r[track]["val_single_top1"]))
        curve(ax, Us, np.stack(cols, 1), col, mk, lab, dy)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Us, [str(U) for U in Us])
    ax.minorticks_off()
    ax.set_xlim(1.8, 22)
    ax.set_xlabel("$U$")
    ax.set_title("(c)", loc="left", fontsize=8)

    fig.tight_layout(w_pad=1.2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
