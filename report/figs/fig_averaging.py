"""Figure "averaging": how test Top-1 grows with the number of averaged viewings k, and why trial-noise fixes
(the posterior, k-averaged training) only matter at small k.

Source: /workspace/data/bci/data_nature/kcurve_stats.json (scripts/data_nature/kcurve_stats.py).
(a) M4 test Top-1 vs k, 10-user mean +- SE (M4_fit.<track>.per_user.*.acc), pooled fit 1/d'^2 = a/k + b
    (M4_fit.<track>.pooled.a/b, drawn as a smooth curve through the 200-AFC model; it equals pooled.fit_acc at the
    ladder k), and pure averaging d'_k = d'_1 sqrt(k) from the pooled k=1 point (pooled.dprime[0]).
(b) 1/d'^2 vs 1/k, zero track: per-user observed points (LIGHT), pooled points + pooled fit line; k* = a/b summary.
(c) Paired differences (pp) with 95% user-bootstrap CIs: ranking_flip.zero.M3-M2_10users and
    posterior_on_off.test_k1_first20 / test_k80 (cal300, posterior on - off).
Run: bash scripts/data_nature/slot.sh /workspace/envs/bci-local/bin/python report/figs/fig_averaging.py
"""
import json
import sys

import numpy as np
from scipy.stats import norm

sys.path.insert(0, "/workspace/projects/bci-visual-decoding/report/figs")
from style import *  # noqa: E402,F403

SRC = "/workspace/data/bci/data_nature/kcurve_stats.json"
OUT = "/workspace/projects/bci-visual-decoding/report/figures/fig_averaging"
S = json.load(open(SRC))
K = np.array(S["protocol"]["K"], float)
FIT = S["M4_fit"]
N_ALT = 200  # 200-way retrieval (as kcurve_stats.py)

# ---- 200-AFC equal-variance Gaussian model, same tabulation as kcurve_stats.py
_z = np.linspace(-10, 30, 40001)
_dz = _z[1] - _z[0]
_PhiN = np.exp((N_ALT - 1) * norm.logcdf(_z))
_DG = np.linspace(0, 12, 2401)
_PG = np.array([np.sum(norm.pdf(_z - d) * _PhiN) * _dz for d in _DG])


def d2acc(d):
    return 100 * np.interp(d, _DG, _PG)


def users(track):
    return sorted(FIT[track]["per_user"])


fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), gridspec_kw={"width_ratios": [1.12, 1, 1], "wspace": 0.42})
COL = {"zero": BLUE, "cal300": ORANGE}
LAB = {"zero": "zero", "cal300": "cal300"}

# ---------------------------------------------------------------- (a) Top-1 vs k
ax = axes[0]
kk = np.geomspace(1, 80, 300)
check = {}
for track in ("zero", "cal300"):
    acc = np.array([FIT[track]["per_user"][s]["acc"] for s in users(track)])  # (10, 7)
    m, se = acc.mean(0), acc.std(0, ddof=1) / np.sqrt(len(acc))
    P = FIT[track]["pooled"]
    fit = d2acc(1 / np.sqrt(P["a"] / kk + P["b"]))
    pure = d2acc(P["dprime"][0] * np.sqrt(kk))
    check[track] = (np.max(np.abs(d2acc(1 / np.sqrt(P["a"] / K + P["b"])) - np.array(P["fit_acc"]))),
                    np.max(np.abs(m - np.array(P["acc"]))))
    ax.plot(kk, pure, color=GREY, ls="--", lw=0.9, zorder=1)
    ax.plot(kk, fit, color=COL[track], lw=1.2, zorder=2)
    ax.errorbar(K, m, yerr=se, fmt="o", color=COL[track], ms=3.5, lw=0.9, capsize=1.5,
                mec="white", mew=0.5, zorder=3, label=LAB[track])
ax.axhline(CHANCE, color=GREY, ls="--", lw=0.6)
ax.text(1.6, CHANCE + 1.0, "chance", color=GREY, fontsize=6, ha="left", va="bottom")
ax.annotate("pure\naveraging", (3.3, 40), (0.95, 57), color=GREY, fontsize=6.5, ha="left",
            va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
ax.plot([], [], color="k", lw=1.2, label="pooled fit")
ax.set_xscale("log")
ax.set_xticks(K)
ax.set_xticklabels([str(int(k)) for k in K])
ax.minorticks_off()
ax.set_xlim(0.85, 95)
ax.set_ylim(0, 70)
ax.set_xlabel("averaged viewings $k$")
ax.set_ylabel("test Top-1 (%)")
ax.legend(loc="lower right", fontsize=6.2, handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
panel_label(ax, "a")

# ---------------------------------------------------------------- (b) linearisation, zero track
ax = axes[1]
tr = "zero"
x = 1 / K
for s in users(tr):
    d = np.array(FIT[tr]["per_user"][s]["dprime"])
    ax.plot(x, 1 / d**2, color=LIGHT, lw=0.7, marker="o", ms=1.6, zorder=1)
for track in ("zero", "cal300"):
    P = FIT[track]["pooled"]
    xx = np.linspace(0, 1.02, 50)
    ax.plot(xx, P["a"] * xx + P["b"], color=COL[track], lw=1.1, zorder=2)
    ax.plot(x, 1 / np.array(P["dprime"]) ** 2, "o", color=COL[track], ms=3.2, mec="white", mew=0.5, zorder=3)
bz = FIT["zero"]["pooled"]["b"]
ax.plot([0], [bz], marker="o", ms=4, mfc="white", mec=BLUE, mew=1.0, zorder=4, clip_on=False)
ax.annotate(f"$b={bz:.3f}>0$", (0, bz), (0.12, 0.02), fontsize=6.5, color="k",
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
ks = FIT["zero"]["summary"]["kstar"]
ksc = FIT["cal300"]["summary"]["kstar"]
ax.text(0.03, 0.97, f"$k^*=a/b$ (per user, mean $\\pm$ SD)\nzero {ks['mean']:.2f} $\\pm$ {ks['sd_ddof1']:.2f}\n"
        f"cal300 {ksc['mean']:.2f} $\\pm$ {ksc['sd_ddof1']:.2f}",
        transform=ax.transAxes, fontsize=6.2, va="top", ha="left", linespacing=1.25)
ax.set_xlim(0, 1.05)
ax.set_ylim(0, None)
ax.set_xlabel("$1/k$")
ax.set_ylabel("$1/d'^2$")
panel_label(ax, "b")

# ---------------------------------------------------------------- (c) paired differences vs k
ax = axes[2]
F = S["ranking_flip"]["zero"]["M3-M2_10users"]
kf, mf, cf = np.array(F["k"], float), np.array(F["mean"]), np.array(F["ci95"])
ax.axhline(0, color=GREY, lw=0.6)
ax.errorbar(kf / 1.08, mf, yerr=[mf - cf[:, 0], cf[:, 1] - mf], fmt="o-", color=BLUE, ms=3.5, lw=0.9,
            capsize=1.5, mec="white", mew=0.5, label="M3 $-$ M2 (zero)")
PO = S["posterior_on_off"]
kp = np.array([1.0, 80.0])
mp = np.array([PO["test_k1_first20"]["mean"], PO["test_k80"]["mean"]])
cp = np.array([PO["test_k1_first20"]["ci95_boot"], PO["test_k80"]["ci95_boot"]])
ax.errorbar(kp * 1.08, mp, yerr=[mp - cp[:, 0], cp[:, 1] - mp], fmt="s", color=ORANGE, ms=3.3, lw=0.9,
            capsize=1.5, mec="white", mew=0.5, label="posterior on $-$ off (cal300)")
ax.set_xscale("log")
ax.set_xticks([1, 5, 20, 80])
ax.set_xticklabels(["1", "5", "20", "80"])
ax.minorticks_off()
ax.set_xlim(0.75, 110)
ax.set_xlabel("averaged viewings $k$")
ax.set_ylabel(r"paired $\Delta$ Top-1 (pp)")
ax.legend(loc="lower left", fontsize=6.2, handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
lo = min(cf[:, 0].min(), cp[:, 0].min())
ax.set_ylim(lo - 1.4, max(cf[:, 1].max(), cp[:, 1].max()) + 0.4)
panel_label(ax, "c")

fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
print("fit-curve vs JSON fit_acc max |diff| (pp), mean-of-users vs pooled.acc max |diff|:", check)
