"""Figure 'sessions': calibrate once per user?

(a) variance components of the per-user embedding offset (varcomp.json, aligned, mean over heads)
(b) session-pool transfer: accuracy change vs a same-session calibration pool (crossday.json derived)
(c) controlled day-transfer loss on fixed queries, 4 adaptation components (crossday.json derived + adapter block)
(d) repeat reliability, cross-day / same-session, per user (varcomp.json reliability.rel_emb)

Run: bash scripts/data_nature/slot.sh /workspace/envs/bci-local/bin/python report/figs/fig_sessions.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/projects/bci-visual-decoding/report/figs")
from style import *  # noqa: E402,F401,F403
from style import plt, FULL_W, BLUE, ORANGE, AQUA, PURPLE, GREY, LIGHT, panel_label  # noqa: E402

DN = Path("/workspace/data/bci/data_nature")
OUT = Path("/workspace/projects/bci-visual-decoding/report/figures")
VC = json.load(open(DN / "varcomp.json"))
CD = json.load(open(DN / "crossday.json"))


def boot(x, n=10000, seed=0):
    """Percentile bootstrap over users of the mean; identical to scripts/data_nature/crossday.py:boot."""
    x = np.asarray(x, float)
    g = np.random.RandomState(seed)
    m = x[g.randint(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def jitter(n, w=0.10, seed=1):
    return np.random.RandomState(seed).uniform(-w, w, n)


def zero_line(ax, y=0.0):
    ax.axhline(y, color=GREY, lw=0.6, zorder=0)


def mean_ci(ax, x, mean, ci, color, per_user=None, xo=None):
    if per_user is not None:
        ax.scatter(x + (xo if xo is not None else jitter(len(per_user))), per_user, s=6, color=color, alpha=0.35,
                   lw=0, zorder=2)
    ax.errorbar([x], [mean], yerr=[[mean - ci[0]], [ci[1] - mean]], fmt="o", color=color, ms=4, mec="white", mew=0.6,
                elinewidth=1.0, capsize=0, zorder=3)


fig = plt.figure(figsize=(FULL_W, 2.2))
gs = fig.add_gridspec(1, 4, width_ratios=[0.95, 1.2, 1.5, 1.0], wspace=0.6)
axA, axB, axC, axD = (fig.add_subplot(gs[0, i]) for i in range(4))
report = {}

# ------------------------------------------------------------------ (a) variance components
al = VC["varcomp"]["aligned"]
su, ss, sd = (np.asarray(al[k]) for k in ("s2_user", "s2_ses_given_day", "s2_day_given_user"))
tot = su + ss + sd
shares = {k: 100 * float(np.mean(v / tot)) for k, v in (("user", su), ("ses", ss), ("day", sd))}
head_sh = {k: 100 * v / tot for k, v in (("user", su), ("ses", ss), ("day", sd))}
rw = al["within_user_total_over_user"]
rw_ci = al["within_user_total_over_user_ci95_user_boot"]
rd_ci = al["B1_ratio_ci95_user_boot"]
# user-bootstrap CIs (varcomp.json) mapped to the share-of-total scale:
#  user share = 1/(1+r_w) (exact map); session share ~ r_w/(1+r_w) (day term ~0); day share ~ r_day/(1+r_w) (r_w at point)
ci = {"user": [100 / (1 + rw_ci[1]), 100 / (1 + rw_ci[0])],
      "ses": [100 * rw_ci[0] / (1 + rw_ci[0]), 100 * rw_ci[1] / (1 + rw_ci[1])],
      "day": [100 * rd_ci[0] / (1 + rw), 100 * rd_ci[1] / (1 + rw)]}
labs = [r"$\sigma^2_{u}$", r"$\sigma^2_{s|d}$", r"$\sigma^2_{d|u}$"]
for i, k in enumerate(("user", "ses", "day")):
    axA.bar(i, shares[k], width=0.6, color=LIGHT, zorder=2)  # neutral: BLUE means recentre in (b, c)
    axA.scatter(i + jitter(5, 0.12, 3), head_sh[k], s=5, color="black", alpha=0.45, lw=0, zorder=3)
    axA.errorbar([i], [shares[k]], yerr=[[shares[k] - ci[k][0]], [ci[k][1] - shares[k]]], fmt="none",
                 ecolor="black", elinewidth=0.8, capsize=2, zorder=4)
    txt = f"{shares[k]:.1f}%" if abs(shares[k]) >= 0.1 else f"{shares[k]:.2f}%"
    axA.text(i, max(ci[k][1], shares[k]) + 2.5, txt, ha="center", va="bottom", fontsize=6.5)
zero_line(axA)
axA.set_xticks(range(3), labs, fontsize=8)
axA.set_ylim(-5, 112)
axA.set_ylabel("share of variance (%)")
HEAD = {axA: "offset variance"}
report["a"] = {"shares_pct": shares, "ci_pct": ci, "per_head_pct": {k: v.tolist() for k, v in head_sh.items()},
               "ratio_ses+day_over_user": rw, "ratio_ci": rw_ci, "ratio_day_over_user": al["B1_ratio_mean_over_heads"],
               "ratio_day_ci": rd_ci}

# ------------------------------------------------------------------ (b) session pools, delta vs same-session
der = CD["derived"]
meth_b = (("recentre", "recentre", BLUE), ("hyper", "hyper (post.)", ORANGE))
groups = (("other_session_same_day - same_session", "other ses.,\nsame day"), ("other_day - same_session", "other\nday"))
report["b"] = {}
for gi, (gk, gl) in enumerate(groups):
    for mi, (mk, ml, col) in enumerate(meth_b):
        e = der[f"{mk}: session pools, {gk}"]
        x = gi + (mi - 0.5) * 0.36
        mean_ci(axB, x, e["mean"], e["ci95_boot_users"], col, e["per_user"], jitter(10, 0.06, 10 + mi))
        report["b"][f"{mk} {gk}"] = {k: e[k] for k in ("mean", "ci95_boot_users", "n_pos", "n_users")}
for mk, _, _ in meth_b:
    for p in ("same_session", "other_session_same_day", "other_day"):
        e = der[f"{mk}: session pools, {p}"]
        report["b"][f"{mk} abs {p}"] = {"mean": e["mean"], "ci": e["ci95_boot_users"]}
zero_line(axB)
axB.set_xticks(range(2), [g[1] for g in groups], fontsize=6.5)
axB.set_xlim(-0.6, 1.6)
axB.set_ylabel(r"$\Delta$ top-1 (pp)")
HEAD[axB] = "vs same-session pool"
for mi, (mk, ml, col) in enumerate(meth_b):
    yy = 0.95 - 0.085 * mi
    axB.scatter([0.06], [yy], transform=axB.transAxes, s=12, color=col, clip_on=False)
    axB.text(0.11, yy, ml, transform=axB.transAxes, fontsize=6.5, color="black", va="center")

# ------------------------------------------------------------------ (c) controlled day-transfer loss
ad = CD["adapter"]["derived"]
src_c = (("recentre", der, "recentre", BLUE), ("hyper (post.)", der, "hyper", ORANGE),
         ("adapter", ad, "adapter(nopost)", AQUA), ("full M4", ad, "full M4", PURPLE))
report["c"] = {}
for i, (lab, src, key, col) in enumerate(src_c):
    a = np.asarray(src[f"{key}: q day2, pool day1 - pool day2 (transfer loss)"]["per_user"])
    b = np.asarray(src[f"{key}: q day1, pool day2 - pool day1 (transfer loss)"]["per_user"])
    pu = 0.5 * (a + b)  # per user: mean of the two directions (other-day minus same-day pool, query day fixed)
    c_ = boot(pu)
    mean_ci(axC, i, float(pu.mean()), c_, col, pu, jitter(10, 0.10, 20 + i))
    report["c"][key.replace("\n", " ")] = {
        "mean_both_dirs": float(pu.mean()), "ci95_boot_users": c_, "n_neg": int((pu < 0).sum()),
        "q_day2_dir": [src[f"{key}: q day2, pool day1 - pool day2 (transfer loss)"][k] for k in ("mean", "ci95_boot_users")],
        "q_day1_dir": [src[f"{key}: q day1, pool day2 - pool day1 (transfer loss)"][k] for k in ("mean", "ci95_boot_users")],
        "per_user": pu.tolist()}
zero_line(axC)
axC.set_xticks(range(4), [s[0] for s in src_c], fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor")
axC.set_xlim(-0.5, 3.5)
axC.set_ylabel(r"$\Delta$ top-1 (pp)")
HEAD[axC] = "other vs same day pool"
lo = min(axB.get_ylim()[0], axC.get_ylim()[0])
hi = 0.42
axB.set_ylim(lo, hi)
axC.set_ylim(lo, hi)

# ------------------------------------------------------------------ (d) repeat reliability ratio per user
rel = VC["reliability"]["rel_emb"]
users = VC["users"]
r = np.array([rel["per_user"][u]["ratio"] for u in users])
rci = np.array([rel["per_user"][u]["ratio_ci95_img_boot"] for u in users])
xs = np.arange(1, len(users) + 1)
axD.axhline(1.0, color=GREY, lw=0.6, ls="--", zorder=0)
axD.axhspan(*rel["ratio_ci95_user_boot"], color=LIGHT, alpha=0.6, lw=0, zorder=0)
axD.axhline(rel["ratio_mean"], color="black", lw=0.6, zorder=1)
axD.errorbar(xs, r, yerr=[r - rci[:, 0], rci[:, 1] - r], fmt="o", color="0.25", ms=3, mec="white", mew=0.5,
             elinewidth=0.8, capsize=0, zorder=2)
axD.set_xticks(xs, [str(i) if i % 2 else "" for i in xs], fontsize=6)
axD.set_xlabel("user")
axD.set_ylabel("cross-day / same-session")
axD.set_ylim(min(0.9, rci.min() - 0.01), 1.01)
HEAD[axD] = "repeat reliability"
report["d"] = {"ratio_mean": rel["ratio_mean"], "ratio_sd": rel["ratio_sd"], "ci_user_boot": rel["ratio_ci95_user_boot"],
               "min": float(r.min()), "max": float(r.max()), "argmin": users[int(r.argmin())],
               "per_user": dict(zip(users, r.tolist())), "per_user_ci_img": dict(zip(users, rci.tolist()))}

for ax, s in zip((axA, axB, axC, axD), "abcd"):
    panel_label(ax, s)
    ax.annotate(HEAD[ax], (-0.14, 1.04), xycoords="axes fraction", xytext=(16, 0), textcoords="offset points",
                fontsize=7.5, va="bottom", ha="left")
    ax.grid(axis="y", color=LIGHT, lw=0.4, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_sessions.pdf")
fig.savefig(OUT / "fig_sessions.png", dpi=200)
print(json.dumps(report, indent=1))
