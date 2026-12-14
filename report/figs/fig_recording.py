"""Figure 'recording': what a user's data look like and what each user-supplied pool costs.

(a) 5 Hz RSVP stream and the 1-s epoch, with the 10-user mean per-bin k=1 Top-1 curve (ceiling.json D4_k1).
(b) Recording timeline of all 10 users (structure.json runs/sessions), sub-01 emphasised.
(c) User time per data pool: room time (structure.json summary) vs stimulus time (SOA).
Every plotted number is read from /workspace/data/bci/data_nature/{structure,ceiling}.json; only chance and the
epoch definition (0-0.996 s, 250 samples at 250 Hz) are constants.
Output: report/figures/fig_recording.{pdf,png}
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/projects/bci-visual-decoding/report/figs")
from style import *  # noqa: E402,F401,F403
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

DN = Path("/workspace/data/bci/data_nature")
OUT = Path("/workspace/projects/bci-visual-decoding/report/figures")
S = json.load(open(DN / "structure.json"))
C = json.load(open(DN / "ceiling.json"))
EPOCH_END = 0.996  # epoch definition: 250 samples at 250 Hz

# ---------- data ----------
per_sess = S["summary"]["per_session"]
soa = per_sess["soa_median_s"]["mean"]
img_dur = per_sess["img_duration_median_s"]["mean"]
d4 = C["summary"]["D4_k1"]
curve = np.array(d4["mean_curve"])
bin_start = np.array(C["per_user"]["sub-01"]["D4_bin_ms_start"]) / 1000.0
bin_w = bin_start[1] - bin_start[0]
stats = d4["mean_curve_stats"]
onset = stats["onset_ms_start"] / 1000.0
peak = stats["peak_ms_start"] / 1000.0
users = C["summary"]["users"]
onsets_pu = [C["per_user"][u]["D4_k1"]["onset_ms_start"] for u in users]
peaks_pu = [C["per_user"][u]["D4_k1"]["peak_ms_start"] for u in users]
assert len(set(onsets_pu)) == 1 and len(set(peaks_pu)) == 1, (onsets_pu, peaks_pu)

pu = S["summary"]["per_user"]
room_s = pu["room_s_per_train_pres"]  # mean / min / max over 10 users
room_h = pu["room_h"]
stim_h = pu["stimulus_h"]

fig = plt.figure(figsize=(FULL_W, 2.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.5, 0.9], wspace=0.5, left=0.045, right=0.995, bottom=0.17, top=0.80)

# ---------- (a) stream + decodability ----------
gsa = gs[0].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.12)
ax = fig.add_subplot(gsa[0])
axc = fig.add_subplot(gsa[1], sharex=ax)
xmin, xmax = -0.45, 1.08
ax.axvspan(0, EPOCH_END, ymin=0.0, ymax=1, color=BLUE, alpha=0.08, lw=0)
for j in range(-2, 6):
    t = j * soa
    cur = j == 0
    inside = 0 <= t < EPOCH_END
    col = ORANGE if cur else (GREY if inside else LIGHT)
    ax.add_patch(Rectangle((t, 0.35), img_dur, 0.4, color=col, lw=0))
    ax.plot([t, t], [0.2, 0.35], color=GREY, lw=0.5)
ax.text(0.0 + img_dur / 2, 0.83, "image $i_t$", ha="center", va="bottom", fontsize=6.5)
ax.text(0.5, -0.02, f"onset every {soa*1000:.0f} ms, image on {img_dur*1000:.0f} ms", ha="center", va="bottom", fontsize=6)
ax.text(EPOCH_END / 2, 1.13, f"epoch 0-{EPOCH_END:.3f} s: $i_t$ + next 4 onsets", ha="center", va="bottom", fontsize=6.3, color=BLUE)
ax.set_ylim(-0.1, 1.32)
ax.set_xlim(xmin, xmax)
ax.axis("off")

axc.axvspan(onset, onset + bin_w, color=AQUA, alpha=0.25, lw=0)
axc.axvspan(peak, peak + bin_w, color=ORANGE, alpha=0.25, lw=0)
axc.plot(bin_start + bin_w / 2, curve, color=GREY, lw=0.9)
axc.axhline(CHANCE, color=GREY, ls="--", lw=0.6)
axc.text(onset - 0.015, curve.max() * 0.55, f"onset\n{onset*1000:.0f}-{(onset+bin_w)*1000:.0f} ms", ha="right", va="center", fontsize=5.6)
axc.text(0.36, curve.max() * 0.95, f"peak {peak*1000:.0f}-{(peak+bin_w)*1000:.0f} ms\n{stats['peak_top1']:.1f}% (10-user mean)",
         ha="left", va="top", fontsize=5.6)
axc.spines["bottom"].set_bounds(0, 1.0)
axc.set_ylabel("Top-1 (%)\n20-ms bin", fontsize=6.5)
axc.set_xlabel("time from onset of $i_t$ (s)")
axc.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axc.set_ylim(0, curve.max() * 1.15)
axc.tick_params(labelsize=6.5)

# ---------- (b) timeline ----------
gsb = gs[1].subgridspec(1, 2, wspace=0.08)
axd = [fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1])]
TASKCOL = {"rest": LIGHT, "test": PURPLE, "train": BLUE}
uids = [u for u in sorted(S["users"])]
sess_by = {(x["user"], x["session"]): x for x in S["sessions"]}
row_of = {u: i for i, u in enumerate(uids)}
for r in S["runs"]:
    u, s = r["user"], r["session"]
    # release-day map: sessions 1-2 = day 1, 3-4 = day 2 (the actual date is checked below)
    day = 0 if s in (1, 2) else 1
    y = row_of[u]
    h = 0.8 if u == "sub-01" else 0.55
    rel = S["users"][u]["session_rel_day"][str(s)]
    off_map = (day == 0 and rel != 0) or (day == 1 and rel == 0)  # session not on the day the release map assumes
    axd[day].add_patch(Rectangle((r["start_h"], y - h / 2), r["end_h"] - r["start_h"], h, color=TASKCOL[r["task"]], lw=0,
                                 hatch="/////" if off_map else None, ec="white" if off_map else None))
t_lo = min(r["start_h"] for r in S["runs"]); t_hi = max(r["end_h"] for r in S["runs"])
for day, a in enumerate(axd):
    a.set_xlim(np.floor(t_lo * 2) / 2 - 0.1, np.ceil(t_hi * 2) / 2 + 0.1)  # all runs visible (none clipped)
    a.set_ylim(len(uids) - 0.4, -0.6)
    a.set_xticks([11, 14, 17, 20])
    a.spines["left"].set_visible(day == 0)
    a.tick_params(axis="y", length=0)
    if day == 0:
        a.set_yticks(range(len(uids)))
        a.set_yticklabels([u.replace("sub-", "") for u in uids], fontsize=6)
        a.get_yticklabels()[0].set_fontweight("bold")
        a.set_ylabel("user", fontsize=7, labelpad=1)
    else:
        a.set_yticks([])
    a.tick_params(labelsize=6.5)
axd[0].set_title(r"day 1 $\rightarrow$ reps $\{1, 3\}$", fontsize=6.3, pad=2)
axd[1].set_title(r"day 2 $\rightarrow$ reps $\{0, 2\}$", fontsize=6.3, pad=2)
fig.text(0.5 * (axd[0].get_position().x0 + axd[1].get_position().x1), 0.045, "clock time (h)", ha="center", fontsize=8)
# sub-02 note
r02 = row_of["sub-02"]
gap02 = S["users"]["sub-02"]["session_rel_day"]["1"]
s02 = sess_by[("sub-02", 1)]
axd[0].text(s02["end_clock_h"] + 0.1, r02, f"+{gap02} d", ha="left", va="center", fontsize=5.6)
# legend for run types
from matplotlib.patches import Patch  # noqa: E402
t1 = S["runs"][1]
n_test_pres = int(round(per_sess["test_images"]["mean"]))
handles = [Patch(color=LIGHT, label="rest 5 min"),
           Patch(color=PURPLE, label=f"test: 200 img x 20 ({n_test_pres} pres.)"),
           Patch(color=BLUE, label="train: 5 runs; each image 2x in one session per day")]
fig.legend(handles=handles, loc="lower center", fontsize=5.6, handlelength=1.0, ncol=3, columnspacing=0.8,
           bbox_to_anchor=(0.5 * (axd[0].get_position().x0 + axd[1].get_position().x1), 0.885))

# ---------- (c) cost ----------
axk = fig.add_subplot(gs[2])
rows = [("$n$=50 unlab.", 50), ("$n$=4000 unlab.", 4000), ("$m$=300 lab.", 300), ("$m$=1000 lab.", 1000)]
labels, room_min, room_lo, room_hi, stim_min = [], [], [], [], []
for lab, k in rows:
    labels.append(lab)
    room_min.append(k * room_s["mean"] / 60)
    room_lo.append(k * room_s["min"] / 60)
    room_hi.append(k * room_s["max"] / 60)
    stim_min.append(k * soa / 60)
labels.append("1 training user")
room_min.append(room_h["mean"] * 60); room_lo.append(room_h["min"] * 60); room_hi.append(room_h["max"] * 60)
stim_min.append(stim_h["mean"] * 60)
y = np.arange(len(labels))[::-1]
hgt = 0.34
axk.barh(y + hgt / 2 + 0.02, room_min, height=hgt, color=BLUE, lw=0, label="room time")
axk.errorbar(room_min, y + hgt / 2 + 0.02, xerr=[np.subtract(room_min, room_lo), np.subtract(room_hi, room_min)],
             fmt="none", ecolor="black", elinewidth=0.5, capsize=1.2)
axk.barh(y - hgt / 2 - 0.02, stim_min, height=hgt, color=BLUE, alpha=0.35, lw=0, label="stimulus time")
axk.set_xscale("log")
axk.set_xlim(0.1, 6000)
axk.set_yticks(y)
axk.set_yticklabels(labels, fontsize=6.3)
axk.tick_params(axis="y", length=0)
axk.set_xlabel("user time (min, log)")
axk.tick_params(axis="x", labelsize=6.5)
for yi, v in zip(y, room_min):
    txt = f"{v/60:.1f} h" if v > 120 else (f"{v*60:.0f} s" if v < 1 else f"{v:.1f} min")
    axk.text(v * 1.45 if v < 120 else v / 1.25, yi + hgt / 2 + 0.02, txt, va="center", ha="left" if v < 120 else "right",
             fontsize=5.6, color="black" if v < 120 else "white")
axk.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.8)
for lab, a in (("a", ax), ("b", axd[0]), ("c", axk)):
    x0 = a.get_position().x0 - (0.035 if lab != "c" else 0.17)
    fig.text(max(x0, 0.0), 0.95, f"({lab})", fontsize=8, fontweight="bold", va="bottom")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_recording.pdf")
fig.savefig(OUT / "fig_recording.png", dpi=200)

# key numbers for the caption
print("soa_s", soa, "img_s", img_dur)
print("onset/peak ms", stats["onset_ms_start"], stats["peak_ms_start"], "peak_top1_mean_curve", stats["peak_top1"],
      "peak_top1 per-user mean/sd/min/max", d4["peak_top1"], "late_over_peak", stats["late_over_peak_above_chance"])
print("room_s_per_pres", room_s)
for lab, r, lo, hi, s_ in zip(labels, room_min, room_lo, room_hi, stim_min):
    print(f"{lab}: room {r:.3f} min [{lo:.3f}, {hi:.3f}], stimulus {s_:.3f} min")
print("room_h", room_h, "stim_h", stim_h)
print("session length_h", per_sess["length_h"], "test_images/session", per_sess["test_images"]["mean"])
print("within_day_gap_h", S["summary"]["within_day_gap_h"], "between_day_gap_days", S["summary"]["between_day_gap_days"])
print("unique train images per session", [x["train_unique_images"] for x in S["sessions"]][:8], per_sess["train_images"]["mean"])
