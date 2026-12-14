"""Recording structure of THINGS-EEG2 (blueprint T1-1, figure F1; registered predictions A1-A3).

Question
    How was each of the 10 users recorded: on which days, in how many sessions, how long each session and each run
    took, how many presentations, catch targets and sequences each run held, and how much room time one training
    presentation costs once breaks are included?

Protocol (metadata only, no EEG is read)
    Source: the BIDS sidecars under /workspace/data/bci/things-eeg2-raw/bids.
    - *_scans.tsv acq_time = start of each run (BrainVision "New Segment" time; the trailing "Z" is a conversion
      artefact: the clock is the lab's local time, cross-checked against the rest-run .vmrk files in sourcedata/).
    - *_eeg.json RecordingDuration = length of each run's recording (s).
    - *_events.tsv: trial_type image / target / rest_marker, block, sequence, soa.
    - *_electrodes.tsv impedance (kOhm, at cap preparation), *_channels.tsv status.
    Run end = acq_time + RecordingDuration. Session start = first run start; session end = max run end
    (= last scan start + its duration, normally the closing 5-min rest). Breaks are the gaps between one run's end and
    the next run's start, in chronological order.
    Room time per training presentation (A3, definition of blueprint §2, examiner computation for sub-01):
        primary  = sum of the 5 train runs' RecordingDuration / number of training image presentations
                   (breaks inside a run, between sequences and blocks, are included; breaks between runs are not);
        span     = (end of last train run - start of first train run) / training image presentations
                   (also includes the breaks between train runs; reported as a sensitivity variant only).
    Days are calendar dates of session starts. Session numbers are the release's (ses-01..04); the stored-repetition
    -> day map used elsewhere (day 1 = ses 1-2 = reps {1,3}) assumes ses-01/02 share a date, checked here.

Predictions (docs/experiments/predictions_2026-12-14.md, verdicts computed below, criteria unchanged)
    A1 every user has 4 sessions, 2 per day on 2 different days (pass if 10/10 users).
    A2 session length (first to last scan + final rest) in [1.8, 2.7] h for all 40 sessions.
    A3 room time per training presentation (train runs only, breaks included) in [0.30, 0.34] s, every user's mean.

Outputs
    /workspace/data/bci/data_nature/structure.json:
      sessions[]   one row per (user, session): date, start/end clock, length, runs, counts, SOA, room time, impedance
      runs[]       one row per run (figure F1 timeline segments: user, session, task, run, date, start_h, end_h)
      users{}      per-user summary: days, session order, gaps, totals, room time, A1-A3 per user
      summary{}    across-user mean +- SD (population SD, ddof=0), min, max; anomalies; prediction verdicts
      timeline[]   compact per-user table for F1 (one row per user: per-session date, start, end, length)
Runtime: seconds (tsv/json parsing). Run via scripts/data_nature/slot.sh.
"""
from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from common import BIDS, OUT_ROOT, USERS, save_json

OUT = OUT_ROOT / "structure.json"
SOA_NOMINAL = 0.2
A2_RANGE, A3_RANGE = (1.8, 2.7), (0.30, 0.34)
IMP_BAD = 25.0  # kOhm; common actiCHamp target is < 25 kOhm (reported only, not a prediction)


def _read_tsv(path):
    d = pd.read_csv(path, sep="\t")
    d.columns = [c.lstrip("﻿") for c in d.columns]
    return d


def _clock_h(t: datetime) -> float:
    return t.hour + t.minute / 60 + t.second / 3600


def _stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if x.size == 0:
        return None
    return {"mean": float(x.mean()), "sd_pop": float(x.std(ddof=0)), "min": float(x.min()), "max": float(x.max()),
            "median": float(np.median(x)), "n": int(x.size)}


def _vmrk_start(sub, ses, rest_idx):
    """Recorder clock of a rest run from the raw .vmrk 'New Segment' marker (independent of scans.tsv)."""
    f = f"{BIDS}/sourcedata/{sub}/ses-{ses:02d}/eeg/{sub}_ses-{ses:02d}_task-rest{rest_idx}_eeg.vmrk"
    if not os.path.isfile(f):
        return None
    with open(f, errors="replace") as fh:
        for line in fh:
            if "New Segment" in line:
                stamp = line.strip().split(",")[-1]
                if re.fullmatch(r"\d{20}", stamp):
                    return datetime.strptime(stamp[:14], "%Y%m%d%H%M%S") + timedelta(microseconds=int(stamp[14:]))
    return None


def parse_run(sub, ses, fname, acq):
    """One run: task, index, start/end, counts from its events.tsv."""
    base = os.path.basename(fname).replace("_eeg.bdf", "")
    task = re.search(r"task-([a-z]+)", base).group(1)
    m = re.search(r"run-(\d+)", base)
    run = int(m.group(1)) if m else 1
    eeg_dir = f"{BIDS}/{sub}/ses-{ses:02d}/eeg"
    with open(f"{eeg_dir}/{base}_eeg.json") as fh:
        dur = float(json.load(fh)["RecordingDuration"])
    ev = _read_tsv(f"{eeg_dir}/{base}_events.tsv")
    start = datetime.fromisoformat(acq.rstrip("Z"))
    row = {"user": sub, "session": ses, "task": task, "run": run, "start": start, "duration_s": dur,
           "end": start + timedelta(seconds=dur)}
    if task in ("train", "test"):
        img, tgt = ev[ev.trial_type == "image"], ev[ev.trial_type == "target"]
        soa = pd.to_numeric(ev.soa, errors="coerce").dropna()
        row.update({
            "n_images": int(len(img)), "n_targets": int(len(tgt)),
            "n_blocks": int(ev.block.nunique()),
            "n_sequences": int(ev.groupby("block").sequence.nunique().sum()),
            "soa_median_s": float(soa.median()), "soa_p99_s": float(soa.quantile(0.99)),
            "img_duration_median_s": float(img.duration.median()),
            "first_onset_s": float(ev.onset.min()), "last_onset_s": float(ev.onset.max()),
            "n_unique_images": int(pd.to_numeric(img.tot_img_number, errors="coerce").nunique()),
        })
        # pauses: gap from the last presentation of one sequence to the first of the next, minus one SOA
        firsts = ev.groupby(["block", "sequence"]).onset.min().sort_index()
        lasts = ev.groupby(["block", "sequence"]).onset.max().sort_index()
        gap = firsts.values[1:] - lasts.values[:-1] - SOA_NOMINAL
        same_block = firsts.index.get_level_values(0)[1:] == lasts.index.get_level_values(0)[:-1]
        row.update(seq_pause_median_s=float(np.median(gap[same_block])), seq_pause_total_s=float(gap[same_block].sum()),
                   block_pause_total_s=float(gap[~same_block].sum()), lead_in_s=float(ev.onset.min()),
                   tail_s=float(dur - ev.onset.max()))
    else:
        mk = ev[ev.trial_type == "rest_marker"].onset.values
        row["rest_marker_span_s"] = float(mk.max() - mk.min()) if len(mk) >= 2 else None
    return row


def parse_session(sub, ses):
    sc = _read_tsv(f"{BIDS}/{sub}/ses-{ses:02d}/{sub}_ses-{ses:02d}_scans.tsv")
    runs = sorted((parse_run(sub, ses, f, a) for f, a in zip(sc.filename, sc.acq_time)), key=lambda r: r["start"])
    tr = [r for r in runs if r["task"] == "train"]
    te = [r for r in runs if r["task"] == "test"]
    rs = [r for r in runs if r["task"] == "rest"]
    start, end = runs[0]["start"], max(r["end"] for r in runs)
    breaks = [(b["start"] - a["end"]).total_seconds() for a, b in zip(runs[:-1], runs[1:])]
    train_breaks = [(b["start"] - a["end"]).total_seconds() for a, b in zip(tr[:-1], tr[1:])]
    n_tr_img = sum(r["n_images"] for r in tr)
    tr_rec = sum(r["duration_s"] for r in tr)
    tr_span = (max(r["end"] for r in tr) - min(r["start"] for r in tr)).total_seconds() if tr else None
    soa = [r["soa_median_s"] for r in tr + te]
    pres_tr = n_tr_img + sum(r["n_targets"] for r in tr)
    # impedance / channel status
    el = _read_tsv(glob.glob(f"{BIDS}/{sub}/ses-{ses:02d}/eeg/*_electrodes.tsv")[0])
    z = pd.to_numeric(el.impedance, errors="coerce")
    ch_files = sorted(glob.glob(f"{BIDS}/{sub}/ses-{ses:02d}/eeg/*task-train*_channels.tsv"))
    n_bad = max(int((_read_tsv(f).status != "good").sum()) for f in ch_files) if ch_files else None
    # independent clock check from raw .vmrk
    vm = _vmrk_start(sub, ses, 1)
    rest1 = [r for r in rs if r["run"] == 1]
    vm_diff = (abs((vm - rest1[0]["start"]).total_seconds()) if (vm and rest1) else None)
    last = runs[-1]
    out = {
        "user": sub, "session": ses, "date": start.date().isoformat(),
        "start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
        "start_clock_h": _clock_h(start), "end_clock_h": _clock_h(end),
        "length_h": (end - start).total_seconds() / 3600,
        "last_scan": f"{last['task']}-{last['run']}", "has_final_rest": any(r["task"] == "rest" and r["run"] == 2 for r in rs),
        "run_order": [f"{r['task']}-{r['run']}" for r in runs],
        "n_train_runs": len(tr), "n_test_runs": len(te), "n_rest_runs": len(rs),
        "train_images": n_tr_img, "train_targets": sum(r["n_targets"] for r in tr),
        "train_sequences": sum(r["n_sequences"] for r in tr), "train_blocks": sum(r["n_blocks"] for r in tr),
        "test_images": sum(r["n_images"] for r in te), "test_targets": sum(r["n_targets"] for r in te),
        "test_sequences": sum(r["n_sequences"] for r in te),
        "train_unique_images": sum(r["n_unique_images"] for r in tr),
        "soa_median_s": float(np.median(soa)), "img_duration_median_s": float(np.median([r["img_duration_median_s"] for r in tr + te])),
        "train_rec_s": tr_rec, "train_span_s": tr_span, "test_rec_s": sum(r["duration_s"] for r in te),
        "rest_rec_s": sum(r["duration_s"] for r in rs),
        "task_rec_h": (tr_rec + sum(r["duration_s"] for r in te)) / 3600,
        "stimulus_h": (n_tr_img + sum(r["n_images"] for r in te)) * SOA_NOMINAL / 3600,
        "room_s_per_train_pres": tr_rec / n_tr_img,
        "room_s_per_train_pres_incl_targets": tr_rec / (n_tr_img + sum(r["n_targets"] for r in tr)),
        "room_s_per_train_pres_span": tr_span / n_tr_img,
        "seq_len_median": float(np.median([r["n_images"] + r["n_targets"] for r in tr]) / np.median([r["n_sequences"] for r in tr])),
        "within_run_dead_frac": 1 - pres_tr * SOA_NOMINAL / tr_rec,
        # decomposition of the 5 train runs' recording time, per training image presentation (s)
        "decomp_per_train_pres_s": {
            "stimulus (images+targets) x SOA": pres_tr * SOA_NOMINAL / n_tr_img,
            "pauses between sequences": sum(r["seq_pause_total_s"] for r in tr) / n_tr_img,
            "pauses between blocks": sum(r["block_pause_total_s"] for r in tr) / n_tr_img,
            "run lead-in + tail": sum(r["lead_in_s"] + r["tail_s"] for r in tr) / n_tr_img},
        "seq_pause_median_s": float(np.median([r["seq_pause_median_s"] for r in tr])),
        "breaks_s": breaks, "train_break_median_s": float(np.median(train_breaks)) if train_breaks else None,
        "setup_to_first_train_s": (tr[0]["start"] - start).total_seconds() if tr else None,
        "imp_median_kohm": float(z.median()), "imp_max_kohm": float(z.max()), "imp_n_gt25": int((z > IMP_BAD).sum()),
        "imp_worst_channel": str(el.name[z.idxmax()]), "n_channels": int(len(el)), "n_bad_channels": n_bad,
        "vmrk_clock_diff_s": vm_diff,
    }
    rest_dur = [r["duration_s"] for r in rs]
    return out, runs, rest_dur


def session_similarity(sub):
    """Weak cross-check of the dates with the saved out-of-sample STACK-k embeddings (M3; /workspace/data/bci/emb/STACKk).

    Design fact: each training image is shown twice in one day-1 session (1 or 2) and twice in one day-2 session (3 or 4),
    so same-image pairs exist within a session and across days, never between the two sessions of one day.
    For every stored-repetition pair of every image with a known session map: cosine (mean over the 5 heads) after
    removing the user's mean embedding per head, averaged by session pair ("a-a" = same session). If sub-02's ses-01
    really was recorded a week after ses-02..04, its cross-day pairs (1-3, 1-4) may be less similar than ses-02's (2-3, 2-4).
    """
    from common import load_emb, session_map
    X = load_emb(sub)["single"]  # (16540, 4, 5, 128)
    S = session_map(sub)
    known = (S > 0).all(1)
    X, S = X[known], S[known]
    X = X - X.reshape(-1, *X.shape[2:]).mean(0)
    X = X / np.linalg.norm(X, axis=-1, keepdims=True)
    acc = {}
    for r in range(4):
        for q in range(r + 1, 4):
            c = (X[:, r] * X[:, q]).sum(-1).mean(-1)  # (n_images,)
            a, b = np.minimum(S[:, r], S[:, q]), np.maximum(S[:, r], S[:, q])
            for key in set(zip(a.tolist(), b.tolist())):
                m = (a == key[0]) & (b == key[1])
                tot, n = acc.get(key, (0.0, 0))
                acc[key] = (tot + float(c[m].sum()), n + int(m.sum()))
    pairs = {f"{a}-{b}": tot / n for (a, b), (tot, n) in sorted(acc.items())}
    same = np.mean([pairs[f"{k}-{k}"] for k in range(1, 5)])
    cross = np.mean([v for k, v in pairs.items() if k[0] != k[-1]])
    return {"n_images": int(len(X)), "cos_by_session_pair": pairs, "same_session_mean": float(same),
            "cross_day_mean": float(cross),
            "ses1_cross_minus_ses2_cross": float((pairs["1-3"] + pairs["1-4"] - pairs["2-3"] - pairs["2-4"]) / 2)}


def main():
    sessions, run_rows, rest_durs = [], [], []
    for sub in USERS:
        for ses in range(1, 5):
            s, runs, rd = parse_session(sub, ses)
            sessions.append(s)
            rest_durs += rd
            for r in runs:
                rr = {k: (v.isoformat(timespec="seconds") if isinstance(v, datetime) else v) for k, v in r.items()}
                rr.update(date=r["start"].date().isoformat(), start_h=_clock_h(r["start"]), end_h=_clock_h(r["end"]))
                run_rows.append(rr)
    rest_med = float(np.median(rest_durs))
    for s in sessions:  # A2 variant: impute the closing rest where it is missing
        s["length_h_imputed_rest"] = s["length_h"] + (0 if s["has_final_rest"] else rest_med / 3600)

    users, anomalies, timeline = {}, [], []
    for sub in USERS:
        S = sorted([s for s in sessions if s["user"] == sub], key=lambda s: s["start"])
        by_ses = {s["session"]: s for s in S}
        dates = [s["date"] for s in S]
        days = sorted(set(dates))
        per_day = [dates.count(d) for d in days]
        chron = [s["session"] for s in S]
        day_of_ses = {s["session"]: days.index(s["date"]) + 1 for s in S}
        # gaps: within a day, end of earlier to start of later; between days, last end to first start
        within, between = [], []
        for a, b in zip(S[:-1], S[1:]):
            g = (datetime.fromisoformat(b["start"]) - datetime.fromisoformat(a["end"])).total_seconds() / 3600
            (within if a["date"] == b["date"] else between).append(g)
        d0 = [datetime.fromisoformat(d) for d in days]
        day_gaps = [(b - a).days for a, b in zip(d0[:-1], d0[1:])]
        rel_days = {s["session"]: (datetime.fromisoformat(s["date"]) - d0[0]).days for s in S}
        n_tr = sum(s["train_images"] for s in S)
        room = sum(s["train_rec_s"] for s in S) / n_tr
        room_span = sum(s["train_span_s"] for s in S) / n_tr
        a1 = len(S) == 4 and len(days) == 2 and per_day == [2, 2]
        a2 = all(A2_RANGE[0] <= s["length_h"] <= A2_RANGE[1] for s in S)
        a3 = A3_RANGE[0] <= room <= A3_RANGE[1]
        release_day_map_ok = day_of_ses[1] == day_of_ses[2] and day_of_ses[3] == day_of_ses[4] and day_of_ses[1] != day_of_ses[3]
        users[sub] = {
            "dates": days, "sessions_per_date": per_day, "n_days": len(days), "day_gaps_days": day_gaps,
            "chronological_session_order": chron, "session_day_index": day_of_ses, "session_rel_day": rel_days,
            "release_day_map_ok": release_day_map_ok,
            "within_day_gap_h": within, "between_day_gap_h": between,
            "session_length_h": {s["session"]: s["length_h"] for s in S},
            "room_h": sum(s["length_h"] for s in S), "task_rec_h": sum(s["task_rec_h"] for s in S),
            "stimulus_h": sum(s["stimulus_h"] for s in S),
            "train_images": n_tr, "train_targets": sum(s["train_targets"] for s in S),
            "test_images": sum(s["test_images"] for s in S), "test_targets": sum(s["test_targets"] for s in S),
            "room_s_per_train_pres": room, "room_s_per_train_pres_span": room_span,
            "room_s_per_train_pres_by_session": {s["session"]: s["room_s_per_train_pres"] for s in S},
            "A1": a1, "A2": a2, "A3": a3,
        }
        timeline.append({"user": sub, **{f"ses{k}": {"date": by_ses[k]["date"], "rel_day": rel_days[k],
                                                      "start_h": round(by_ses[k]["start_clock_h"], 3),
                                                      "end_h": round(by_ses[k]["end_clock_h"], 3),
                                                      "length_h": round(by_ses[k]["length_h"], 3)} for k in range(1, 5)},
                         "n_days": len(days), "room_h": round(users[sub]["room_h"], 2)})
        if chron != sorted(chron):
            anomalies.append(f"{sub}: sessions not in chronological order (chronological: {chron}; dates {[by_ses[k]['date'] for k in (1, 2, 3, 4)]})")
        if not release_day_map_ok:
            anomalies.append(f"{sub}: release day map (day 1 = ses 1-2, day 2 = ses 3-4) does not match the dates; day index per session {day_of_ses}")
        if len(days) != 2:
            anomalies.append(f"{sub}: {len(days)} recording dates {days}")
        for s in S:
            if not s["has_final_rest"]:
                anomalies.append(f"{sub} ses-{s['session']:02d}: no closing rest run (last scan {s['last_scan']}); length {s['length_h']:.2f} h, {s['length_h_imputed_rest']:.2f} h with median rest imputed")
            if (s["n_train_runs"], s["n_test_runs"]) != (5, 1):
                anomalies.append(f"{sub} ses-{s['session']:02d}: {s['n_train_runs']} train / {s['n_test_runs']} test runs")
            if s["vmrk_clock_diff_s"] is not None and s["vmrk_clock_diff_s"] > 1:
                anomalies.append(f"{sub} ses-{s['session']:02d}: scans.tsv vs raw .vmrk clock differ by {s['vmrk_clock_diff_s']:.0f} s")
            if max(s["breaks_s"]) > 30 * 60:
                anomalies.append(f"{sub} ses-{s['session']:02d}: a {max(s['breaks_s'])/60:.0f}-min break between runs ({s['run_order']})")

    U = list(users.values())
    keys_s = ["length_h", "train_images", "train_targets", "train_sequences", "test_images", "test_targets",
              "test_sequences", "soa_median_s", "img_duration_median_s", "train_rec_s", "test_rec_s", "task_rec_h",
              "room_s_per_train_pres", "room_s_per_train_pres_incl_targets", "room_s_per_train_pres_span",
              "within_run_dead_frac", "train_break_median_s", "setup_to_first_train_s", "imp_median_kohm",
              "imp_max_kohm", "imp_n_gt25", "seq_len_median", "seq_pause_median_s"]
    summary = {
        "sd_convention": "population SD (ddof=0)",
        "per_session": {k: _stats([s[k] for s in sessions]) for k in keys_s},
        "per_user": {k: _stats([u[k] for u in U]) for k in ["room_h", "task_rec_h", "stimulus_h", "train_images",
                                                              "test_images", "room_s_per_train_pres", "room_s_per_train_pres_span", "n_days"]},
        "within_day_gap_h": _stats([g for u in U for g in u["within_day_gap_h"]]),
        "between_day_gap_days": _stats([g for u in U for g in u["day_gaps_days"]]),
        "rest_run_median_s": rest_med,
        "clock_check": {"n_compared": sum(s["vmrk_clock_diff_s"] is not None for s in sessions),
                        "max_abs_diff_s": max((s["vmrk_clock_diff_s"] or 0) for s in sessions)},
        "anomalies": anomalies,
    }
    L = [s["length_h"] for s in sessions]
    LI = [s["length_h_imputed_rest"] for s in sessions]
    R = [u["room_s_per_train_pres"] for u in U]
    summary["predictions"] = {
        "A1": {"criterion": "10/10 users with 4 sessions, 2 per day on 2 different days",
               "n_pass": sum(u["A1"] for u in U), "failing": [k for k, u in users.items() if not u["A1"]],
               "verdict": "pass" if all(u["A1"] for u in U) else "fail"},
        "A2": {"criterion": f"all 40 session lengths in {list(A2_RANGE)} h",
               "n_in_range": sum(A2_RANGE[0] <= x <= A2_RANGE[1] for x in L), "n": len(L),
               "min_h": min(L), "max_h": max(L), "mean_h": float(np.mean(L)), "sd_pop_h": float(np.std(L)),
               "n_in_range_imputed_rest": sum(A2_RANGE[0] <= x <= A2_RANGE[1] for x in LI),
               "out_of_range": [(s["user"], s["session"], round(s["length_h"], 3)) for s in sessions if not A2_RANGE[0] <= s["length_h"] <= A2_RANGE[1]],
               "verdict": "pass" if all(A2_RANGE[0] <= x <= A2_RANGE[1] for x in L) else "fail"},
        "A3": {"criterion": f"every user's room time per training presentation in {list(A3_RANGE)} s (primary definition)",
               "n_in_range": sum(A3_RANGE[0] <= x <= A3_RANGE[1] for x in R), "min_s": min(R), "max_s": max(R),
               "mean_s": float(np.mean(R)), "sd_pop_s": float(np.std(R)),
               "span_variant_min_s": min(u["room_s_per_train_pres_span"] for u in U),
               "span_variant_max_s": max(u["room_s_per_train_pres_span"] for u in U),
               "verdict": "pass" if all(A3_RANGE[0] <= x <= A3_RANGE[1] for x in R) else "fail"},
    }
    summary["decomp_per_train_pres_s"] = {k: _stats([s["decomp_per_train_pres_s"][k] for s in sessions])
                                          for k in sessions[0]["decomp_per_train_pres_s"]}
    emb_check = {sub: session_similarity(sub) for sub in USERS}
    save_json({"source": BIDS, "script": os.path.abspath(__file__), "sessions": sessions, "runs": run_rows,
               "users": users, "embedding_session_check": emb_check, "timeline": timeline, "summary": summary}, OUT)

    # console report
    print(pd.DataFrame([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()
                         if k in ("user", "session", "date", "start_clock_h", "end_clock_h", "length_h", "train_images",
                                  "train_targets", "train_sequences", "test_images", "test_targets", "soa_median_s",
                                  "room_s_per_train_pres", "room_s_per_train_pres_span", "train_break_median_s",
                                  "imp_median_kohm", "imp_n_gt25", "n_bad_channels")} for s in sessions]).to_string(index=False))
    print(pd.DataFrame([{"user": k, "dates": " ".join(u["dates"]), "per_day": u["sessions_per_date"], "order": u["chronological_session_order"],
                         "within_gap_h": [round(g, 2) for g in u["within_day_gap_h"]], "day_gap_d": u["day_gaps_days"],
                         "room_h": round(u["room_h"], 2), "task_h": round(u["task_rec_h"], 2), "stim_h": round(u["stimulus_h"], 2),
                         "room_s": round(u["room_s_per_train_pres"], 4), "room_span_s": round(u["room_s_per_train_pres_span"], 4),
                         "A1": u["A1"], "A2": u["A2"], "A3": u["A3"]} for k, u in users.items()]).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_session",)}, indent=1, default=float))
    print(json.dumps(summary["per_session"], indent=1, default=float))


if __name__ == "__main__":
    main()
