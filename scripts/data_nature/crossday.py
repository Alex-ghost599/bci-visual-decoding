#!/usr/bin/env python3
"""Cross-day calibration transfer (registered predictions C1-C4, docs/experiments/predictions_2026-12-14.md).

Question. A new user is calibrated on one recording day. Do the label-free recentring and the amortised posterior
(hypernetwork, m = 300 labels) estimated on that day still work on queries recorded on the other day? Is a contiguous
one-minute block of 300 labels as good as 300 scattered labels? (C4: the same question for the input adapter of the
saved STACK-kP models, GPU part.)

Protocol (CPU part, offline on the out-of-sample STACK-k (M3) embeddings /workspace/data/bci/emb/STACKk, with the
posterior family and the saved per-user hypernetworks /workspace/data/bci/emb/STACKk-nets of scripts/posterior_adapt.py):
- Context pools, training-concept images only (concept split of loso_confirm), n = 4000 unlabelled single trials
  (images with replacement, then a random allowed repetition) and m = 300 labelled (distinct images, random allowed
  repetition):
    all     original protocol (all images, all 4 stored reps; posterior_adapt.context with its seeds) - sanity check
    day1    images with a known session map, reps {1, 3} (sessions 1-2)
    day2    images with a known session map, reps {0, 2} (sessions 3-4)
    sesK    images recorded in session K (both of their day-K reps lie in session K), K = 1..4
  Each image is shown twice per session in one session of each day, so a session pool is half of a day pool.
- C3 (contiguous): for the day pools, besides the 300 scattered labels, 300 labels from one contiguous block: a random
  session of that day, a random train run of it, a random start; the next 300 presentations of distinct
  training-concept images in onset order (val-concept presentations are skipped, a repeat of an image already in the
  block is skipped). The unlabelled 4000 are shared between the scattered and the contiguous arm (paired).
- Methods: recentre (a = 1, no ridge, equal head weights = STACK-k's zero track) and hyper (posterior with the
  hypernetwork's a, lam_h, w_h; n = 4000, m = 300, kind k1). Posterior gain = hyper - recentre on the same context.
- Queries: every stored rep of every val image (200 val concepts x 10 images x 4 reps = 8000 single trials), scored
  200-way against gallery j (j-th image of each val concept), pessimistic ties, as loso_confirm. Each query is tagged
  with its session (common.session_map); queries with an unknown session (~4% of images) are left out of the tagged
  cells. The harness's own query subset (gallery j uses rep j % 4) is also reported for the `all` pool.
- Draws: --draws context draws per pool (default 10); draws 0-4 of `all` are exactly posterior_adapt's seeds.

Outputs: per-user cache /workspace/data/bci/data_nature/crossday/sub-XX.json (hits and counts per query session, per
pool, method and draw) and /workspace/data/bci/data_nature/crossday.json (per-user cell accuracies, derived contrasts,
bootstrap CIs over users, verdicts). GPU part (--adapter): /workspace/data/bci/data_nature/crossday_adapter/sub-XX.json.

Usage: bash scripts/data_nature/slot.sh python scripts/data_nature/crossday.py [--users sub-01,...] [--draws 10]
       CUDA_VISIBLE_DEVICES=1 bash scripts/data_nature/slot.sh python scripts/data_nature/crossday.py --adapter
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/ (posterior_adapt)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
import common as C  # noqa: E402
from posterior_adapt import context, load_user, val_top1  # noqa: E402
from bci.research.posterior import REF_LAMS, Hyper, State, features  # noqa: E402

N_UNL, M_LAB = 4000, 300
DAY_REPS = {1: (1, 3), 2: (0, 2)}
OUT = C.OUT_ROOT / "crossday"
OUT_ADP = C.OUT_ROOT / "crossday_adapter"
log = lambda s: print(s, flush=True)


# ----------------------------------------------------------------------------------------------- data structure
def trial_map(sub):
    """(16540, 4, 3) int: (session, run, rank-in-run by onset) of each stored rep; -1 = unknown (common.PERM rule)."""
    import pandas as pd
    occ = collections.defaultdict(list)
    for ses in range(1, 5):
        for f in sorted(glob.glob(f"{C.BIDS}/{sub}/ses-{ses:02d}/eeg/*task-train_run-*_events.tsv")):
            run = int(f.split("run-")[1][:2])
            d = pd.read_csv(f, sep="\t", usecols=["onset", "trial_type", "tot_img_number"])
            d = d[d.trial_type == "image"].sort_values("onset")
            for k, (img, on) in enumerate(zip(d.tot_img_number.astype(int) - 1, d.onset)):
                occ[img].append((ses, run, on, k))
    M = -np.ones((16540, 4, 3), np.int64)
    for img, o in occ.items():
        if len(o) != 4 or img >= 16540:
            continue
        o.sort()
        for r in range(4):
            ses, run, _, k = o[C.PERM[r]]
            M[img, r] = (ses, run, k)
    return M


def contiguous_labels(M, train_set, day, rng, m=M_LAB):
    """m distinct training-concept images from one contiguous stretch of one train run of a session of `day`.
    Returns (images, reps, info)."""
    ses = int(rng.choice([1, 2] if day == 1 else [3, 4]))
    sel = (M[:, :, 0] == ses)
    runs = np.unique(M[:, :, 1][sel])
    run = int(rng.choice(runs))
    img, rep = np.nonzero(sel & (M[:, :, 1] == run))
    order = np.argsort(M[img, rep, 2])
    img, rep, rank = img[order], rep[order], M[img, rep, 2][order]
    keep = np.isin(img, train_set)
    img, rep, rank = img[keep], rep[keep], rank[keep]
    for _ in range(100):
        start = int(rng.randint(0, len(img) - m))
        seen, out_i, out_r, skipped = set(), [], [], 0
        for i, r in zip(img[start:], rep[start:]):
            if i in seen:
                skipped += 1
                continue
            seen.add(i); out_i.append(i); out_r.append(r)
            if len(out_i) == m:
                break
        if len(out_i) == m:
            last = start + len(out_i) + skipped - 1
            return np.array(out_i), np.array(out_r), {"ses": ses, "run": run, "start_rank": int(rank[start]),
                                                     "span_presentations": int(rank[last] - rank[start] + 1),
                                                     "repeats_skipped": skipped}
    raise RuntimeError("no contiguous block found")


# ----------------------------------------------------------------------------------------------- evaluation
class Evaluator:
    """All 8000 val single trials; hits per query session (index 0 = unknown session)."""

    def __init__(self, U, val_concepts, S):
        self.U = U
        self.rows = [torch.from_numpy(val_concepts * 10 + j) for j in range(10)]
        self.tags = [S[val_concepts * 10 + j] for j in range(10)]  # (200, 4) session per (query, rep)

    def __call__(self, st):
        hits, cnt = np.zeros(5), np.zeros(5)
        hj = np.zeros(5); cj = np.zeros(5)  # harness subset: gallery j uses rep j % 4
        for j, idx in enumerate(self.rows):
            Tg = self.U["tgt"][idx]
            for r in range(4):
                Sc = st.scores(self.U["k1"][idx, r], Tg)
                h = ((Sc >= Sc.diag()[:, None]).sum(1) == 1).numpy()
                tag = self.tags[j][:, r]
                hits += np.bincount(tag, h, minlength=5); cnt += np.bincount(tag, minlength=5)
                if r == j % 4:
                    hj += np.bincount(tag, h, minlength=5); cj += np.bincount(tag, minlength=5)
        return {"hits": hits.tolist(), "n": cnt.tolist(), "harness_hits": hj.tolist(), "harness_n": cj.tolist()}


def sample(U, imgs, reps, n, replace, rng):
    """imgs (N,), reps (k,) allowed reps -> embeddings (n, H, D), chosen images, chosen reps."""
    ii = rng.choice(imgs, n, replace=replace)
    rr = np.asarray(reps)[rng.randint(0, len(reps), n)]
    return U["k1"][torch.from_numpy(ii), torch.from_numpy(rr)], ii, rr


def run_user(s, draws):
    path = OUT / f"{s}.json"
    res = json.loads(path.read_text()) if path.exists() else {"draws": {}}
    if "repro_zero" in res and all(str(d) in res["draws"] for d in range(draws)):
        return res
    t0 = time.time()
    U = load_user(Path(C.EMB), s)
    H = U["tmean"].size(0)
    eq = torch.ones(H)
    net = Hyper(3 + 2 * H + len(REF_LAMS) * H, H)
    net.load_state_dict(torch.load(f"{C.NETS}/{s}.pt", map_location="cpu", weights_only=True))
    net.eval()
    train_c, val_c = C.concept_split()
    train_images = C.images_of(train_c)
    S = C.session_map(s)
    M = trial_map(s)
    assert ((M[:, :, 0].clip(0)) == S).all(), "trial map disagrees with common.session_map"
    ev = Evaluator(U, val_c, S)
    known = train_images[(S[train_images] > 0).all(1)]

    def methods(E_unl, E_lab, T_lab):
        out = {"recentre": ev(State(U, E_unl, None, None, 1.0, None, eq))}
        if E_lab is not None:
            with torch.no_grad():
                a, lam, w = net(features(U, E_unl, E_lab, T_lab, E_unl.size(0), E_lab.size(0), "k1"))
                out["hyper"] = ev(State(U, E_unl, E_lab, T_lab, a, lam, w)) | {
                    "a": float(a), "lam": lam.tolist(), "w": w.tolist()}
        return out

    if "repro_zero" not in res:  # the harness's own zero-track draw (loso_confirm rng SEED + 1)
        rng = np.random.RandomState(C.EVAL_SEED + 1)
        pick = rng.choice(train_images, size=N_UNL, replace=True)
        E = U["k1"][torch.from_numpy(pick), torch.from_numpy(rng.randint(0, 4, N_UNL))]
        res["repro_zero"] = val_top1(U, State(U, E, None, None, 1.0, None, eq), val_c)

    pools = {"day1": (known, DAY_REPS[1]), "day2": (known, DAY_REPS[2])}
    for k in range(1, 5):
        d = 1 if k <= 2 else 2
        pools[f"ses{k}"] = (known[S[known, DAY_REPS[d][0]] == k], DAY_REPS[d])
    for d in range(draws):
        key = str(d)
        if key in res["draws"]:
            continue
        cell = {}
        # (c) original protocol, posterior_adapt's seeds
        rng = np.random.RandomState(C.EVAL_SEED + 1000 * d + int(s[-2:]))
        E_unl, E_lab, T_lab, _ = context(U, N_UNL, M_LAB, "k1", train_images, rng)
        cell["all"] = methods(E_unl, E_lab, T_lab)
        for pi, (pname, (imgs, reps)) in enumerate(pools.items()):
            rng = np.random.RandomState(C.EVAL_SEED + 1000 * d + 100 * (pi + 1) + int(s[-2:]))
            E_unl, _, _ = sample(U, imgs, reps, N_UNL, True, rng)
            E_lab, li, _ = sample(U, imgs, reps, M_LAB, False, rng)
            cell[pname] = methods(E_unl, E_lab, U["tgt"][torch.from_numpy(li)])
            if pname.startswith("day"):
                day = int(pname[-1])
                ci, cr, info = contiguous_labels(M, train_images, day, rng)
                assert set(cr) <= set(DAY_REPS[day]) and np.isin(ci, imgs).all()
                E_c = U["k1"][torch.from_numpy(ci), torch.from_numpy(cr)]
                with torch.no_grad():
                    a, lam, w = net(features(U, E_unl, E_c, U["tgt"][torch.from_numpy(ci)], N_UNL, M_LAB, "k1"))
                cell[f"{pname}_contig"] = {"hyper": ev(State(U, E_unl, E_c, U["tgt"][torch.from_numpy(ci)], a, lam, w))
                                           | {"a": float(a), "lam": lam.tolist(), "w": w.tolist()}, "block": info}
        res["draws"][key] = cell
        C.save_json(res, path)
    log(f"{s} done ({time.time() - t0:.0f}s)")
    return res


# ----------------------------------------------------------------------------------------------- summary
def acc(e, sessions):
    h = sum(e["hits"][k] for k in sessions); n = sum(e["n"][k] for k in sessions)
    return 100 * h / n


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    g = np.random.RandomState(seed)
    m = x[g.randint(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def stat(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd_pop": float(x.std()), "ci95_boot_users": boot(x),
            "n_pos": int((x > 0).sum()), "n_users": len(x), "per_user": x.tolist()}


def summarise(users, draws):
    per = {}
    Q = {"q_day1": (1, 2), "q_day2": (3, 4), "q_ses1": (1,), "q_ses2": (2,), "q_ses3": (3,), "q_ses4": (4,),
         "q_all_tagged": (1, 2, 3, 4)}
    for s in users:
        r = json.loads((OUT / f"{s}.json").read_text())
        ds = [r["draws"][str(d)] for d in range(draws)]
        u = {"repro_zero_harness_draw": r["repro_zero"]}
        for pool in ds[0]:
            for meth in ("recentre", "hyper"):
                if meth not in ds[0][pool]:
                    continue
                for qn, qs in Q.items():
                    u[f"{pool}/{meth}/{qn}"] = float(np.mean([acc(c[pool][meth], qs) for c in ds]))
                e = [c[pool][meth] for c in ds]
                u[f"{pool}/{meth}/harness_subset_all"] = float(np.mean(
                    [100 * sum(x["harness_hits"]) / sum(x["harness_n"]) for x in e]))
                u[f"{pool}/{meth}/harness_subset_all_d0-4"] = float(np.mean(
                    [100 * sum(x["harness_hits"]) / sum(x["harness_n"]) for x in e[:5]]))
        blocks = [c[f"day{d}_contig"]["block"] for c in ds for d in (1, 2)]
        u["contig_span_presentations_mean"] = float(np.mean([b["span_presentations"] for b in blocks]))
        u["contig_repeats_skipped_mean"] = float(np.mean([b["repeats_skipped"] for b in blocks]))
        per[s] = u
    g = lambda key: [per[s][key] for s in users]
    sm = {}
    # cell means (pool x method x query)
    for key in per[users[0]]:
        if "/" in key:
            sm[key] = stat(g(key))
    D = lambda a, b: np.subtract(g(a), g(b))
    dv = {}
    for meth in ("recentre", "hyper"):
        for d, o in ((1, 2), (2, 1)):
            # registered form: same pool, other-day query minus same-day query
            dv[f"{meth}: pool day{d}, q day{o} - q day{d}"] = stat(D(f"day{d}/{meth}/q_day{o}", f"day{d}/{meth}/q_day{d}"))
            # controlled form: same queries (day o), pool from the other day minus pool from the query's own day
            dv[f"{meth}: q day{o}, pool day{d} - pool day{o} (transfer loss)"] = stat(
                D(f"day{d}/{meth}/q_day{o}", f"day{o}/{meth}/q_day{o}"))
        # session-level: same session / other session same day / other day, pooled over the 4 session pools
        for kind in ("same_session", "other_session_same_day", "other_day"):
            vals = []
            for s in users:
                xs = []
                for k in range(1, 5):
                    sib = {1: 2, 2: 1, 3: 4, 4: 3}[k]
                    qs = {"same_session": [k], "other_session_same_day": [sib],
                          "other_day": [3, 4] if k <= 2 else [1, 2]}[kind]
                    xs.append(np.mean([per[s][f"ses{k}/{meth}/q_ses{q}"] for q in qs]))
                vals.append(np.mean(xs))
            dv[f"{meth}: session pools, {kind}"] = stat(vals)
        dv[f"{meth}: session pools, other_session_same_day - same_session"] = stat(
            np.subtract(dv[f"{meth}: session pools, other_session_same_day"]["per_user"],
                        dv[f"{meth}: session pools, same_session"]["per_user"]))
        dv[f"{meth}: session pools, other_day - same_session"] = stat(
            np.subtract(dv[f"{meth}: session pools, other_day"]["per_user"], dv[f"{meth}: session pools, same_session"]["per_user"]))
    for pool in ("all", "day1", "day2", "ses1", "ses2", "ses3", "ses4"):
        for qn in Q:
            dv[f"gain hyper-recentre: pool {pool}, {qn}"] = stat(D(f"{pool}/hyper/{qn}", f"{pool}/recentre/{qn}"))
    for d in (1, 2):
        for qn in ("q_day1", "q_day2", "q_all_tagged"):
            dv[f"contig - scattered: day{d} labels, {qn}"] = stat(D(f"day{d}_contig/hyper/{qn}", f"day{d}/hyper/{qn}"))
    # verdicts (criteria exactly as registered)
    c1 = dv["recentre: pool day1, q day2 - q day1"]
    loss2 = dv["hyper: pool day1, q day2 - q day1"]
    g2 = dv["gain hyper-recentre: pool day1, q_day2"]
    c3 = dv["contig - scattered: day1 labels, q_all_tagged"]
    verdict = {
        "C1": {"criterion": "recentre, day-1 pool: mean(q day2 - q day1) >= -0.3 pp", "value": c1["mean"],
               "pass": bool(c1["mean"] >= -0.3)},
        "C2": {"criterion": "hyper m=300, day-1 pool: mean(q day2 - q day1) >= -0.3 pp AND hyper-recentre on q day2 > 0 "
                            "for >= 8/10 users", "loss_value": loss2["mean"], "gain_day2_mean": g2["mean"],
               "gain_day2_users_pos": g2["n_pos"], "pass": bool(loss2["mean"] >= -0.3 and g2["n_pos"] >= 8)},
        "C3": {"criterion": "hyper, day-1 labels: contiguous - scattered >= -0.3 pp (primary: all tagged queries of both "
                            "days, 10-draw mean, mean over users)", "value": c3["mean"],
               "per_query_day": {q: dv[f"contig - scattered: day1 labels, {q}"]["mean"] for q in ("q_day1", "q_day2")},
               "pass": bool(c3["mean"] >= -0.3)},
    }
    adp = summarise_adapter(users)
    if adp:
        dv |= adp["derived"]
        c4 = adp["derived"]["adapter(nopost): pool day1, q day2 - q day1"]
        verdict["C4"] = {"criterion": "input adapter (STACK-kP, no posterior), day-1 pool and labels: mean(q day2 - q day1) "
                                      ">= -0.3 pp", "value": c4["mean"], "pass": bool(c4["mean"] >= -0.3)}
    else:
        verdict["C4"] = {"pass": None, "note": "not run"}
    ref = json.loads(Path(f"{C.AR}/posterior_STACKk.json").read_text())["users"]
    sanity = {"posterior_STACKk.json n4000_m300_k1 (5 seeds) recentre/hyper": {
        s: [ref[s]["cells"]["n4000_m300_k1"]["recentre"], ref[s]["cells"]["n4000_m300_k1"]["hyper"]] for s in users},
        "harness STACKkD zero val_single_top1": {s: ref[s]["repro"][1] for s in users}}
    return {"per_user": per, "cells": sm, "derived": dv, "verdicts": verdict, "sanity_refs": sanity,
            "adapter": adp, "notes": "sd_pop = population SD over users (ddof=0); ci95_boot_users = percentile bootstrap "
                                     "over users, 10k resamples; n_pos = users with value > 0"}


# ----------------------------------------------------------------------------------------------- C4 (GPU)
def run_adapter_user(s, draws):
    """Input-adapter calibration of the saved STACK-kP model with day-1 (or day-2) labels; val queries tagged by day."""
    path = OUT_ADP / f"{s}.json"
    res = json.loads(path.read_text()) if path.exists() else {"draws": {}}
    if all(str(d) in res["draws"] for d in range(draws)):
        return res
    from bci.adapt.data import load_features, load_subject
    from bci.research import sesame
    dev = torch.device("cuda")
    t0 = time.time()
    model = sesame.load_model(Path(f"/workspace/data/bci/models/STACKkP/{s}.pt"), dev)
    model.heldout_name = s
    feats = load_features(Path(C.COMPACT))
    held = load_subject(Path(C.COMPACT), s)
    train_c, val_c = C.concept_split()
    train_images = C.images_of(train_c)
    S = C.session_map(s)
    known = train_images[(S[train_images] > 0).all(1)]
    vimg = C.images_of(val_c)
    Xv = held.train[torch.from_numpy(vimg)]  # (2000, 4, C, T) f16
    tags = S[vimg]

    def evaluate(pred):
        hits, cnt = np.zeros(5), np.zeros(5)
        with torch.no_grad():
            for j in range(10):
                rows = np.arange(200) * 10 + j
                gal = feats.train_img[torch.from_numpy(vimg[rows])].to(dev)
                for r in range(4):
                    sc = pred.scores(Xv[torch.from_numpy(rows), r].float().to(dev), gal)
                    h = ((sc >= sc.diag()[:, None]).sum(1) == 1).cpu().numpy()
                    hits += np.bincount(tags[rows, r], h, minlength=5); cnt += np.bincount(tags[rows, r], minlength=5)
        return {"hits": hits.tolist(), "n": cnt.tolist()}

    if "repro" not in res:  # sanity: the harness's own draw and query subset (loso_confirm, rng SEED + 1)
        rng = np.random.RandomState(C.EVAL_SEED + 1)
        pick = rng.choice(train_images, size=N_UNL, replace=True)
        unl = held.train[torch.from_numpy(pick), torch.from_numpy(rng.randint(0, 4, N_UNL))].float()
        ci = rng.choice(train_images, size=M_LAB, replace=False)
        cal = (held.train[torch.from_numpy(ci), torch.from_numpy(rng.randint(0, 4, M_LAB))].float(),
               feats.train_img[torch.from_numpy(ci)])
        rep = {}
        with torch.enable_grad():
            preds = {"zero": sesame.adapt(model, unl, None, dev), "cal300": sesame.adapt(model, unl, cal, dev, post=True),
                     "cal300_nopost": sesame.adapt(model, unl, cal, dev, post=False)}
        with torch.no_grad():
            for k, p in preds.items():
                a = []
                for j in range(10):
                    idx = torch.from_numpy(val_c * 10 + j)
                    sc = p.scores(held.train[idx, j % 4].float().to(dev), feats.train_img[idx].to(dev))
                    a.append(((sc >= sc.diag()[:, None]).sum(1) == 1).float().mean().item())
                rep[k] = 100 * float(np.mean(a))
        ref = json.loads(Path(f"{C.AR}/loso-STACKkP-final-{s}.json").read_text())
        res["repro"] = {k: [v, ref[k]["val_single_top1"]] for k, v in rep.items()}
        C.save_json(res, path)
        log(f"{s} repro (mine, harness): {res['repro']}")
    for d in range(draws):
        if str(d) in res["draws"]:
            continue
        cell = {}
        for day in (1, 2):
            rng = np.random.RandomState(C.EVAL_SEED + 1000 * d + 100 * day + int(s[-2:]))
            reps = np.asarray(DAY_REPS[day])
            ui = rng.choice(known, N_UNL, replace=True); ur = reps[rng.randint(0, 2, N_UNL)]
            li = rng.choice(known, M_LAB, replace=False); lr = reps[rng.randint(0, 2, M_LAB)]
            unl = held.train[torch.from_numpy(ui), torch.from_numpy(ur)].float()
            cal = (held.train[torch.from_numpy(li), torch.from_numpy(lr)].float(), feats.train_img[torch.from_numpy(li)])
            with torch.enable_grad():
                p_zero = sesame.adapt(model, unl, None, dev)
                p_nopost = sesame.adapt(model, unl, cal, dev, post=False)
                p_full = sesame.adapt(model, unl, cal, dev, post=True)
            cell[f"day{day}"] = {"recentre": evaluate(p_zero), "adapter": evaluate(p_nopost), "full": evaluate(p_full)}
        res["draws"][str(d)] = cell
        C.save_json(res, path)
        log(f"{s} adapter draw {d} ({time.time() - t0:.0f}s)")
    return res


def summarise_adapter(users):
    if not all((OUT_ADP / f"{s}.json").exists() for s in users):
        return None
    per = {}
    for s in users:
        ds = list(json.loads((OUT_ADP / f"{s}.json").read_text())["draws"].values())
        u = {"n_draws": len(ds)}
        for pool in ("day1", "day2"):
            for meth in ("recentre", "adapter", "full"):
                for qn, qs in (("q_day1", (1, 2)), ("q_day2", (3, 4))):
                    u[f"{pool}/{meth}/{qn}"] = float(np.mean([acc(c[pool][meth], qs) for c in ds]))
        per[s] = u
    g = lambda k: np.array([per[s][k] for s in users])
    dv = {}
    for meth, name in (("adapter", "adapter(nopost)"), ("full", "full M4"), ("recentre", "recentre(STACK-kP)")):
        for d, o in ((1, 2), (2, 1)):
            dv[f"{name}: pool day{d}, q day{o} - q day{d}"] = stat(g(f"day{d}/{meth}/q_day{o}") - g(f"day{d}/{meth}/q_day{d}"))
            dv[f"{name}: q day{o}, pool day{d} - pool day{o} (transfer loss)"] = stat(
                g(f"day{d}/{meth}/q_day{o}") - g(f"day{o}/{meth}/q_day{o}"))
        if meth != "recentre":
            for d in (1, 2):
                for qn in ("q_day1", "q_day2"):
                    dv[f"{name} - recentre: pool day{d}, {qn}"] = stat(g(f"day{d}/{meth}/{qn}") - g(f"day{d}/recentre/{qn}"))
    return {"per_user": per, "cells": {k: stat(g(k)) for k in per[users[0]] if "/" in k}, "derived": dv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default=",".join(C.USERS))
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--adapter", action="store_true", help="C4 GPU part only")
    ap.add_argument("--adapter-draws", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    users = args.users.split(",")
    if args.adapter:
        for s in users:
            run_adapter_user(s, args.adapter_draws)
        return 0
    for s in users:
        run_user(s, args.draws)
    if users == C.USERS:
        C.save_json(summarise(users, args.draws), C.OUT_ROOT / "crossday.json")
        log("summary written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
