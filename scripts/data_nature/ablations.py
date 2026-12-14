#!/usr/bin/env python3
"""Evaluation-only ablations of the STACK-kP posterior on the dumped STACK-k embeddings (predictions G1-G3).

Questions (registered in docs/experiments/predictions_2026-12-14.md, section G):
  G1  How much does label-free recentring buy? n = 0 (a = 0: no recentring, zero track) vs recentring (a = 1, equal
      head weights, no ridge) from n = 50, 200, 4000 unlabelled single trials.
  G2  Does a hypernetwork that sees ONLY (log n, log(m+1)) recover the full hypernetwork's gain over the pooled setting?
      The (n, m)-only net is meta-trained exactly like the full one (posterior_adapt.meta_train: same seed, steps, task
      sequence, loss) on the other 9 users per fold; only its input features are cut to the first two and its first
      layer is sized 2 -> 64. Compared with the saved full nets (/workspace/data/bci/emb/STACKk-nets) and the pooled
      grid setting of posterior_STACKk.json, at m = 300 and m = 1000 (n = 4000 and n = 200, single trials).
  G3  Leave-one-head-out: drop head h from the score (its weight set to 0; the other weights are NOT renormalised,
      which is equivalent for Top-1 because the argmax is invariant to positive rescaling of the score). Zero track =
      recentring with equal weights (= M4's label-free track); cal300 = saved full hypernetwork posterior (n = 4000,
      m = 300). Also: the saved hypernetwork with its head weights replaced by equal weights (cal300).

Protocol: posterior and evaluation are those of scripts/posterior_adapt.py (val single-trial Top-1, 10 galleries of
200 val concepts, query of gallery j uses stored rep j % 4, pessimistic ties). Context draws: seed i uses
RandomState(SEED + 1000 i + user number) and posterior_adapt.context, i = 0..N_SEEDS-1 (the first 5 are exactly
posterior_adapt's draws). All users' embeddings are out-of-sample (each from the fold that held that user out).

Sanity checks stored per user: (i) recentring with the harness's own draw (SEED + 1) vs loso-STACKkD zero val Top-1;
(ii) recentre / pooled / hyper at n4000_m300_k1 over seeds 0-4 with the saved nets vs posterior_STACKk.json.

Usage (every step via scripts/data_nature/slot.sh; all steps are resumable, finished users are skipped):
  python ablations.py train-nm [--users sub-01,...]   (n, m)-only hypernetworks -> OUT/ablations_nets/sub-XX.pt
  python ablations.py eval [--users ...]               per-user results -> OUT/ablations_users/sub-XX.json
  python ablations.py summary                          OUT/ablations.json (per user + summary, bootstrap CIs)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/ (posterior_adapt)
import posterior_adapt as PA  # noqa: E402
from bci.research import posterior as P  # noqa: E402
from common import AR, EMB, NETS, OUT_ROOT, USERS, save_json  # noqa: E402

N_SEEDS = 10
META_STEPS = 3000
NM_NETS = OUT_ROOT / "ablations_nets"
USER_DIR = OUT_ROOT / "ablations_users"
G1_NS = (50, 200, 4000)
G2_CELLS = ("n4000_m300_k1", "n4000_m1000_k1", "n200_m300_k1", "n200_m1000_k1")
log = lambda s: print(s, flush=True)


def nm_features(U, E_unl, E_lab, T_lab, n, m, kind):
    """The (n, m)-only input: the first two entries of posterior.features (log n / 8, log(m+1) / 7)."""
    return torch.tensor([np.log(n) / 8, np.log(m + 1) / 7], dtype=torch.float32)


def nm_net(H):
    return P.Hyper(2, H)


def full_net(s, H):
    net = P.Hyper(3 + 2 * H + len(P.REF_LAMS) * H, H)
    net.load_state_dict(torch.load(f"{NETS}/{s}.pt", map_location="cpu", weights_only=True))
    return net.eval()


def setup():
    torch.set_num_threads(1)
    train_concepts, val_concepts = PA.concept_split(PA.SPLIT_SEED, PA.N_VAL)
    return PA.images_of(train_concepts), val_concepts


def train_nm(names):
    """Meta-train the (n, m)-only hypernetwork per fold with posterior_adapt.meta_train (features/Hyper swapped)."""
    train_images, _ = setup()
    users = {s: PA.load_user(Path(EMB), s) for s in USERS}
    PA.features, PA.Hyper = nm_features, (lambda n_in, H: nm_net(H))  # meta_train looks both up in its module
    NM_NETS.mkdir(parents=True, exist_ok=True)
    for s in names:
        if (NM_NETS / f"{s}.pt").exists():
            continue
        t0 = time.time()
        net = PA.meta_train([users[o] for o in USERS if o != s], train_images, META_STEPS, PA.SEED + int(s[-2:]), log)
        torch.save(net.state_dict(), NM_NETS / f"{s}.tmp.pt")
        os.replace(NM_NETS / f"{s}.tmp.pt", NM_NETS / f"{s}.pt")
        log(f"{s} (n, m)-only hypernetwork saved in {time.time() - t0:.0f}s")


def ctx(U, s, cell, seed, train_images):
    n, m, kind = cell.split("_")
    n, m = int(n[1:]), int(m[1:])
    rng = np.random.RandomState(PA.SEED + 1000 * seed + int(s[-2:]))
    return (n, m, kind) + PA.context(U, n, m, kind, train_images, rng)


def eval_user(s, train_images, val_concepts, post_json, post_eqw_json):
    path = USER_DIR / f"{s}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    U = PA.load_user(Path(EMB), s)
    H = len(U["heads"])
    eq = torch.ones(H)
    val = lambda st: PA.val_top1(U, st, val_concepts)
    rec = lambda E: P.State(U, E, None, None, 1.0, None, eq)
    full = full_net(s, H)
    save = lambda: save_json(res, path)

    if "sanity" not in res:
        rng = np.random.RandomState(PA.SEED + 1)  # the harness's own unlabelled draw
        pick = rng.choice(train_images, size=PA.N_UNLABELED, replace=True)
        E = U["k1"][torch.from_numpy(pick), torch.from_numpy(rng.randint(0, U["k1"].shape[1], PA.N_UNLABELED))]
        hz = {t: json.loads(Path(f"{AR}/loso-{t}-{s}.json").read_text())["zero"]["val_single_top1"]
              for t in ("STACKkD", "STACKk")}
        cell = "n4000_m300_k1"
        ref = post_json["users"][s]["cells"][cell]
        mine = {"recentre": [], "pooled": [], "hyper": []}
        a_, l_ = ref["pooled_setting"]
        for seed in range(5):
            n, m, kind, E_unl, E_lab, T_lab, li = ctx(U, s, cell, seed, train_images)
            mine["recentre"].append(val(rec(E_unl)))
            mine["pooled"].append(val(P.State(U, E_unl, E_lab, T_lab, a_, torch.full((H,), float(l_)), eq)))
            with torch.no_grad():
                a, lam, w = full(P.features(U, E_unl, E_lab, T_lab, n, m, kind))
            mine["hyper"].append(val(P.State(U, E_unl, E_lab, T_lab, a, lam, w)))
        res["sanity"] = {"harness_zero_recentre": val(rec(E)), "harness_zero_STACKkD": hz["STACKkD"],
                         "harness_zero_STACKk": hz["STACKk"],
                         f"{cell}_seeds0-4": {k: float(np.mean(v)) for k, v in mine.items()},
                         f"{cell}_posterior_STACKk_json": {k: ref[k] for k in mine}}
        save()

    if "G1" not in res:  # recentring strength: n = 0 (a = 0) vs a = 1 from n unlabelled single trials
        g1 = {"n0": val(P.State(U, torch.zeros(1, H, U["k1"].size(-1)), None, None, 0.0, None, eq))}
        for n in G1_NS:
            g1[f"n{n}"] = [val(rec(ctx(U, s, f"n{n}_m0_k1", seed, train_images)[3])) for seed in range(N_SEEDS)]
        res["G1"] = g1
        save()

    if "G3" not in res:  # leave-one-head-out (weight of head h set to 0)
        g3 = {"heads": U["heads"], "zero_recentre": {"all": [], "drop": [[] for _ in range(H)]},
              "cal300_hyper": {"all": [], "drop": [[] for _ in range(H)], "eqw_eval": [], "w": [], "a": [], "lam": []}}
        for seed in range(N_SEEDS):
            n, m, kind, E_unl, E_lab, T_lab, li = ctx(U, s, "n4000_m300_k1", seed, train_images)
            st = rec(E_unl)
            g3["zero_recentre"]["all"].append(val(st))
            for h in range(H):
                st.w = eq.clone(); st.w[h] = 0
                g3["zero_recentre"]["drop"][h].append(val(st))
            with torch.no_grad():
                a, lam, w = full(P.features(U, E_unl, E_lab, T_lab, n, m, kind))
            st = P.State(U, E_unl, E_lab, T_lab, a, lam, w)
            c = g3["cal300_hyper"]
            c["all"].append(val(st)); c["w"].append(w.tolist()); c["a"].append(float(a)); c["lam"].append(lam.tolist())
            for h in range(H):
                st.w = w.clone(); st.w[h] = 0
                c["drop"][h].append(val(st))
            st.w = eq
            c["eqw_eval"].append(val(st))
        g3["eqw_trained_posterior_STACKk_eqw_json"] = post_eqw_json["users"][s]["cells"]["n4000_m300_k1"]["hyper"]
        res["G3"] = g3
        save()

    if "G2" not in res and (NM_NETS / f"{s}.pt").exists():
        nm = nm_net(H)
        nm.load_state_dict(torch.load(NM_NETS / f"{s}.pt", map_location="cpu", weights_only=True))
        nm.eval()
        g2 = {}
        for cell in G2_CELLS:
            a_, l_ = post_json["users"][s]["cells"][cell]["pooled_setting"]
            r = {"recentre": [], "pooled": [], "full": [], "nm": [], "nm_hparams": None}
            for seed in range(N_SEEDS):
                n, m, kind, E_unl, E_lab, T_lab, li = ctx(U, s, cell, seed, train_images)
                r["recentre"].append(val(rec(E_unl)))
                r["pooled"].append(val(P.State(U, E_unl, E_lab, T_lab, a_, torch.full((H,), float(l_)), eq)))
                with torch.no_grad():
                    a, lam, w = full(P.features(U, E_unl, E_lab, T_lab, n, m, kind))
                    r["full"].append(val(P.State(U, E_unl, E_lab, T_lab, a, lam, w)))
                    a, lam, w = nm(nm_features(U, E_unl, E_lab, T_lab, n, m, kind))
                    r["nm"].append(val(P.State(U, E_unl, E_lab, T_lab, a, lam, w)))
                    r["nm_hparams"] = {"a": float(a), "lam": lam.tolist(), "w": w.tolist()}  # constant per cell
            r["pooled_setting"] = [a_, l_]
            g2[cell] = r
        res["G2"] = g2
        save()
    return res


def evaluate(names):
    train_images, val_concepts = setup()
    post_json = json.loads(Path(f"{AR}/posterior_STACKk.json").read_text())
    post_eqw = json.loads(Path(f"{AR}/posterior_STACKk_eqw.json").read_text())
    USER_DIR.mkdir(parents=True, exist_ok=True)
    for s in names:
        t0 = time.time()
        r = eval_user(s, train_images, val_concepts, post_json, post_eqw)
        log(f"{s} eval done in {time.time() - t0:.0f}s; sections {sorted(r)}")


# ---------------------------------------------------------------- summary
B_RESAMPLES = 10000


def paired(d, seed=0):
    """Per-user paired differences -> mean, population SD (ddof=0), bootstrap-over-users 95% CI, users improved."""
    d = np.asarray(d, float)
    rng = np.random.RandomState(seed)
    bs = d[rng.randint(0, len(d), (B_RESAMPLES, len(d)))].mean(1)
    return {"per_user": d.round(4).tolist(), "mean": float(d.mean()), "sd_pop": float(d.std()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n_improved": int((d > 0).sum()), "n_worse": int((d < 0).sum()), "n_users": len(d)}


def ms(x):
    x = np.asarray(x, float)
    return {"per_user": x.round(4).tolist(), "mean": float(x.mean()), "sd_pop": float(x.std())}


def summary():
    R = {s: json.loads((USER_DIR / f"{s}.json").read_text()) for s in USERS if (USER_DIR / f"{s}.json").exists()}
    us = [s for s in USERS if s in R]
    out = {"users": us, "n_seeds": N_SEEDS, "sd": "population SD over users (ddof=0)",
           "ci": f"percentile bootstrap over users, {B_RESAMPLES} resamples", "per_user": R, "summary": {}}
    S = out["summary"]
    # sanity
    S["sanity"] = {
        "harness_zero_abs_diff_STACKkD": ms([abs(R[s]["sanity"]["harness_zero_recentre"] - R[s]["sanity"]["harness_zero_STACKkD"]) for s in us]),
        "n4000_m300_k1_seeds0-4": {k: ms([R[s]["sanity"]["n4000_m300_k1_seeds0-4"][k] for s in us]) for k in ("recentre", "pooled", "hyper")},
        "n4000_m300_k1_posterior_json": {k: ms([R[s]["sanity"]["n4000_m300_k1_posterior_STACKk_json"][k] for s in us]) for k in ("recentre", "pooled", "hyper")},
        "hyper_minus_recentre_saved_nets": paired([R[s]["sanity"]["n4000_m300_k1_seeds0-4"]["hyper"] - R[s]["sanity"]["n4000_m300_k1_seeds0-4"]["recentre"] for s in us]),
        "hyper_saved_minus_json_abs": ms([abs(R[s]["sanity"]["n4000_m300_k1_seeds0-4"]["hyper"] - R[s]["sanity"]["n4000_m300_k1_posterior_STACKk_json"]["hyper"]) for s in us]),
    }
    # G1
    g = {k: [np.mean(R[s]["G1"][k]) for s in us] for k in ["n0"] + [f"n{n}" for n in G1_NS]}
    S["G1"] = {"acc": {k: ms(v) for k, v in g.items()},
               "diff_vs_n0": {k: paired(np.array(g[k]) - np.array(g["n0"])) for k in g if k != "n0"}}
    d50 = np.array(g["n50"]) - np.array(g["n0"])
    S["G1"]["n_users_diff_n50_in_[0.4,1.0]"] = int(((d50 >= 0.4) & (d50 <= 1.0)).sum())
    # G3
    heads = R[us[0]]["G3"]["heads"]
    S["G3"] = {"heads": heads, "drop_rule": "weight of head h set to 0, others unchanged (Top-1 invariant to renormalising)"}
    for tr in ("zero_recentre", "cal300_hyper"):
        allv = np.array([np.mean(R[s]["G3"][tr]["all"]) for s in us])
        cost = {h: paired(allv - np.array([np.mean(R[s]["G3"][tr]["drop"][i]) for s in us]))
                for i, h in enumerate(heads)}
        S["G3"][tr] = {"all": ms(allv), "cost_all_minus_drop": cost,
                       "max_cost_head": max(cost, key=lambda h: cost[h]["mean"]),
                       "max_cost": max(c["mean"] for c in cost.values())}
    c = S["G3"]["cal300_hyper"]
    c["eqw_eval_minus_all"] = paired([np.mean(R[s]["G3"]["cal300_hyper"]["eqw_eval"]) - np.mean(R[s]["G3"]["cal300_hyper"]["all"]) for s in us])
    c["eqw_trained_json"] = ms([R[s]["G3"]["eqw_trained_posterior_STACKk_eqw_json"] for s in us])
    c["mean_w"] = dict(zip(heads, np.mean([np.mean(R[s]["G3"]["cal300_hyper"]["w"], 0) for s in us], 0).round(3).tolist()))
    c["mean_lam"] = dict(zip(heads, np.mean([np.mean(R[s]["G3"]["cal300_hyper"]["lam"], 0) for s in us], 0).round(2).tolist()))
    c["mean_a"] = float(np.mean([np.mean(R[s]["G3"]["cal300_hyper"]["a"]) for s in us]))
    # G2
    g2u = [s for s in us if "G2" in R[s]]
    S["G2"] = {"users": g2u}
    if g2u:
        for cell in G2_CELLS:
            v = {k: np.array([np.mean(R[s]["G2"][cell][k]) for s in g2u]) for k in ("recentre", "pooled", "full", "nm")}
            rng = np.random.RandomState(1)
            idx = rng.randint(0, len(g2u), (B_RESAMPLES, len(g2u)))
            num, den = (v["nm"] - v["pooled"]), (v["full"] - v["pooled"])
            bs = num[idx].mean(1) / den[idx].mean(1)
            S["G2"][cell] = {"acc": {k: ms(x) for k, x in v.items()},
                             "full_minus_pooled": paired(den), "nm_minus_pooled": paired(num),
                             "full_minus_nm": paired(v["full"] - v["nm"]), "nm_minus_recentre": paired(v["nm"] - v["recentre"]),
                             "frac_gap_recovered": float(num.mean() / den.mean()),
                             "frac_gap_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             "nm_hparams": {s: R[s]["G2"][cell]["nm_hparams"] for s in g2u}}
    save_json(out, OUT_ROOT / "ablations.json")
    log(json.dumps(S, indent=1, default=float)[:20000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("train-nm", "eval", "summary"))
    ap.add_argument("--users", default=",".join(USERS))
    a = ap.parse_args()
    names = a.users.split(",")
    {"train-nm": lambda: train_nm(names), "eval": lambda: evaluate(names), "summary": summary}[a.step]()


if __name__ == "__main__":
    main()
