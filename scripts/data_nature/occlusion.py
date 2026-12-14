"""Channel and time occlusion on the saved M4 (STACK-kP) models: which inputs does the decoder use? (predictions E1-E3)

Question: how much validation single-trial Top-1 (zero-label track) does each held-out user lose when groups of
channels or time windows of the input EEG are zeroed at test time? This measures importance for a model trained on
all channels and the full 0-1 s window; it is NOT the accuracy of a model retrained on fewer channels / a shorter
window (such a model could re-route to the remaining inputs).

Protocol (identical to scripts/loso_confirm.py, zero track, except for the occlusion):
- model: /workspace/data/bci/models/STACKkP/<user>.pt (trained without that user), loaded with sesame.load_model;
- unlabeled pool: n = 4000 of the user's training-image single trials, drawn exactly as the harness does
  (RandomState(SEED + 1): images with replacement from the training concepts, random stored repetition);
- recentering u_k = mean normalised head-k embedding of the pool - tmean_k, recomputed on the SAME occluded pool,
  so the offset matches the occluded input (the zero track has no posterior: M4's zero track = recentering only);
- val: 10 galleries, gallery j = j-th image of each of the 200 val concepts, query = stored repetition j % 4;
  Top-1/Top-5 with pessimistic ties, averaged over the 10 galleries (2000 queries per user, chance 0.5%);
- occlusion: the selected channels / time samples are set to 0 in every unlabeled and query trial (the release is
  MVNN-whitened and baseline-corrected, so 0 is the mean). Time axis: sample i <-> t = 4 i ms (0-0.996 s window).
Conditions: none; post17 (17 parieto-occipital), front17 (17 frontal / fronto-central), fp12 (Fp1, Fp2), rand17
(17 random channels, mean over 3 fixed draws), and time windows t0-100, t100-200, t200-300, t300-400, t0-400,
t400-500, t500-1000 (ms, half-open [a, b)).

Outputs: /workspace/data/bci/data_nature/occlusion/<user>.json (per-user cache; finished users are skipped on rerun)
and /workspace/data/bci/data_nature/occlusion.json (per user, drops vs none, mean / population SD (ddof=0), paired
bootstrap CIs over users (10k), counts of users with a drop, verdicts for E1-E3, reproduction check against
/workspace/data/bci/autoresearch/loso-STACKkP-final-<user>.json zero/val_single_top1).

Run: CUDA_VISIBLE_DEVICES=1 bash scripts/data_nature/slot.sh python scripts/data_nature/occlusion.py [--users sub-01,sub-02]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from bci.adapt.data import concept_split, images_of, load_features
from bci.research import sesame

SPLIT_SEED, N_VAL, SEED, N_UNLABELED = 20261205, 200, 20261208, 4000
COMPACT = Path("/workspace/data/bci/things-eeg2-atm/compact")
MODELS = Path("/workspace/data/bci/models/STACKkP")
AR = Path("/workspace/data/bci/autoresearch")
OUT = Path("/workspace/data/bci/data_nature")
USERS = [f"sub-{i:02d}" for i in range(1, 11)]
FS = 250  # Hz; sample 0 = stimulus onset

POST17 = ["O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"]
# Fz is not in the montage: the 15 Fp/AF/F channels plus the two fronto-central channels next to the midline
FRONT17 = ["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "F2", "F4", "F6", "F8", "FC1", "FC2"]
FP12 = ["Fp1", "Fp2"]
WINDOWS_MS = {"t0-100": (0, 100), "t100-200": (100, 200), "t200-300": (200, 300), "t300-400": (300, 400),
              "t0-400": (0, 400), "t400-500": (400, 500), "t500-1000": (500, 1000)}
N_RAND = 3


def topk(scores):  # as loso_confirm.topk: pessimistic ties
    target = scores.diag()[:, None]
    rank = (scores >= target).sum(1) - 1
    return float((rank < 1).float().mean()), float((rank < 5).float().mean())


def conditions(ch_names):
    idx = {c: i for i, c in enumerate(ch_names)}
    for g in (POST17, FRONT17, FP12):
        missing = [c for c in g if c not in idx]
        assert not missing, f"channels not in montage: {missing}"
    assert not set(POST17) & set(FRONT17)
    C = len(ch_names)
    conds = {"none": ("ch", [])}
    conds["post17"] = ("ch", [idx[c] for c in POST17])
    conds["front17"] = ("ch", [idx[c] for c in FRONT17])
    conds["fp12"] = ("ch", [idx[c] for c in FP12])
    g = np.random.RandomState(SEED + 77)
    for r in range(N_RAND):
        conds[f"rand17_{r}"] = ("ch", sorted(g.choice(C, 17, replace=False).tolist()))
    for name, (a, b) in WINDOWS_MS.items():
        conds[name] = ("t", list(range(a * FS // 1000, b * FS // 1000)))
    return conds


def occlude(x, kind, sel):
    if not sel:
        return x
    x = x.clone()
    if kind == "ch":
        x[..., sel, :] = 0
    else:
        x[..., sel] = 0
    return x


def run_user(sub, feats, train_images, val_concepts, ch_names, device):
    cache = OUT / "occlusion" / f"{sub}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    model = sesame.load_model(MODELS / f"{sub}.pt", device)
    data = np.load(COMPACT / sub / "eeg_training_f16.npy", mmap_mode="r")  # (16540, 4, 63, 250) f16
    reps = data.shape[1]
    rng = np.random.RandomState(SEED + 1)  # same draws as loso_confirm.evaluate
    pick = rng.choice(train_images, size=N_UNLABELED, replace=True)
    prep = rng.randint(0, reps, N_UNLABELED)
    unl = torch.from_numpy(np.stack([data[i, r] for i, r in zip(pick, prep)]).astype(np.float32))
    queries, gals = [], []
    for j in range(10):
        idx = val_concepts * 10 + j
        queries.append(torch.from_numpy(np.ascontiguousarray(data[idx, j % reps]).astype(np.float32)))
        gals.append(feats.train_img[torch.from_numpy(idx)])
    # sanity: GFP of the pool's mean evoked response (latency of the peak, ms)
    gfp = unl.mean(0).std(0).numpy()
    res = {"user": sub, "gfp_peak_ms": float(4 * np.argmax(gfp)), "gfp": gfp.round(4).tolist(), "cond": {}}
    for name, (kind, sel) in conditions(ch_names).items():
        with torch.no_grad():
            pred = sesame.adapt(model, occlude(unl, kind, sel), None, device)  # zero track: recentering only
            v1, v5 = [], []
            for q, gl in zip(queries, gals):
                a, b = topk(pred.scores(occlude(q, kind, sel).to(device), gl.to(device)))
                v1.append(a); v5.append(b)
        res["cond"][name] = {"top1": 100 * float(np.mean(v1)), "top5": 100 * float(np.mean(v5)), "n_occluded": len(sel)}
        print(sub, name, round(res["cond"][name]["top1"], 2), flush=True)
    res["seconds"] = round(time.time() - t0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, cache)
    return res


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    g = np.random.RandomState(seed)
    m = x[g.randint(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarise(per_user):
    users = sorted(per_user)
    conds = list(per_user[users[0]]["cond"])
    top1 = {c: np.array([per_user[u]["cond"][c]["top1"] for u in users]) for c in conds}
    top1["rand17"] = np.mean([top1[f"rand17_{r}"] for r in range(N_RAND)], 0)
    base = top1["none"]
    summ = {}
    for c, v in top1.items():
        d = base - v
        summ[c] = {"top1_mean": float(v.mean()), "top1_sd": float(v.std()),
                   "drop_pp_mean": float(d.mean()), "drop_pp_sd": float(d.std()), "drop_pp_ci95": boot_ci(d),
                   "rel_drop_of_mean": float(d.mean() / base.mean()), "n_users_dropped": int((d > 0).sum()),
                   "drop_pp_per_user": dict(zip(users, d.round(3).tolist()))}
    dp, df = base - top1["post17"], base - top1["front17"]
    diff = dp - 2 * df
    e1 = {"drop_post17": float(dp.mean()), "drop_front17": float(df.mean()),
          "post_minus_2front_ci95": boot_ci(diff), "users_post_gt_2front": int((diff > 0).sum()),
          "pass": bool(dp.mean() > 2 * df.mean())}
    d_fp = float((base - top1["fp12"]).mean())
    e2 = {"drop_fp12": d_fp, "ci95": summ["fp12"]["drop_pp_ci95"], "pass": bool(d_fp <= 0.3)}
    d04, d510 = float((base - top1["t0-400"]).mean()), float((base - top1["t500-1000"]).mean())
    e3 = {"drop_t0_400_pp": d04, "rel_drop_t0_400": d04 / float(base.mean()), "drop_t500_1000_pp": d510,
          "pass_part1": bool(d04 / base.mean() > 0.5), "pass_part2": bool(d510 <= 1.0)}
    e3["pass"] = e3["pass_part1"] and e3["pass_part2"]
    ref = {}
    for u in users:
        p = AR / f"loso-STACKkP-final-{u}.json"
        if p.exists():
            r = json.loads(p.read_text())["zero"]["val_single_top1"]
            ref[u] = {"harness": r, "here": per_user[u]["cond"]["none"]["top1"],
                      "diff": per_user[u]["cond"]["none"]["top1"] - r}
    return {"users": users, "n_users": len(users), "summary": summ, "E1": e1, "E2": e2, "E3": e3,
            "reproduction": ref, "sd": "population SD (ddof=0) over users", "ci": "percentile bootstrap over users, 10k"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default=",".join(USERS))
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    feats = load_features(COMPACT)
    train_concepts, val_concepts = concept_split(SPLIT_SEED, N_VAL)
    train_images = images_of(train_concepts)
    ch_names = json.loads((COMPACT / "sub-01" / "meta.json").read_text())["training"]["ch_names"]
    per_user = {}
    for sub in args.users.split(","):
        per_user[sub] = run_user(sub, feats, train_images, val_concepts, ch_names, device)
    # summary over every cached user
    for p in sorted((OUT / "occlusion").glob("sub-*.json")):
        per_user.setdefault(p.stem, json.loads(p.read_text()))
    out = summarise(per_user)
    out["channels"] = {"post17": POST17, "front17": FRONT17, "fp12": FP12,
                       "rand17": {f"rand17_{r}": [ch_names[i] for i in conditions(ch_names)[f"rand17_{r}"][1]]
                                  for r in range(N_RAND)}}
    out["windows_ms"] = WINDOWS_MS
    out["per_user"] = {u: {"gfp_peak_ms": r["gfp_peak_ms"], "cond": r["cond"]} for u, r in per_user.items()}
    tmp = OUT / "occlusion.json.tmp"
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, OUT / "occlusion.json")
    print(json.dumps({k: out[k] for k in ("E1", "E2", "E3", "reproduction")}, indent=1))


if __name__ == "__main__":
    main()
