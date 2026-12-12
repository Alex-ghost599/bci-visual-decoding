#!/usr/bin/env python3
"""Offline per-user posterior adaptation on dumped embeddings (``loso_confirm.py --dump-emb``).

Question (2026-12-11). On the best model (STACK-k), can a hypernetwork turn a new user's supplied data into a better
per-user *posterior* than (i) plain recentring, (ii) the same posterior with one pooled setting, or (iii) the same
posterior tuned per user by leave-one-out on their own labels? And does the answer depend on the quality of the
supplied data (single trials vs averages of 2 or 4 viewings)?

Two differences from the earlier hypernetworks (R3, STACK-H, E5P):
- **Training tasks.** The hypernetwork is meta-trained only on OTHER users' dumps. Each of those users was held out
  from its own fold's backbone, so its embeddings are out-of-sample, exactly like a new user's. Earlier hypernetworks
  were trained on the backbone's own training users, whose needed correction is ~0 (in-sample).
- **What it outputs.** Not a prior or initial guess, but the hyperparameters of a closed-form posterior, computed from
  the supplied data: recentring strength, ridge strength per head, head weights. The inputs are invariant statistics
  (sizes, data quality, offsets, leave-one-out accuracies), so it transfers across the folds' different embedding
  spaces.

Posterior family, per head h (embeddings L2-normalised, frozen backbone):
  z = normalize(e - a u_h),  u_h = mean(unlabelled e_h) - tmean_h           recentring, strength a
  y = s_h z + z B_h,  B_h = (Z^T Z + lam_h I)^-1 Z^T (T - s_h Z)            ridge towards the labelled targets (m > 0),
                                                                            prior = identity (scaled by s_h)
  score = sum_h w_h cos(y_h, t_h)

Methods per (n unlabelled, m labelled, data quality k):
  recentre   a = 1, no ridge, equal weights (= STACK-k's label-free adaptation; checked against the harness number)
  pooled     a, lam on a grid, picked on the other users' episodes (one setting per cell)
  loo        lam (shared) and head weights picked per user by leave-one-out retrieval on their own labels; a = 1
  hyper      the hypernetwork's hyperparameters (meta-trained on the other users, all cells at once)
  oracle     a, lam picked on this user's own val queries (upper bound for the family; not a method)
Evaluation follows loso_confirm's val protocol: the held-out user's single trials of the 200 val concepts, 10 x
200-way, pessimistic ties; context draws are averaged over seeds.

Usage: python scripts/posterior_adapt.py [--emb /workspace/data/bci/emb/STACKk] [--out ...json] [--users sub-01,...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from bci.adapt.data import concept_split, images_of
from bci.research.posterior import KINDS, LOGK, REF_LAMS, Hyper, State, features, loo_acc_per_head, ridge  # noqa: F401

SPLIT_SEED, N_VAL, SEED = 20261205, 200, 20261208  # = loso_confirm
N_UNLABELED = 4000
LAMS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 1e4)
AS = (0.0, 0.5, 0.75, 1.0, 1.25)
NS, MS = (200, 4000), (0, 30, 100, 300, 1000)


def load_user(root: Path, s: str) -> dict:
    d = np.load(root / f"{s}.npz")
    f = lambda k: torch.from_numpy(d[k].astype(np.float32))
    return {"k1": f("single"), "k2": f("avg2"), "k4": f("avgR")[:, None], "tgt": f("tgt"), "tmean": f("tmean"),
            "heads": [str(h) for h in d["heads"]]}


def supply(U, kind, imgs, rng):
    X = U[kind]
    return X[torch.from_numpy(imgs), torch.from_numpy(rng.randint(0, X.shape[1], len(imgs)))]  # (n, H, D)


def val_top1(U, st, val_concepts):
    acc = []
    for j in range(10):
        idx = torch.from_numpy(val_concepts * 10 + j)
        S = st.scores(U["k1"][idx, j % U["k1"].shape[1]], U["tgt"][idx])
        acc.append(((S >= S.diag()[:, None]).sum(1) == 1).float().mean().item())
    return 100 * float(np.mean(acc))


def context(U, n, m, kind, train_images, rng):
    E_unl = supply(U, kind, rng.choice(train_images, n, replace=True), rng)
    if m == 0:
        return E_unl, None, None, None
    li = rng.choice(train_images, m, replace=False)
    return E_unl, supply(U, kind, li, rng), U["tgt"][torch.from_numpy(li)], li


def meta_train(users, train_images, steps, seed, log=None, equal_weights=False):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    H = users[0]["tmean"].size(0)
    net = Hyper(3 + 2 * H + len(REF_LAMS) * H, H)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(steps):
        loss = 0.0
        for _ in range(8):
            U = users[rng.randint(len(users))]
            n = int(np.exp(rng.uniform(np.log(50), np.log(4000))))
            m = int(rng.choice(MS))
            kind = KINDS[rng.randint(3)]
            E_unl, E_lab, T_lab, li = context(U, n, m, kind, train_images, rng)
            with torch.no_grad():
                f = features(U, E_unl, E_lab, T_lab, n, m, kind)
            a, lam, w = net(f)
            if equal_weights:
                w = torch.ones_like(w)
            st = State(U, E_unl, E_lab, T_lab, a, lam, w)
            pool = train_images if li is None else np.setdiff1d(train_images, li)
            q = torch.from_numpy(rng.choice(pool, 200, replace=False))
            S = st.scores(U["k1"][q, torch.from_numpy(rng.randint(0, 4, 200))], U["tgt"][q]) / (H * 0.05)
            loss = loss + F.cross_entropy(S, torch.arange(200)) / 8
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log and step % 500 == 0:
            log(f"  meta step {step} loss {loss.item():.3f}")
    return net


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="/workspace/data/bci/emb/STACKk")
    ap.add_argument("--out", default="/workspace/data/bci/autoresearch/posterior_STACKk.json")
    ap.add_argument("--users", default=None, help="comma-separated (default: every dumped user)")
    ap.add_argument("--seeds", type=int, default=5, help="context draws per cell")
    ap.add_argument("--meta-steps", type=int, default=3000)
    ap.add_argument("--save-nets", default=None,
                    help="only meta-train each user's hypernetwork (on the other users) and save its state_dict to DIR/<user>.pt")
    ap.add_argument("--equal-weights", action="store_true",
                    help="ablation: the hypernetwork sets only a and lam; head weights stay equal (training and evaluation)")
    ap.add_argument("--harness", default="/workspace/data/bci/autoresearch/loso-STACKkD-{s}.json")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    root = Path(args.emb)
    names = args.users.split(",") if args.users else sorted(p.stem for p in root.glob("sub-??.npz"))
    users = {s: load_user(root, s) for s in names}
    train_concepts, val_concepts = concept_split(SPLIT_SEED, N_VAL)
    train_images = images_of(train_concepts)
    H = len(users[names[0]]["heads"])
    eq = torch.ones(H)
    out = {"users": {}, "cells": [f"n{n}_m{m}_{k}" for n in NS for m in MS for k in KINDS]}
    if Path(args.out).exists():
        out = json.loads(Path(args.out).read_text())
    log = lambda s: print(s, flush=True)

    # 1. reproduction of the harness's label-free number (same rng draws as loso_confirm)
    for s, U in users.items():
        rng = np.random.RandomState(SEED + 1)
        pick = rng.choice(train_images, size=N_UNLABELED, replace=True)
        E = U["k1"][torch.from_numpy(pick), torch.from_numpy(rng.randint(0, U["k1"].shape[1], N_UNLABELED))]
        mine = val_top1(U, State(U, E, None, None, 1.0, None, eq), val_concepts)
        hp = Path(args.harness.format(s=s))
        ref = json.loads(hp.read_text())["zero"]["val_single_top1"] if hp.exists() else float("nan")
        log(f"{s} reproduction: offline recentring {mine:.2f} vs harness zero {ref:.2f}")
        out["users"].setdefault(s, {})["repro"] = [mine, ref]

    if args.save_nets:
        d = Path(args.save_nets); d.mkdir(parents=True, exist_ok=True)
        if not (d / "all.pt").exists():  # for users of another dataset/headset: meta-trained on every dumped user
            net = meta_train(list(users.values()), train_images, args.meta_steps, SEED, log, args.equal_weights)
            torch.save(net.state_dict(), d / "all.tmp.pt"); os.replace(d / "all.tmp.pt", d / "all.pt")
            log("all-users hypernetwork saved")
        for s in names:
            if (d / f"{s}.pt").exists():
                continue
            net = meta_train([users[o] for o in names if o != s], train_images, args.meta_steps, SEED + int(s[-2:]), log,
                             args.equal_weights)
            torch.save(net.state_dict(), d / f"{s}.tmp.pt"); os.replace(d / f"{s}.tmp.pt", d / f"{s}.pt")
            log(f"{s} hypernetwork saved")
        return 0

    # 2. per held-out user: pooled setting and hypernetwork from the OTHER users, then every cell
    for s in names:
        if "cells" in out["users"][s]:
            continue
        t0 = time.time()
        U, others = users[s], [users[o] for o in names if o != s]
        net = meta_train(others, train_images, args.meta_steps, SEED + int(s[-2:]), log, args.equal_weights)
        res = {}
        for n in NS:
            for m in MS:
                for kind in KINDS:
                    cell = {k: [] for k in ("recentre", "pooled", "loo", "hyper", "oracle")}
                    # pooled: grid point with the best mean episode accuracy on the other users (2 draws each)
                    grid = [(a, lam) for a in AS for lam in (LAMS if m else (None,))]
                    prng = np.random.RandomState(SEED + 77)
                    best, best_acc = None, -1
                    ctxs = [(V, context(V, n, m, kind, train_images, prng)) for V in others for _ in range(2)]
                    for a, lam in grid:
                        acc = 0.0
                        for V, (E_unl, E_lab, T_lab, li) in ctxs:
                            st = State(V, E_unl, E_lab, T_lab, a, None if lam is None else torch.full((H,), lam), eq)
                            acc += val_top1(V, st, val_concepts)
                        if acc > best_acc:
                            best, best_acc = (a, lam), acc
                    for seed in range(args.seeds):
                        rng = np.random.RandomState(SEED + 1000 * seed + int(s[-2:]))
                        E_unl, E_lab, T_lab, li = context(U, n, m, kind, train_images, rng)
                        full = lambda lam: None if lam is None else torch.full((H,), lam)
                        cell["recentre"].append(val_top1(U, State(U, E_unl, None, None, 1.0, None, eq), val_concepts))
                        cell["pooled"].append(val_top1(U, State(U, E_unl, E_lab, T_lab, best[0], full(best[1]), eq), val_concepts))
                        if m:
                            u = E_unl.mean(0) - U["tmean"]
                            Z = F.normalize(E_lab - u, dim=2).transpose(0, 1)
                            accs = [loo_acc_per_head(Z, T_lab.transpose(0, 1), full(lam)) for lam in LAMS]
                            j = int(np.argmax([x.mean().item() for x in accs]))
                            w = accs[j] / accs[j].sum() * H if accs[j].sum() > 0 else eq
                            cell["loo"].append(val_top1(U, State(U, E_unl, E_lab, T_lab, 1.0, full(LAMS[j]), w), val_concepts))
                        else:
                            cell["loo"].append(cell["recentre"][-1])
                        with torch.no_grad():
                            a, lam, w = net(features(U, E_unl, E_lab, T_lab, n, m, kind))
                            if args.equal_weights:
                                w = eq
                            cell["hyper"].append(val_top1(U, State(U, E_unl, E_lab, T_lab, a, lam, w), val_concepts))
                        cell["oracle"].append(max(val_top1(U, State(U, E_unl, E_lab, T_lab, a, full(lam), eq), val_concepts)
                                                  for a, lam in grid))
                    res[f"n{n}_m{m}_{kind}"] = {k: float(np.mean(v)) for k, v in cell.items()} | {"pooled_setting": best}
        out["users"][s]["cells"] = res
        tmp = Path(args.out).with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, args.out)
        log(f"{s} done in {time.time() - t0:.0f}s: " + " | ".join(
            f"{c} " + "/".join(f"{res[c][k]:.2f}" for k in ("recentre", "pooled", "loo", "hyper", "oracle"))
            for c in ("n4000_m0_k1", "n200_m0_k1", "n4000_m30_k1", "n4000_m300_k1", "n4000_m300_k4")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
