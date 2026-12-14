"""Variance components of the new-user embedding offset over user ⊃ day ⊃ session, and image-specific reliability
within a session vs across days (registered predictions B1-B3, docs/experiments/predictions_2026-12-14.md).

Question
  Is the per-user embedding offset (the thing recentering removes) a stable user trait, or does it move from day to
  day / session to session? Do image-specific responses repeat across days as well as within a session? Do users
  whose offset is far from the population decode worse without labels?

Data
  Out-of-sample STACK-k (M3) single-trial embeddings, /workspace/data/bci/emb/STACKk/sub-XX.npz ("single",
  (16540, 4 stored reps, 5 heads, 128), unit norm per head). Each user's embeddings come from the fold that held that
  user out, so different users live in different (similar) fold spaces. Session map from common.session_map: every
  training image has both day-1 viewings (stored reps 1, 3) in one session (1 or 2) and both day-2 viewings (reps 0, 2)
  in one session (3 or 4). Only training-concept images (14,540, val concepts excluded) with a known session map.

Protocol
  (1) Offsets. Per user and session s: per-image session mean m_i = mean of its two viewings in s; offset
      o_s = mean_i m_i - tmean (per head). Day offset = mean of its 2 session offsets, user offset = mean of 2 days.
      Variance = trace (sum over the 128 dims) per head. Balanced nested method-of-moments ANOVA:
        noise N_s   = trace Var_i(m_i) / n_i   (analytic SE^2 of the mean, image = cluster; split-half cross-check)
        D_ses(u,d)  = ||o_ud1 - o_ud2||^2 / 2,  D_day(u) = ||o_u1 - o_u2||^2 / 2,  S_user = sum_u ||o_u - o_bar||^2 / 9
        s2_ses|day  = mean D_ses - mean N_s
        s2_day|user = mean D_day - mean D_ses / 2
        s2_user     = S_user - mean D_day / 2
      Users live in different fold spaces, so s2_user is computed (a) unaligned and (b) after generalized orthogonal
      Procrustes alignment of each fold's target space (per head, fitted on the 14,540 training-concept image targets),
      applied to the offsets. Orthogonal maps leave the within-user components unchanged. B1 primary = aligned,
      mean over heads of per-head ratios. Bootstrap over users (10k) for the ratio CI.
  (2) Reliability. Embeddings centred by their (session, rep) cell mean. Per head, pooled cosine
      rel(r, r') = sum_i <x_ir, x_ir'> / sqrt(sum_i ||x_ir||^2 sum_i ||x_ir'||^2). Same-session pairs (1,3), (0,2);
      cross-day pairs (0,1), (0,3), (2,1), (2,3). Ratio = cross-day / same-session (head-averaged reliabilities).
      Per-user CI: bootstrap over images (1000). Same in input space: release EEG, 2000 random training-concept images
      (seed EVAL_SEED), 63 ch x 0-0.5 s (125 samples) flattened (also 0-1 s, and 0-0.5 s in 20-ms bins = 63 x 25),
      same centring and pairs.
      Within-session pairs are further split into same run / different run.
  (3) B3. Distance of each user's (aligned) offset from the mean of the other 9 users' aligned offsets,
      sqrt(sum over heads of squared distance); Spearman with M4 (STACKkP-final) zero-track val_single_top1.
  Sanity: M3 zero-track val Top-1 reproduced from the embeddings with the harness RNG (recentering, n=4000); the
  embeddings were dumped by the STACKkD run (same recipe, retrained), so the reference is loso-STACKkD-sub-XX.json.

Outputs
  /workspace/data/bci/data_nature/varcomp.json (per user + summary); per-user caches in data_nature/varcomp_cache/.
  Run: bash scripts/data_nature/slot.sh python scripts/data_nature/varcomp.py   (resumable, per-user caches)
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

from common import (AR, BIDS, COMPACT, EVAL_SEED, OUT_ROOT, PERM, USERS, concept_split, images_of, load_emb,
                    save_json, session_map)

CACHE = OUT_ROOT / "varcomp_cache"
OUT = OUT_ROOT / "varcomp.json"
SEED = 20261208  # loso_confirm SEED
SAME = [(1, 3), (0, 2)]
CROSS = [(0, 1), (0, 3), (2, 1), (2, 3)]
PAIRS = SAME + CROSS
N_BOOT_IMG, N_BOOT_USER, N_EEG_IMG = 1000, 10000, 2000
DAY_REPS = {1: (1, 3), 2: (0, 2)}


def run_map(sub: str) -> np.ndarray:
    """(16540, 4) int8 run number (within session) of each stored rep; 0 = unknown. Same ordering rule as session_map."""
    cache = OUT_ROOT / "runmap" / f"{sub}.npy"
    if cache.exists():
        return np.load(cache)
    import pandas as pd
    occ = collections.defaultdict(list)
    for ses in range(1, 5):
        for f in sorted(glob.glob(f"{BIDS}/{sub}/ses-{ses:02d}/eeg/*task-train_run-*_events.tsv")):
            run = int(f.split("run-")[1][:2])
            d = pd.read_csv(f, sep="\t", usecols=["onset", "trial_type", "tot_img_number"])
            d = d[d.trial_type == "image"]
            for img, on in zip(d.tot_img_number.astype(int) - 1, d.onset):
                occ[img].append((ses, run, on))
    R = np.zeros((16540, 4), np.int8)
    for img, o in occ.items():
        if len(o) != 4 or img >= 16540:
            continue
        o.sort()
        for r in range(4):
            R[img, r] = o[PERM[r]][1]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, R)
    os.replace(tmp, cache)
    return R


def pair_stats(X):
    """X (n_img, 4, ...feature) centred. Returns per-image dot products (n, 6, H?) and squared norms (n, 4, H?)."""
    dots = np.stack([(X[:, a] * X[:, b]).sum(-1) for a, b in PAIRS], 1)
    sq = (X ** 2).sum(-1)
    return dots, sq


def rel_from(dots, sq):
    """Pooled cosine per pair from per-image sums; returns (6, ...) reliabilities."""
    D, Q = dots.sum(0), sq.sum(0)
    return np.stack([D[p] / np.sqrt(Q[a] * Q[b]) for p, (a, b) in enumerate(PAIRS)])


def reliability_block(X, S, R, rng, nboot):
    """X (n, 4, H, F) or (n, 4, F) raw; S, R (n, 4) session/run maps. Centre per (session, rep) cell and compute
    same-session vs cross-day reliability, its bootstrap over images, and same-run vs different-run split."""
    X = X.copy()
    for r in range(4):
        for s in np.unique(S[:, r]):
            m = S[:, r] == s
            X[m, r] -= X[m, r].mean(0, keepdims=True)
    dots, sq = pair_stats(X)
    cos_img = np.stack([dots[:, p] / np.sqrt(sq[:, a] * sq[:, b]) for p, (a, b) in enumerate(PAIRS)], 1)

    def summ(d, q):
        rel = rel_from(d, q)  # (6, H) or (6,)
        same, cross = rel[:2].mean(0), rel[2:].mean(0)
        return rel, same, cross

    rel, same, cross = summ(dots, sq)
    same_m, cross_m = float(np.mean(same)), float(np.mean(cross))
    boots = []
    for _ in range(nboot):
        ix = rng.randint(0, len(X), len(X))
        _, s_, c_ = summ(dots[ix], sq[ix])
        boots.append(np.mean(c_) / np.mean(s_))
    out = {"n_images": int(len(X)), "rel_per_pair": rel.tolist(), "pairs": [list(p) for p in PAIRS],
           "same_session": np.atleast_1d(same).tolist(), "cross_day": np.atleast_1d(cross).tolist(),
           "same_session_mean": same_m, "cross_day_mean": cross_m, "ratio": cross_m / same_m,
           "ratio_ci95_img_boot": np.percentile(boots, [2.5, 97.5]).tolist(),
           "ratio_per_head": (np.atleast_1d(cross) / np.atleast_1d(same)).tolist(),
           "mean_image_cosine_same": float(cos_img[:, :2].mean()), "mean_image_cosine_cross": float(cos_img[:, 2:].mean())}
    # within-session pairs: same run vs different run
    sr = {}
    for name, cond in (("same_run", True), ("diff_run", False)):
        num, den = [], []
        for p, (a, b) in enumerate(SAME):
            m = (R[:, a] == R[:, b]) == cond
            if m.sum() < 50:
                continue
            num.append(dots[m, p].sum(0) / np.sqrt(sq[m, a].sum(0) * sq[m, b].sum(0)))
            den.append(int(m.sum()))
        sr[name] = {"n_pairs": int(sum(den)), "rel": float(np.mean(num)) if num else None}
    out["within_session_by_run"] = sr
    return out


def user_block(sub, trc, val):
    path = CACHE / f"{sub}.npz"
    jpath = CACHE / f"{sub}.json"
    if path.exists() and jpath.exists():
        return
    z = load_emb(sub)
    E, tm, T = z["single"], z["tmean"], z["tgt"][:16540]
    S, R = session_map(sub), run_map(sub)
    imgs = images_of(trc)
    imgs = imgs[S[imgs].min(1) > 0]
    res = {"sub": sub, "n_train_concept_images_known": int(len(imgs))}
    # (1) offsets per session
    o_s, o_match, N_s, N_split, n_s = [], [], [], [], []
    rng = np.random.RandomState(EVAL_SEED)
    for s in (1, 2, 3, 4):
        a, b = DAY_REPS[1 if s <= 2 else 2]
        I = imgs[S[imgs, a] == s]
        assert (S[I, b] == s).all()
        m = 0.5 * (E[I, a] + E[I, b])  # (n, H, D)
        mu = m.mean(0)
        o_s.append(mu - tm)
        o_match.append(mu - T[I].mean(0))
        N_s.append(m.var(0, ddof=1).sum(-1) / len(I))
        sh = []
        for _ in range(20):
            p = rng.permutation(len(I))
            h = len(I) // 2
            sh.append(((m[p[:h]].mean(0) - m[p[h:2 * h]].mean(0)) ** 2).sum(-1) / 4)
        N_split.append(np.mean(sh, 0))
        n_s.append(len(I))
    res["n_images_per_session"] = n_s
    # (2) embedding reliability
    res["rel_emb"] = reliability_block(E[imgs], S[imgs], R[imgs], np.random.RandomState(EVAL_SEED + 1), N_BOOT_IMG)
    # (2b) input-space reliability on the release EEG
    g = np.random.RandomState(EVAL_SEED + 2)
    sel = np.sort(g.choice(imgs, N_EEG_IMG, replace=False))
    X = np.load(f"{COMPACT}/{sub}/eeg_training_f16.npy", mmap_mode="r")[sel].astype(np.float32)  # (n, 4, 63, 250)
    res["rel_eeg_0_500ms"] = reliability_block(X[..., :125].reshape(len(sel), 4, -1), S[sel], R[sel],
                                               np.random.RandomState(EVAL_SEED + 3), N_BOOT_IMG)
    res["rel_eeg_0_1000ms"] = reliability_block(X.reshape(len(sel), 4, -1), S[sel], R[sel],
                                                np.random.RandomState(EVAL_SEED + 4), 200)
    del X
    # sanity: M3 zero-track val Top-1 (recentering only) with the harness RNG
    all_tr = images_of(trc)
    r_ = np.random.RandomState(SEED + 1)
    pick = r_.choice(all_tr, size=4000, replace=True)
    u = E[pick, r_.randint(0, 4, 4000)].mean(0) - tm
    acc = []
    for j in range(10):
        idx = val * 10 + j
        q = E[idx, j % 4] - u
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        sc = np.einsum("qhd,ghd->qg", q, T[idx])
        acc.append(((sc >= np.diag(sc)[:, None]).sum(1) == 1).mean())
    res["sanity_m3_zero_val_top1"] = 100 * float(np.mean(acc))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"{sub}.tmp.npz", o_s=np.stack(o_s), o_match=np.stack(o_match), N_s=np.stack(N_s),
             N_split=np.stack(N_split), tgt_tr=T[images_of(trc)].astype(np.float16), tmean=tm)
    os.replace(CACHE / f"{sub}.tmp.npz", path)
    save_json(res, jpath)
    print(sub, "done", json.dumps({"rel_ratio_emb": round(res["rel_emb"]["ratio"], 3),
                                   "rel_ratio_eeg": round(res["rel_eeg_0_500ms"]["ratio"], 3),
                                   "sanity": round(res["sanity_m3_zero_val_top1"], 2)}), flush=True)


def eeg_binned(sub, trc):
    """Input-space reliability on the same 2000 images, 0-0.5 s averaged in 20-ms bins (5 samples): 63 x 25 features.
    Low-passing removes high-frequency noise that dominates the raw-sample cosine. Cached separately."""
    jpath = CACHE / f"{sub}-eegbin.json"
    if jpath.exists():
        return
    S, R = session_map(sub), run_map(sub)
    imgs = images_of(trc)
    imgs = imgs[S[imgs].min(1) > 0]
    sel = np.sort(np.random.RandomState(EVAL_SEED + 2).choice(imgs, N_EEG_IMG, replace=False))  # same as user_block
    X = np.load(f"{COMPACT}/{sub}/eeg_training_f16.npy", mmap_mode="r")[sel][..., :125].astype(np.float32)
    X = X.reshape(len(sel), 4, 63, 25, 5).mean(-1).reshape(len(sel), 4, -1)
    save_json(reliability_block(X, S[sel], R[sel], np.random.RandomState(EVAL_SEED + 6), N_BOOT_IMG), jpath)
    print(sub, "eeg binned done", flush=True)


def procrustes(A, B):
    """Orthogonal W minimising ||A W - B||_F."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def gpa(Ts, iters=10):
    """Generalized Procrustes per head. Ts list of (n, H, D). Returns W (U, H, D, D) and fit diagnostics."""
    U, H, D = len(Ts), Ts[0].shape[1], Ts[0].shape[2]
    W = np.tile(np.eye(D), (U, H, 1, 1))
    for h in range(H):
        ref = Ts[0][:, h]
        for _ in range(iters):
            for u in range(U):
                W[u, h] = procrustes(Ts[u][:, h], ref)
            ref = np.mean([Ts[u][:, h] @ W[u, h] for u in range(U)], 0)
    diag = {}
    for name, ww in (("raw", np.tile(np.eye(D), (U, H, 1, 1))), ("aligned", W)):
        cs = []
        for h in range(H):
            al = [Ts[u][:, h] @ ww[u, h] for u in range(U)]
            cs.append(np.mean([(al[a] * al[b]).sum(-1).mean() for a in range(U) for b in range(a + 1, U)]))
        diag[f"mean_pairwise_target_cosine_{name}"] = cs
    return W, diag


def components(o, N):
    """o (U, 4 sessions, H, D) offsets, N (U, 4, H) noise. Nested method-of-moments, per head (traces)."""
    od = 0.5 * np.stack([o[:, 0] + o[:, 1], o[:, 2] + o[:, 3]], 1)  # day offsets (U, 2, H, D)
    ou = od.mean(1)
    D_ses = np.stack([((o[:, 0] - o[:, 1]) ** 2).sum(-1) / 2, ((o[:, 2] - o[:, 3]) ** 2).sum(-1) / 2], 1)  # (U,2,H)
    D_day = ((od[:, 0] - od[:, 1]) ** 2).sum(-1) / 2  # (U, H)
    S_user = ((ou - ou.mean(0)) ** 2).sum(-1).sum(0) / (len(o) - 1)  # (H,)
    s_ses = D_ses.mean((0, 1)) - N.mean((0, 1))
    s_day = D_day.mean(0) - D_ses.mean((0, 1)) / 2
    s_user = S_user - D_day.mean(0) / 2
    return {"noise_N": N.mean((0, 1)), "D_ses": D_ses.mean((0, 1)), "D_day": D_day.mean(0), "S_user_raw": S_user,
            "s2_ses_given_day": s_ses, "s2_day_given_user": s_day, "s2_user": s_user,
            "ratio_day_over_user": s_day / s_user, "ratio_ses_over_user": s_ses / s_user}


def boot_ci(x, rng, n=N_BOOT_USER):
    x = np.asarray(x, float)
    b = x[rng.randint(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5]).tolist()


def tolist(d):
    return {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def main():
    trc, val = concept_split()
    for sub in USERS:
        user_block(sub, trc, val)
        eeg_binned(sub, trc)
    C = [np.load(CACHE / f"{s}.npz") for s in USERS]
    J = [json.load(open(CACHE / f"{s}.json")) for s in USERS]
    for j, s in zip(J, USERS):
        j["rel_eeg_0_500ms_bin20"] = json.load(open(CACHE / f"{s}-eegbin.json"))
    heads = [str(h) for h in load_emb(USERS[0])["heads"]]
    o = np.stack([c["o_s"] for c in C]).astype(np.float64)  # (U, 4, H, D)
    om = np.stack([c["o_match"] for c in C]).astype(np.float64)
    N = np.stack([c["N_s"] for c in C]).astype(np.float64)
    Nsp = np.stack([c["N_split"] for c in C]).astype(np.float64)
    W, gdiag = gpa([c["tgt_tr"].astype(np.float64) for c in C])
    o_al = np.einsum("ushd,uhde->ushe", o, W)
    om_al = np.einsum("ushd,uhde->ushe", om, W)
    out = {"heads": heads, "users": USERS, "procrustes": gdiag, "sd_convention": "population SD (ddof=0) over users"}
    comps = {}
    for name, oo in (("aligned", o_al), ("unaligned", o), ("aligned_matched_targets", om_al)):
        c = components(oo, N)
        c["B1_ratio_mean_over_heads"] = float(np.mean(c["ratio_day_over_user"]))
        c["B1_ratio_of_head_means"] = float(np.mean(c["s2_day_given_user"]) / np.mean(c["s2_user"]))
        c["within_user_total_over_user"] = float(np.mean((c["s2_day_given_user"] + c["s2_ses_given_day"]) / c["s2_user"]))
        comps[name] = tolist(c)
    # noise cross-check: analytic vs split-half
    comps["noise_check"] = {"analytic_mean_per_head": N.mean((0, 1)).tolist(),
                            "split_half_mean_per_head": Nsp.mean((0, 1)).tolist()}
    # bootstrap over users for B1 (aligned)
    rng = np.random.RandomState(EVAL_SEED)
    br, br2, br3 = [], [], []
    for _ in range(N_BOOT_USER):
        ix = rng.randint(0, 10, 10)
        if len(np.unique(ix)) < 3:
            continue
        c = components(o_al[ix], N[ix])
        br.append(np.mean(c["ratio_day_over_user"]))
        br2.append(np.mean(c["s2_day_given_user"]) / np.mean(c["s2_user"]))
        br3.append(np.mean((c["s2_day_given_user"] + c["s2_ses_given_day"]) / c["s2_user"]))
    comps["aligned"]["B1_ratio_ci95_user_boot"] = np.percentile(br, [2.5, 97.5]).tolist()
    comps["aligned"]["B1_ratio_of_head_means_ci95_user_boot"] = np.percentile(br2, [2.5, 97.5]).tolist()
    comps["aligned"]["within_user_total_over_user_ci95_user_boot"] = np.percentile(br3, [2.5, 97.5]).tolist()
    # context: common vs user-specific parts (aligned)
    ou = o_al.mean(1)
    od = np.stack([o_al[:, :2].mean(1), o_al[:, 2:].mean(1)], 1)
    dd = od[:, 1] - od[:, 0]
    comps["context_aligned"] = {
        "common_offset_sq_norm": (ou.mean(0) ** 2).sum(-1).tolist(),
        "mean_user_offset_sq_norm": (ou ** 2).sum(-1).mean(0).tolist(),
        "day2_minus_day1_common_sq_norm": (dd.mean(0) ** 2).sum(-1).tolist(),
        "day2_minus_day1_mean_sq_norm": (dd ** 2).sum(-1).mean(0).tolist()}
    per_user_day = {}
    for u, s in enumerate(USERS):
        per_user_day[s] = {
            "D_day_minus_Dses_over_2": (((od[u, 0] - od[u, 1]) ** 2).sum(-1) / 2
                                        - np.mean([((o_al[u, 0] - o_al[u, 1]) ** 2).sum(-1) / 2,
                                                   ((o_al[u, 2] - o_al[u, 3]) ** 2).sum(-1) / 2], 0) / 2).tolist(),
            "offset_sq_norm": (ou[u] ** 2).sum(-1).tolist()}
    comps["per_user_aligned"] = per_user_day
    out["varcomp"] = comps
    # (2) reliability
    rel = {}
    for key in ("rel_emb", "rel_eeg_0_500ms", "rel_eeg_0_500ms_bin20", "rel_eeg_0_1000ms"):
        ratios = np.array([j[key]["ratio"] for j in J])
        rel[key] = {"per_user": {s: j[key] for s, j in zip(USERS, J)},
                    "ratio_mean": float(ratios.mean()), "ratio_sd": float(ratios.std()),
                    "ratio_ci95_user_boot": boot_ci(ratios, np.random.RandomState(EVAL_SEED + 5)),
                    "n_users_ratio_ge_0.85": int((ratios >= 0.85).sum()),
                    "same_mean": float(np.mean([j[key]["same_session_mean"] for j in J])),
                    "cross_mean": float(np.mean([j[key]["cross_day_mean"] for j in J])),
                    "ratio_of_user_means": float(np.mean([j[key]["cross_day_mean"] for j in J])
                                                 / np.mean([j[key]["same_session_mean"] for j in J]))}
    out["reliability"] = rel
    # (3) B3
    m4 = np.array([json.load(open(f"{AR}/loso-STACKkP-final-{s}.json"))["zero"]["val_single_top1"] for s in USERS])
    m3 = np.array([json.load(open(f"{AR}/loso-STACKk-{s}.json"))["zero"]["val_single_top1"] for s in USERS])
    b3 = {"m4_zero_val_top1": m4.tolist(), "m3_zero_val_top1": m3.tolist()}
    for name, oo in (("aligned", o_al), ("unaligned", o)):
        uo = oo.mean(1)  # (U, H, D)
        dist = np.array([np.sqrt(((uo[u] - np.delete(uo, u, 0).mean(0)) ** 2).sum()) for u in range(10)])
        r4, p4 = spearmanr(dist, m4)
        r3, p3 = spearmanr(dist, m3)
        b3[name] = {"distance": dist.tolist(), "spearman_m4": float(r4), "p_m4": float(p4),
                    "spearman_m3": float(r3), "p_m3": float(p3)}
    nrm = np.sqrt((o.mean(1) ** 2).sum((-1, -2)))
    b3["offset_norm"] = {"value": nrm.tolist(), "spearman_m4": float(spearmanr(nrm, m4)[0])}
    out["B3"] = b3
    # sanity
    san = np.array([j["sanity_m3_zero_val_top1"] for j in J])
    m3d = np.array([json.load(open(f"{AR}/loso-STACKkD-{s}.json"))["zero"]["val_single_top1"] for s in USERS])
    out["sanity_m3_zero_val_top1"] = {"reproduced": san.tolist(), "harness_STACKkD_dump_run": m3d.tolist(),
                                      "max_abs_diff": float(np.abs(san - m3d).max()),
                                      "harness_STACKk_json_run": m3.tolist()}
    out["n_images"] = {s: {"known": j["n_train_concept_images_known"], "per_session": j["n_images_per_session"]}
                       for s, j in zip(USERS, J)}
    save_json(out, OUT)
    a = comps["aligned"]
    print("B1 ratio (mean over heads) aligned", round(a["B1_ratio_mean_over_heads"], 4), a["B1_ratio_ci95_user_boot"],
          "unaligned", round(comps["unaligned"]["B1_ratio_mean_over_heads"], 4))
    print("B2 emb ratio", rel["rel_emb"]["ratio_mean"], rel["rel_emb"]["n_users_ratio_ge_0.85"],
          "eeg", rel["rel_eeg_0_500ms"]["ratio_mean"], rel["rel_eeg_0_500ms"]["n_users_ratio_ge_0.85"])
    print("B3 rho aligned", b3["aligned"]["spearman_m4"], "unaligned", b3["unaligned"]["spearman_m4"])
    print("sanity max diff", out["sanity_m3_zero_val_top1"]["max_abs_diff"])


if __name__ == "__main__":
    main()
