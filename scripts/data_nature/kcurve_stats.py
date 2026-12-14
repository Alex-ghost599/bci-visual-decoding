"""kcurve_stats: the averaging model of the test k-curve, posterior on/off, user-ranking stability, and the planned
statistics for the report (registered predictions F1-F5 of docs/experiments/predictions_2026-12-14.md; blueprint
T1-8, T1-14, T0-5). Pure numbers from the saved LOSO result JSONs, plus one embedding-based proxy; no training.

Questions and protocol
1. Averaging model (F1-F3). Per user, test Top-1 at k in K = {1,2,3,5,10,20,80} from the harness ladder
   (scripts/loso_confirm.py:ladder, disjoint blocks of k stored test viewings, k=80 = all) at n = 1000 unlabeled
   trials, m = 0 (zero) and m = 300 (cal300). M4 = per-user mean of the two M4 runs that have a ladder (STACKkP and
   STACKkP-final; STACKkP-rep has none). Each accuracy -> d' of the 200-alternative forced-choice equal-variance
   Gaussian model P_c(d') = int phi(x - d') Phi(x)^199 dx (as scripts/data_nature/kcurve.py). Fit 1/d'^2 = a/k + b
   by unweighted least squares on the 1/d'^2 scale (as kcurve.py); R^2 on the accuracy scale; k* = a/b. Uncertainty
   of (a, b, k*): (i) least-squares standard errors with a t(5) interval; (ii) parametric bootstrap (2000
   replicates) drawing each k-point as Binomial(N_eff_k, p_k)/N_eff_k independently over k, with three noise
   models: "indep" N_eff = 200 x blocks_k (all queries independent), "proxy" N_eff = 200 x blocks_k / deff_k where
   the design effect deff_k (clustering of queries within test images) is estimated per user from the M3 (STACK-k)
   single-trial test embeddings (k>1 queries approximated by averaging embeddings, not EEG), and "conservative"
   N_eff = 200 (every image counted once). Also the pooled fit (mean accuracy over users) and the pure averaging
   prediction d'_k = d'_1 sqrt(k). The same fit for the older models with ladders: M3 = STACKk (10 users, all k),
   M2 = STACKc2 and M1 = R3L (10 users, k in {1,5,20,80} only), STACKc2K and R3K (4 users: 01, 03, 05, 07, all k),
   plus per-k paired differences between models (ranking flip / crossover).
2. Posterior on vs off (F4): cal300 minus cal300_nopost (same model, same adapter, same pools) at k=1
   (test_single_top1_descriptive: mean over the first 20 test viewings) and k=80 (test_avg80), and val single, per
   user as the mean over the 3 M4 runs (STACKkP, STACKkP-rep, STACKkP-final).
3. Ranking stability (F5): Spearman rho over the 10 users between val single Top-1 of M0..M3 and M4 (3-run mean),
   zero and cal300; main.tex:399 claims rho >= 0.87 with M4 for M1-M3.
4. Planned statistics (T0-5) on test single (and on val single): M4-M0 zero, M4-M0 cal300, M4-M2 cal300, posterior
   on-off cal300. Paired mean, bootstrap 95% CI over users (10k resamples, percentile), users improved, exact
   two-sided Wilcoxon signed-rank p, two-sided sign test p, Holm over the 4 contrasts (per metric), d_z = mean / sd
   of the paired differences (ddof = 1; ddof = 0 also given). Headline table: mean, SD (ddof 0 and 1) per model.
5. Sanity checks: d' inversion against brentq; pooled fit against kcurve.py's numbers; M3 proxy accuracies from the
   embeddings against the STACKk JSON (zero test single, test avg80, ladder test_k*); headline means against
   report/main.tex Table 2.

Outputs: /workspace/data/bci/data_nature/kcurve_stats.json (figure-ready), per-user proxy cache under
/workspace/data/bci/data_nature/kcurve_stats/ (reruns skip finished users).
Run: bash scripts/data_nature/slot.sh python scripts/data_nature/kcurve_stats.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, norm, spearmanr, wilcoxon
from scipy.stats import t as tdist

from common import AR, EMB, OUT_ROOT, USERS, concept_split, images_of, save_json

K = np.array([1, 2, 3, 5, 10, 20, 80])
K4 = np.array([1, 5, 20, 80])
N_ALT, R_TEST = 200, 80
BLOCKS = np.array([len(range(0, max(R_TEST - k, 0) + 1, k)) for k in K])  # as loso_confirm.ladder
SEED = 20261214
N_PBOOT, N_UBOOT = 2000, 10000
OUT = OUT_ROOT / "kcurve_stats.json"
CACHE = OUT_ROOT / "kcurve_stats"
M4_RUNS = ["STACKkP", "STACKkP-rep", "STACKkP-final"]
M4_LADDER_RUNS = ["STACKkP", "STACKkP-final"]
MODELS = {"M0": ["base"], "M1": ["R3L"], "M2": ["STACKc2"], "M3": ["STACKk"], "M4": M4_RUNS}
LADDER_N = 1000

# ---------------------------------------------------------------- 200-AFC model: P_c(d') and its inverse
_z = np.linspace(-10, 30, 40001)
_dz = _z[1] - _z[0]
_logPhiN = (N_ALT - 1) * norm.logcdf(_z)


def pc(d):
    return float(np.sum(norm.pdf(_z - d) * np.exp(_logPhiN)) * _dz)


_DG = np.linspace(0, 12, 4801)
_PG = np.concatenate([np.sum(norm.pdf(_z[None] - c[:, None]) * np.exp(_logPhiN)[None], 1) * _dz
                      for c in np.array_split(_DG, 60)])
_keep = np.r_[True, np.diff(_PG) > 0] & (_PG < 1 - 1e-9)  # drop the saturated tail (P_c -> 1)
_DG, _PG = _DG[_keep], _PG[_keep]
assert np.all(np.diff(_PG) > 0) and _DG[-1] > 6


def acc2d(acc):
    """Top-1 fraction (array) -> d' by inverting the tabulated P_c."""
    return np.interp(np.clip(acc, _PG[0], _PG[-1]), _PG, _DG)  # d' in [0, _DG[-1]]


def d2acc(d):
    return np.interp(d, _DG, _PG)  # constant beyond the table ends


# ---------------------------------------------------------------- fit 1/d'^2 = a/k + b
def design(ks):
    return np.vstack([1.0 / ks, np.ones(len(ks))]).T


def fit_curve(ks, acc_pct):
    ks, acc = np.asarray(ks, float), np.asarray(acc_pct, float) / 100
    d = acc2d(acc)
    y = 1 / d**2
    X = design(ks)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = coef
    dof = len(ks) - 2
    out = {"k": ks.tolist(), "acc": (100 * acc).tolist(), "dprime": d.tolist(), "a": a, "b": b,
           "kstar": a / b if b > 0 else float("inf")}
    q = a / ks + b
    fit_acc = np.where(q > 0, d2acc(1 / np.sqrt(np.maximum(q, 1e-12))), 1.0)
    ss_tot = np.sum((acc - acc.mean()) ** 2)
    out["fit_acc"] = (100 * fit_acc).tolist()
    out["r2_acc"] = 1 - np.sum((acc - fit_acc) ** 2) / ss_tot
    pure = d2acc(d[0] * np.sqrt(ks))  # pure averaging from the k=1 point
    out["pure_sqrtk_acc"] = (100 * pure).tolist()
    out["r2_acc_pure_sqrtk"] = 1 - np.sum((acc - pure) ** 2) / ss_tot
    if dof > 0:
        res = y - X @ coef
        s2 = res @ res / dof
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        tq = tdist.ppf(0.975, dof)
        out.update(se_a=se[0], se_b=se[1], ci_b_t=[b - tq * se[1], b + tq * se[1]], dof=dof)
    return out


def pboot_fit(ks, acc_pct, n_eff, rng, nrep=N_PBOOT):
    """Parametric bootstrap of (a, b, k*): each k-point ~ Binomial(n_eff_k, p_k) / n_eff_k, independent over k."""
    ks, p = np.asarray(ks, float), np.asarray(acc_pct, float) / 100
    n = np.maximum(np.round(np.asarray(n_eff, float)).astype(int), 1)
    sim = rng.binomial(n[None], p[None], size=(nrep, len(ks))) / n[None]
    y = 1 / np.maximum(acc2d(sim), 1e-3) ** 2
    P = np.linalg.pinv(design(ks))  # (2, nk)
    ab = y @ P.T
    a, b = ab[:, 0], ab[:, 1]
    kst = np.where(b > 0, a / np.where(b > 0, b, 1), np.inf)
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"ci_a": pct(a), "ci_b": pct(b), "frac_b_le0": float(np.mean(b <= 0)),
            "ci_kstar": [float(np.quantile(kst, 0.025, method="lower")), float(np.quantile(kst, 0.975, method="higher"))],
            "se_b": float(np.std(b)), "median_kstar": float(np.median(kst))}


# ---------------------------------------------------------------- JSON access
def jload(tag, sub):
    p = Path(AR) / f"loso-{tag}-{sub}.json"
    return json.loads(p.read_text()) if p.exists() else None


def users_of(tag):
    return [s for s in USERS if (Path(AR) / f"loso-{tag}-{s}.json").exists()]


def ladder_curve(tags, sub, m, n=LADDER_N, ks=K):
    vals = []
    for tag in tags:
        d = jload(tag, sub)
        row = d["ladder"][f"n{n}_m{m}"]
        vals.append([row[f"test_k{k}"] for k in ks])
    return np.mean(vals, 0)


def metric(tags, sub, track, key):
    return float(np.mean([jload(t, sub)[track][key] for t in tags]))


# ---------------------------------------------------------------- statistics over users
def ubootstrap_ci(d, rng, nrep=N_UBOOT):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (nrep, len(d)))
    m = d[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(x, y, rng):
    d = np.asarray(x, float) - np.asarray(y, float)
    w = wilcoxon(d, method="exact", alternative="two-sided")
    npos, nnz = int(np.sum(d > 0)), int(np.sum(d != 0))
    return {"per_user_diff": d.tolist(), "mean": float(d.mean()), "ci95_boot": ubootstrap_ci(d, rng),
            "improved": npos, "n": len(d), "wilcoxon_exact_p": float(w.pvalue),
            "sign_test_p": float(binomtest(npos, nnz, 0.5).pvalue) if nnz else 1.0,
            "dz_ddof1": float(d.mean() / d.std(ddof=1)), "dz_ddof0": float(d.mean() / d.std(ddof=0)),
            "sd_ddof0": float(d.std(ddof=0)), "sd_ddof1": float(d.std(ddof=1))}


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def msd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd_ddof0": float(v.std(ddof=0)), "sd_ddof1": float(v.std(ddof=1)),
            "per_user": v.tolist()}


# ---------------------------------------------------------------- embedding proxy (M3 = STACK-k), cached per user
def proxy_user(sub):
    """M3 zero-track proxy from the saved single-trial embeddings: recentering offset from the harness's n=4000
    draw, equal-weight cosine score over heads, pessimistic ties. Exact for k=1 and k=80 (test_avg is the embedding
    of the 80-viewing EEG average); for 1<k<80 the query embedding is the average of k single-trial embeddings
    (proxy, not the harness's EEG average). Returns accuracies and per-k design effects."""
    cache = CACHE / f"{sub}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    z = np.load(f"{EMB}/{sub}.npz")
    single = z["single"]
    tr_concepts, _ = concept_split()
    train_images = images_of(tr_concepts)
    rng = np.random.RandomState(20261208 + 1)  # loso_confirm: SEED + 1, first draws = unlabeled pool
    pick = rng.choice(train_images, size=4000, replace=True)
    reps = rng.randint(0, single.shape[1], 4000)
    E = single[pick, reps].astype(np.float32)  # (4000, H, D)
    del single
    u = E.mean(0) - z["tmean"].astype(np.float32)  # (H, D)
    T = z["tgt"][-200:].astype(np.float32)  # (200, H, D) test targets (normalised)
    test = z["test"].astype(np.float32)  # (200, 80, H, D)

    def correct(q):  # q (200, H, D) -> (200,) bool, pessimistic ties
        e = q - u[None]
        e /= np.linalg.norm(e, axis=-1, keepdims=True)
        S = np.einsum("ihd,jhd->ij", e, T)
        return (S >= np.diag(S)[:, None]).sum(1) == 1

    out = {"acc": {}, "deff": {}, "acc_first20_k1": None}
    for k, nb in zip(K, BLOCKS):
        if k == 80:
            C = correct(z["test_avg"].astype(np.float32))[:, None]
        else:
            C = np.stack([correct(test[:, r:r + k].mean(1)) for r in range(0, R_TEST - k + 1, k)], 1)
        assert C.shape[1] == nb
        p = C.mean()
        ci = C.mean(1)  # per-image accuracy
        var_cluster = ci.var(ddof=1) / len(ci)
        var_binom = p * (1 - p) / C.size
        out["acc"][str(k)] = 100 * float(p)
        out["deff"][str(k)] = float(var_cluster / var_binom) if nb > 1 else 1.0
        if k == 1:
            out["acc_first20_k1"] = 100 * float(C[:, :20].mean())
    CACHE.mkdir(parents=True, exist_ok=True)
    save_json(out, cache)
    return out


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    R = {"protocol": {"K": K.tolist(), "blocks_per_k": BLOCKS.tolist(), "ladder_n": LADDER_N,
                      "M4_ladder_runs": M4_LADDER_RUNS, "M4_runs": M4_RUNS, "models": MODELS,
                      "n_param_boot": N_PBOOT, "n_user_boot": N_UBOOT, "seed": SEED,
                      "sd_note": "sd_ddof0 = population SD, sd_ddof1 = sample SD"}}
    sanity = {}
    # d' inversion vs brentq
    chk = [0.08, 0.2, 0.45]
    sanity["dprime_inversion"] = {str(a): [float(acc2d(np.array(a))), brentq(lambda d: pc(d) - a, 0, 10)] for a in chk}

    # --- proxy (design effects) per user
    proxy = {s: proxy_user(s) for s in USERS}
    st = {s: jload("STACKk", s) for s in USERS}
    sanity["proxy_vs_STACKk_json"] = {
        s: {"proxy_first20_k1": proxy[s]["acc_first20_k1"], "json_zero_test_single": st[s]["zero"]["test_single_top1_descriptive"],
            "proxy_k80": proxy[s]["acc"]["80"], "json_zero_test_avg80": st[s]["zero"]["test_avg80_top1_descriptive"],
            "proxy_k": [proxy[s]["acc"][str(k)] for k in K],
            "json_ladder_n4000_m0": [st[s]["ladder"]["n4000_m0"][f"test_k{k}"] for k in K]} for s in USERS}
    deff = {s: np.array([proxy[s]["deff"][str(k)] for k in K]) for s in USERS}
    R["design_effect_proxy"] = {"per_user": {s: deff[s].tolist() for s in USERS},
                                "mean": np.mean([deff[s] for s in USERS], 0).tolist()}

    # --- (1) averaging model for M4
    fits = {}
    for track, m in (("zero", 0), ("cal300", 300)):
        per = {}
        for s in USERS:
            acc = ladder_curve(M4_LADDER_RUNS, s, m)
            f = fit_curve(K, acc)
            nb = 200 * BLOCKS
            f["pboot"] = {"indep": pboot_fit(K, acc, nb, rng), "proxy": pboot_fit(K, acc, nb / deff[s], rng),
                          "conservative": pboot_fit(K, acc, np.full(len(K), 200), rng)}
            f["per_run"] = {t: {kk: fit_curve(K, ladder_curve([t], s, m))[kk] for kk in ("a", "b", "kstar", "r2_acc")}
                            for t in M4_LADDER_RUNS}
            f4000 = fit_curve(K, ladder_curve(M4_LADDER_RUNS, s, m, n=4000))
            f["n4000"] = {kk: f4000[kk] for kk in ("a", "b", "kstar", "r2_acc")}
            per[s] = f
        mean_acc = np.mean([per[s]["acc"] for s in USERS], 0)
        pooled = fit_curve(K, mean_acc)
        pooled_n4000 = fit_curve(K, np.mean([ladder_curve(M4_LADDER_RUNS, s, m, n=4000) for s in USERS], 0))
        kst = np.array([per[s]["kstar"] for s in USERS])
        summ = {
            "a": msd([per[s]["a"] for s in USERS]), "b": msd([per[s]["b"] for s in USERS]), "kstar": msd(kst),
            "kstar_median": float(np.median(kst)), "kstar_ci95_users": ubootstrap_ci(kst, rng),
            "r2_acc": msd([per[s]["r2_acc"] for s in USERS]),
            "r2_acc_pure_sqrtk": msd([per[s]["r2_acc_pure_sqrtk"] for s in USERS]),
            "n_r2_ge_095": int(sum(per[s]["r2_acc"] >= 0.95 for s in USERS)),
            "n_b_pos_ci_excl0": {mdl: int(sum(per[s]["b"] > 0 and per[s]["pboot"][mdl]["ci_b"][0] > 0 for s in USERS))
                                 for mdl in ("indep", "proxy", "conservative")},
            "n_b_pos_tci_excl0": int(sum(per[s]["b"] > 0 and per[s]["ci_b_t"][0] > 0 for s in USERS)),
            "kstar_n4000": msd([per[s]["n4000"]["kstar"] for s in USERS]),
        }
        fits[track] = {"per_user": per, "pooled": pooled, "pooled_n4000": pooled_n4000, "summary": summ}
    R["M4_fit"] = fits

    # --- older models (fit + paired per-k differences)
    older = {}
    cfgs = {"M4": (M4_LADDER_RUNS, K, USERS), "M3_STACKk": (["STACKk"], K, USERS),
            "M2_STACKc2": (["STACKc2"], K4, USERS), "M1_R3L": (["R3L"], K4, USERS),
            "STACKc2K": (["STACKc2K"], K, users_of("STACKc2K")), "R3K": (["R3K"], K, users_of("R3K"))}
    curves = {}
    for name, (tags, ks, us) in cfgs.items():
        older[name] = {"users": us, "k": ks.tolist()}
        for track, m in (("zero", 0), ("cal300", 300)):
            cv = {s: ladder_curve(tags, s, m, ks=ks) for s in us}
            curves[(name, track)] = cv
            ff = {s: fit_curve(ks, cv[s]) for s in us}
            older[name][track] = {
                "mean_acc": np.mean([cv[s] for s in us], 0).tolist(),
                "per_user_acc": {s: cv[s].tolist() for s in us},
                "a": msd([ff[s]["a"] for s in us]), "b": msd([ff[s]["b"] for s in us]),
                "kstar": msd([ff[s]["kstar"] for s in us]), "r2_acc": msd([ff[s]["r2_acc"] for s in us]),
                "pooled": {kk: fit_curve(ks, np.mean([cv[s] for s in us], 0))[kk] for kk in ("a", "b", "kstar", "r2_acc")}}
    R["older_models"] = older

    def kdiff(A, B, track, ks_sel):
        ua = set(cfgs[A][2]) & set(cfgs[B][2])
        us = [s for s in USERS if s in ua]
        ka, kb = list(cfgs[A][1]), list(cfgs[B][1])
        out = {"users": us, "k": [int(k) for k in ks_sel], "mean": [], "ci95": [], "improved": []}
        for k in ks_sel:
            d = np.array([curves[(A, track)][s][ka.index(k)] - curves[(B, track)][s][kb.index(k)] for s in us])
            out["mean"].append(float(d.mean())); out["ci95"].append(ubootstrap_ci(d, rng))
            out["improved"].append(int(np.sum(d > 0)))
        mm = np.array(out["mean"])
        sc = np.where(np.sign(mm[:-1]) != np.sign(mm[1:]))[0]
        if len(sc):  # first sign change, linear in log k
            i = sc[0]
            lk = np.log(ks_sel[i]) + (0 - mm[i]) * (np.log(ks_sel[i + 1]) - np.log(ks_sel[i])) / (mm[i + 1] - mm[i])
            out["crossover_k"] = float(np.exp(lk))
        else:
            out["crossover_k"] = None
        return out

    flips = {}
    for track in ("zero", "cal300"):
        flips[track] = {"M3-M2_10users": kdiff("M3_STACKk", "M2_STACKc2", track, K4),
                        "M3-STACKc2K_4users": kdiff("M3_STACKk", "STACKc2K", track, K),
                        "M4-M2_10users": kdiff("M4", "M2_STACKc2", track, K4),
                        "M4-STACKc2K_4users": kdiff("M4", "STACKc2K", track, K),
                        "M3-M1_10users": kdiff("M3_STACKk", "M1_R3L", track, K4),
                        "STACKc2K-R3K_4users": kdiff("STACKc2K", "R3K", track, K),
                        "M4-M3_10users": kdiff("M4", "M3_STACKk", track, K)}
    R["ranking_flip"] = flips

    # --- (2) posterior on vs off
    post = {}
    for key, lab in (("test_single_top1_descriptive", "test_k1_first20"), ("test_avg80_top1_descriptive", "test_k80"),
                     ("val_single_top1", "val_k1")):
        on = [metric(M4_RUNS, s, "cal300", key) for s in USERS]
        off = [metric(M4_RUNS, s, "cal300_nopost", key) for s in USERS]
        r = paired(on, off, rng)
        r["on"], r["off"] = msd(on), msd(off)
        r["per_run_mean_diff"] = {t: float(np.mean([jload(t, s)["cal300"][key] - jload(t, s)["cal300_nopost"][key]
                                                    for s in USERS])) for t in M4_RUNS}
        post[lab] = r
    R["posterior_on_off"] = post

    # --- headline table and (3) ranking stability
    keys = {"val_k1": "val_single_top1", "test_k1": "test_single_top1_descriptive", "test_k80": "test_avg80_top1_descriptive"}
    vals = {}
    for mdl, tags in MODELS.items():
        for track in ("zero", "cal300", "cal300_nopost"):
            if track == "cal300_nopost" and mdl != "M4":
                continue
            for lab, key in keys.items():
                vals[(mdl, track, lab)] = np.array([metric(tags, s, track, key) for s in USERS])
    R["headline"] = {f"{m}/{t}/{l}": msd(v) for (m, t, l), v in vals.items()}
    R["headline_M4_runs"] = {f"{t}/{track}/{l}": msd([jload(t, s)[track][key] for s in USERS])
                             for t in M4_RUNS for track in ("zero", "cal300", "cal300_nopost") for l, key in keys.items()}
    rank = {}
    for track in ("zero", "cal300"):
        mat = {}
        names = list(MODELS)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                mat[f"{a}-{b}"] = float(spearmanr(vals[(a, track, "val_k1")], vals[(b, track, "val_k1")])[0])
        with_m4 = {m: mat[f"{m}-M4"] for m in ("M1", "M2", "M3")}
        rank[track] = {"pairs": mat, "with_M4_M1toM3": with_m4, "min_with_M4": min(with_m4.values()),
                       "M0_with_M4": mat["M0-M4"],
                       "test_k1_with_M4": {m: float(spearmanr(vals[(m, track, "test_k1")], vals[("M4", track, "test_k1")])[0])
                                           for m in ("M0", "M1", "M2", "M3")}}
    R["rank_stability"] = rank

    # --- (4) planned contrasts
    contrasts = {"M4-M0_zero": (("M4", "zero"), ("M0", "zero")), "M4-M0_cal300": (("M4", "cal300"), ("M0", "cal300")),
                 "M4-M2_cal300": (("M4", "cal300"), ("M2", "cal300")),
                 "post_on-off_cal300": (("M4", "cal300"), ("M4", "cal300_nopost"))}
    stats = {}
    for lab in ("test_k1", "val_k1", "test_k80"):
        rows = {c: paired(vals[(a[0], a[1], lab)], vals[(b[0], b[1], lab)], rng) for c, (a, b) in contrasts.items()}
        hw = holm([rows[c]["wilcoxon_exact_p"] for c in contrasts])
        hs = holm([rows[c]["sign_test_p"] for c in contrasts])
        for c, pw, ps in zip(contrasts, hw, hs):
            rows[c]["holm_wilcoxon_p"], rows[c]["holm_sign_p"] = pw, ps
        stats[lab] = rows
    R["planned_contrasts"] = stats
    R["sanity"] = sanity

    # --- verdicts
    fz, fc = fits["zero"]["summary"], fits["cal300"]["summary"]
    post80 = post["test_k80"]["mean"]
    R["verdicts"] = {
        "F1": {"criterion": "R2>=0.95 for >=9/10 users", "zero": fz["n_r2_ge_095"], "cal300": fc["n_r2_ge_095"],
               "pass_zero": fz["n_r2_ge_095"] >= 9, "pass_cal300": fc["n_r2_ge_095"] >= 9},
        "F2": {"criterion": "b>0, bootstrap CI excl 0, >=9/10 users", "zero": fz["n_b_pos_ci_excl0"],
               "cal300": fc["n_b_pos_ci_excl0"],
               "pass_zero_proxy": fz["n_b_pos_ci_excl0"]["proxy"] >= 9, "pass_cal300_proxy": fc["n_b_pos_ci_excl0"]["proxy"] >= 9},
        "F3": {"criterion": "mean k* in [2,6] zero", "mean_kstar_zero": fz["kstar"]["mean"],
               "pass": 2 <= fz["kstar"]["mean"] <= 6, "mean_kstar_cal300": fc["kstar"]["mean"]},
        "F4": {"criterion": "|on-off at k=80| <= 0.5 pp mean", "mean": post80, "pass": abs(post80) <= 0.5},
        "F5": {"criterion": "min Spearman(M1..M3, M4) >= 0.87 (val single)", "zero": rank["zero"]["min_with_M4"],
               "cal300": rank["cal300"]["min_with_M4"],
               "pass": min(rank["zero"]["min_with_M4"], rank["cal300"]["min_with_M4"]) >= 0.87},
    }
    save_json(R, OUT)
    print(json.dumps(R["verdicts"], indent=1, default=float))


if __name__ == "__main__":
    main()
