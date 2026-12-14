"""Single-trial signal and within-user ceilings on the release test EEG (predictions D1-D5, 2026-12-14 register).

Questions
  D1  What share of a single trial's variance is image-specific (between-repeat covariance), after removing the
      image-independent mean response? Also the share of the image-independent mean response (ERP) itself.
  D2  CPU port of scripts/noise_ceiling.py: per-user 200-way leave-one-out template ceiling (k = 1); earlier GPU
      values 14.9, 11.3, 21.8, 22.0, 12.5, 20.2, 21.2, 36.8, 7.4, 32.5. Plus the ceiling as a function of k.
  D3  Spearman rho between ceiling(k=1) and M4 cal300 test Top-1 at k = 1 and at k = 80 (report tab:peruser,
      3-run means); pass if rho_k1 >= 0.5 and rho_k80 < rho_k1.
  D4/D5  Time-resolved within-user decodability: template Top-1 from one 20-ms bin at a time.

Data: /workspace/data/bci/things-eeg2-atm/compact/sub-XX/eeg_test_f16.npy, (200 images, 80 reps, 63 ch, 250 samples),
250 Hz, samples 0..249 = 0..996 ms after onset (the release crops -200..0 ms; see src/bci/raw/export_release_format.py
[..., 50:]). Sample s <-> 4 s ms; 5-sample bin b <-> [20 b, 20 b + 20) ms.

Whitening (identical to scripts/noise_ceiling.py): residuals = trials minus their image mean; channel covariance
Sc from residuals, Wc = (shrunk Sc)^-1/2; time covariance St from Wc-whitened residuals, Wt = (shrunk St)^-1/2;
shrinkage S -> 0.9 S + 0.1 mean(diag S) I; x_w = Wc x Wt (Kronecker space x time). Full window: x averaged in
5-sample bins first (63 x 50 = 3150 dims). Per-bin analysis: one bin's 5 raw samples x 63 channels (315 dims), with
Wc (63x63) and Wt (5x5) estimated from that bin's residuals. Channel groups: Wc, Wt from that subset.

Template matching (Euclidean in whitened space, argmin over 200 images):
  "orig" (D2, = noise_ceiling.py): query = one rep r of image i; template of image i = mean of its other 79 reps,
         templates of other images = mean of all 80 reps; averaged over all 80 r.
  "split" (k-curve, per-bin, channel groups): the 80 rep indices are permuted and cut into 80/k blocks; for each block,
         query = mean of image i's k reps in the block, templates of ALL images = mean of the other 80 - k reps
         (equal template noise for all candidates, no bias at large k). k = 1 uses the identity partition; k > 1
         averages over N_PERM random partitions (seed 20261214 + k). Chance = 0.5%.

Pre-specified read-outs (written before any run):
  D1 primary: release space at full 250 Hz resolution (63 x 250); secondary: 5-sample-binned release space and
     the whitened space. image-specific share = mean_i [ |sum_r y_ir|^2 - sum_r |y_ir|^2 ] / (R (R-1)) / mean |y_ir|^2,
     y = x - mean over all (i, r). ERP share = |mean_ir x|^2 / mean |x_ir|^2. Pass if share < 1% in 10/10 users.
  D2: "orig" k = 1 within +-1.5 pp of the earlier value in every user.
  D3: Spearman over the 10 users, ceiling = D2 "orig" k = 1; M4 values = report/main.tex tab:peruser (3-run means)
      cal300 test k=1 and k=80. Bootstrap (10k resamples of users) CIs for rho and for rho_k80 - rho_k1.
  D4: per-bin "split" k = 1; peak bin = argmax Top-1; pass if the peak-bin centre lies in [80, 200] ms in 10/10 users.
  D5: on the 10-user mean k = 1 curve, mean over bins starting >= 500 ms of (Top-1 - chance), divided by
      (peak Top-1 - chance); pass if < 0.25. Per-user ratios and the raw (not chance-subtracted) ratio reported too.
  Onset: first bin with Top-1 > chance + 3 SE, SE = sqrt(p0 (1 - p0) / N_q), p0 = 1/200, N_q = 200 * 80 / k.

Outputs: per user /workspace/data/bci/data_nature/ceiling/sub-XX.json (cached; finished users are skipped),
summary + per user /workspace/data/bci/data_nature/ceiling.json.
Run: bash scripts/data_nature/slot.sh python scripts/data_nature/ceiling.py [sub-01 ...]   (CPU, single thread)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr

from common import AR, COMPACT, OUT_ROOT, USERS, save_json

SHRINK, BIN, N_PERM, N_PERM_BIN = 0.1, 5, 20, 5
KS = (1, 2, 5, 10, 20, 40)
CHANCE = 0.5
EARLIER = dict(zip(USERS, [14.9, 11.3, 21.8, 22.0, 12.5, 20.2, 21.2, 36.8, 7.4, 32.5]))
# report/main.tex tab:peruser (M4, 3-run mean per user): test k=1 cal300, test k=80 cal300, test k=1 zero, k=80 zero
M4_TEST_K1_CAL = dict(zip(USERS, [8.57, 9.28, 11.41, 7.64, 8.07, 10.96, 9.82, 10.92, 5.58, 12.89]))
M4_TEST_K80_CAL = dict(zip(USERS, [58.0, 47.3, 52.8, 47.7, 49.3, 51.3, 49.5, 42.2, 49.7, 58.8]))
M4_TEST_K1_ZERO = dict(zip(USERS, [7.71, 8.49, 9.16, 6.67, 5.71, 9.77, 8.37, 7.96, 5.01, 11.36]))
M4_TEST_K80_ZERO = dict(zip(USERS, [53.5, 45.5, 44.3, 38.0, 44.7, 48.5, 41.8, 36.0, 44.5, 53.2]))
M4_VAL_K1_CAL = dict(zip(USERS, [10.53, 9.92, 11.98, 9.72, 7.85, 12.60, 12.42, 13.40, 7.97, 17.63]))
M4_RUN_TAGS = ("STACKkP", "STACKkP-rep", "STACKkP-final")

CH = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7',
      'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
      'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1', 'Pz',
      'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']  # release order (meta.json)
GROUPS = {
    "parieto_occipital_17": "P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split(),
    "frontal_17": "Fp1 Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 F2 F4 F6 F8 FC1 FC2".split(),
    "fp_2": "Fp1 Fp2".split(),
}
OUT_USER = OUT_ROOT / "ceiling"
OUT = OUT_ROOT / "ceiling.json"


def inv_sqrt(S, s=SHRINK):
    S = (1 - s) * S + s * S.diagonal().mean() * np.eye(S.shape[0])
    e, V = np.linalg.eigh(S)
    return (V * np.clip(e, 1e-10, None) ** -0.5) @ V.T


def whiten(x):
    """x (I, R, C, T) float64 -> Kronecker-whitened (I, R, C*T), as scripts/noise_ceiling.py."""
    I, R, C, T = x.shape
    res = x - x.mean(1, keepdims=True)
    A = res.transpose(0, 1, 3, 2).reshape(-1, C)
    Wc = inv_sqrt(A.T @ A / (I * R * T))
    rc = np.matmul(Wc, res)
    B = rc.reshape(-1, T)
    Wt = inv_sqrt(B.T @ B / (I * R * C))
    del res, rc, A, B
    return np.matmul(np.matmul(Wc, x), Wt.T).reshape(I, R, C * T)


def top1_orig(W):
    """noise_ceiling.py definition: own template = LOO mean of 79 reps, others = mean of 80. Returns %."""
    I, R, _ = W.shape
    tot = W.sum(1)
    full = tot / R
    nf = (full * full).sum(1)
    hits = 0
    eye = np.arange(I)
    for r in range(R):
        q = W[:, r]
        loo = (tot - q) / (R - 1)
        S = 2 * q @ full.T - nf[None]
        S[eye, eye] = 2 * (q * loo).sum(1) - (loo * loo).sum(1)
        hits += int((S.argmax(1) == eye).sum())
    return 100.0 * hits / (I * R)


def top1_split(W, k, n_perm, seed):
    """Query = mean of k held-out reps; all templates = mean of the other R - k reps. Returns % (mean over perms)."""
    I, R, _ = W.shape
    tot = W.sum(1)
    rng = np.random.RandomState(seed)
    perms = [np.arange(R)] if k == 1 else [rng.permutation(R) for _ in range(n_perm)]
    eye = np.arange(I)
    hits = n = 0
    for p in perms:
        for blk in p.reshape(-1, k):
            qs = W[:, blk].sum(1)
            T = (tot - qs) / (R - k)
            S = 2 * (qs / k) @ T.T - (T * T).sum(1)[None]
            hits += int((S.argmax(1) == eye).sum())
            n += I
    return 100.0 * hits / n


def variance_budget(x, chunk=20):
    """Per (channel, sample) sums for the image-specific / total / ERP decomposition. x (I, R, C, T) float32."""
    I, R, C, T = x.shape
    mu = x.astype(np.float64).mean((0, 1))  # (C, T) image-independent mean response
    sig = np.zeros((C, T))
    tot = np.zeros((C, T))
    raw = np.zeros((C, T))
    for a in range(0, I, chunk):
        xb = x[a:a + chunk].astype(np.float64)
        raw += (xb ** 2).sum((0, 1))
        y = xb - mu
        sq = (y ** 2).sum(1)  # (i, C, T)
        tot += sq.sum(0)
        sig += ((y.sum(1) ** 2) - sq).sum(0)
    return {"sig": sig / (I * R * (R - 1)), "tot": tot / (I * R), "raw": raw / (I * R), "erp": mu ** 2}


def shares(b):
    s, t, r, e = (float(b[k].sum()) for k in ("sig", "tot", "raw", "erp"))
    return {"image_specific_share_pct": 100 * s / t, "snr": s / (t - s), "one_over_snr": (t - s) / s,
            "erp_share_pct": 100 * e / r}


def whitened_shares(W):
    I, R, _ = W.shape
    y = W - W.mean((0, 1))
    sq = (y ** 2).sum(2)
    t = sq.mean()
    s = float(((y.sum(1) ** 2).sum(1) - sq.sum(1)).mean() / (R * (R - 1)))
    e = float((W.mean((0, 1)) ** 2).sum())
    return {"image_specific_share_pct": 100 * s / t, "snr": s / (t - s), "one_over_snr": (t - s) / s,
            "erp_share_pct": 100 * e / float((W ** 2).sum(2).mean())}


def onset_peak(curve, k):
    curve = np.asarray(curve)
    p0 = CHANCE / 100
    se = 100 * np.sqrt(p0 * (1 - p0) / (200 * 80 / k))
    above = np.nonzero(curve > CHANCE + 3 * se)[0]
    pk = int(curve.argmax())
    late = curve[25:]  # bins starting at >= 500 ms
    return {"peak_bin": pk, "peak_ms_start": 20 * pk, "peak_ms_centre": 20 * pk + 10, "peak_top1": float(curve[pk]),
            "onset_bin": int(above[0]) if len(above) else None,
            "onset_ms_start": int(20 * above[0]) if len(above) else None, "threshold_top1": CHANCE + 3 * se,
            "late_over_peak_above_chance": float((late - CHANCE).mean() / (curve[pk] - CHANCE)),
            "late_over_peak_raw": float(late.mean() / curve[pk]), "late_mean_top1": float(late.mean())}


def run_user(sub):
    f = OUT_USER / f"{sub}.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    x = np.load(f"{COMPACT}/{sub}/eeg_test_f16.npy").astype(np.float32)  # (200, 80, 63, 250)
    I, R, C, Tn = x.shape
    out = {"subject": sub, "shape": [I, R, C, Tn]}

    # D1 variance budget (release space, full resolution and per 20-ms bin)
    vb = variance_budget(x)
    out["D1_release_full"] = shares(vb)
    nb = Tn // BIN
    out["D1_per_bin_image_specific_share_pct"] = [
        float(100 * vb["sig"][:, b * BIN:(b + 1) * BIN].sum() / vb["tot"][:, b * BIN:(b + 1) * BIN].sum())
        for b in range(nb)]
    out["D1_per_bin_erp_share_pct"] = [
        float(100 * vb["erp"][:, b * BIN:(b + 1) * BIN].sum() / vb["raw"][:, b * BIN:(b + 1) * BIN].sum())
        for b in range(nb)]
    xbin = x[..., :nb * BIN].reshape(I, R, C, nb, BIN).mean(-1)  # float32 (I, R, C, 50)
    out["D1_release_binned"] = shares(variance_budget(xbin))
    print(sub, "D1", out["D1_release_full"], f"{time.time() - t0:.0f}s", flush=True)

    # D2 ceiling (full window, binned, whitened)
    W = whiten(xbin.astype(np.float64))
    out["D1_whitened_binned"] = whitened_shares(W)
    out["D2_ceiling_k1_orig"] = top1_orig(W)
    out["D2_earlier"] = EARLIER[sub]
    out["D2_kcurve_split"] = {f"k{k}": top1_split(W, k, N_PERM, 20261214 + k) for k in KS}
    print(sub, "D2", out["D2_ceiling_k1_orig"], out["D2_kcurve_split"], f"{time.time() - t0:.0f}s", flush=True)
    del W

    # Channel groups, full window
    grp = {}
    for g, names in GROUPS.items():
        idx = [CH.index(c) for c in names]
        Wg = whiten(xbin[:, :, idx].astype(np.float64))
        grp[g] = {"n_ch": len(idx), "k1_orig": top1_orig(Wg), "k1_split": top1_split(Wg, 1, 1, 0),
                  "k10_split": top1_split(Wg, 10, N_PERM_BIN, 20261214 + 10)}
    out["groups_full_window"] = grp
    print(sub, "groups", {g: round(v["k1_orig"], 2) for g, v in grp.items()}, f"{time.time() - t0:.0f}s", flush=True)
    del xbin

    # D4/D5 time-resolved: one 20-ms bin (5 samples x 63 ch) at a time
    c1, c10 = [], []
    for b in range(nb):
        Wb = whiten(x[..., b * BIN:(b + 1) * BIN].astype(np.float64))
        c1.append(top1_split(Wb, 1, 1, 0))
        c10.append(top1_split(Wb, 10, N_PERM_BIN, 20261214 + 1000 + b))
    out["D4_bin_ms_start"] = [20 * b for b in range(nb)]
    out["D4_top1_k1"], out["D4_top1_k10"] = c1, c10
    out["D4_k1"], out["D4_k10"] = onset_peak(c1, 1), onset_peak(c10, 10)
    out["seconds"] = time.time() - t0
    print(sub, "D4", out["D4_k1"], f"{time.time() - t0:.0f}s", flush=True)
    save_json(out, f)
    return out


def msd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd_pop": float(v.std(ddof=0)), "min": float(v.min()), "max": float(v.max())}


def boot_rho(a, b, c, n=10000, seed=20261214):
    """Bootstrap over users: CI of Spearman(a, b), Spearman(a, c), and their difference."""
    rng = np.random.RandomState(seed)
    a, b, c = map(np.asarray, (a, b, c))
    r1, r2 = [], []
    for _ in range(n):
        i = rng.randint(0, len(a), len(a))
        if len(np.unique(i)) < 3:
            continue
        r1.append(spearmanr(a[i], b[i])[0])
        r2.append(spearmanr(a[i], c[i])[0])
    r1, r2 = np.array(r1), np.array(r2)
    ok = np.isfinite(r1) & np.isfinite(r2)
    r1, r2 = r1[ok], r2[ok]
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n_valid": int(ok.sum()), "ci_rho_k1": q(r1), "ci_rho_k80": q(r2), "ci_k80_minus_k1": q(r2 - r1),
            "p_k80_ge_k1": float((r2 >= r1).mean())}


def m4_from_jsons(sub):
    vals = {"k1": [], "k80": []}
    for tag in M4_RUN_TAGS:
        try:
            d = json.load(open(f"{AR}/loso-{tag}-{sub}.json"))
        except FileNotFoundError:
            continue
        vals["k1"].append(d["cal300"]["test_single_top1_descriptive"])
        vals["k80"].append(d["cal300"]["test_avg80_top1_descriptive"])
    return {k: (float(np.mean(v)) if v else None) for k, v in vals.items()} | {"n_runs": len(vals["k1"])}


def summarise(res):
    users = [r["subject"] for r in res]
    S = {"users": users, "conventions": "mean and population SD (ddof=0) over users; Top-1 in %; chance 0.5%"}
    S["D1"] = {sp: {m: msd([r[sp][m] for r in res]) for m in ("image_specific_share_pct", "one_over_snr",
                                                              "erp_share_pct")}
               for sp in ("D1_release_full", "D1_release_binned", "D1_whitened_binned")}
    S["D1"]["per_bin_image_specific_share_pct_mean"] = np.mean([r["D1_per_bin_image_specific_share_pct"]
                                                                for r in res], 0).tolist()
    S["D1"]["per_bin_erp_share_pct_mean"] = np.mean([r["D1_per_bin_erp_share_pct"] for r in res], 0).tolist()
    shr = [r["D1_release_full"]["image_specific_share_pct"] for r in res]
    S["D1"]["verdict"] = {"criterion": "release-space image-specific share < 1% in 10/10 users",
                          "n_below_1pct": int(sum(v < 1 for v in shr)), "n_users": len(res),
                          "pass": bool(len(res) == 10 and all(v < 1 for v in shr))}
    c = [r["D2_ceiling_k1_orig"] for r in res]
    diff = [r["D2_ceiling_k1_orig"] - EARLIER[r["subject"]] for r in res]
    S["D2"] = {"ceiling_k1_orig": msd(c), "diff_vs_earlier": msd(diff), "max_abs_diff": float(np.max(np.abs(diff))),
               "kcurve_split": {f"k{k}": msd([r["D2_kcurve_split"][f"k{k}"] for r in res]) for k in KS},
               "verdict": {"criterion": "|CPU - earlier| <= 1.5 pp in every user",
                           "n_within": int(sum(abs(d) <= 1.5 for d in diff)),
                           "pass": bool(len(res) == 10 and all(abs(d) <= 1.5 for d in diff))}}
    S["groups_full_window"] = {g: {m: msd([r["groups_full_window"][g][m] for r in res])
                                   for m in ("k1_orig", "k1_split", "k10_split")} for g in GROUPS}
    if len(res) == 10:
        k1 = [M4_TEST_K1_CAL[u] for u in users]
        k80 = [M4_TEST_K80_CAL[u] for u in users]
        rho1, p1 = spearmanr(c, k1)
        rho80, p80 = spearmanr(c, k80)
        js = {u: m4_from_jsons(u) for u in users}
        S["D3"] = {"source": "report/main.tex tab:peruser (M4 cal300, 3-run mean per user)",
                   "rho_k1": float(rho1), "p_k1": float(p1), "rho_k80": float(rho80), "p_k80": float(p80),
                   "pearson_k1": float(pearsonr(c, k1)[0]), "pearson_k80": float(pearsonr(c, k80)[0]),
                   "bootstrap": boot_rho(c, k1, k80),
                   "context_rho": {
                       "ceiling_vs_test_k1_zero": float(spearmanr(c, [M4_TEST_K1_ZERO[u] for u in users])[0]),
                       "ceiling_vs_test_k80_zero": float(spearmanr(c, [M4_TEST_K80_ZERO[u] for u in users])[0]),
                       "ceiling_vs_val_k1_cal300": float(spearmanr(c, [M4_VAL_K1_CAL[u] for u in users])[0]),
                       "earlier_ceiling_vs_test_k1_cal300": float(spearmanr([EARLIER[u] for u in users], k1)[0]),
                       "earlier_ceiling_vs_test_k80_cal300": float(spearmanr([EARLIER[u] for u in users], k80)[0])},
                   "m4_over_ceiling_k1": msd(np.array(k1) / np.array(c)),
                   "json_crosscheck": js,
                   "verdict": {"criterion": "rho_k1 >= 0.5 and rho_k80 < rho_k1",
                               "pass": bool(rho1 >= 0.5 and rho80 < rho1)}}
    for kk in ("k1", "k10"):
        curves = np.array([r[f"D4_top1_{kk}"] for r in res])
        mean_curve = curves.mean(0)
        S[f"D4_{kk}"] = {"mean_curve": mean_curve.tolist(), "sd_curve_pop": curves.std(0, ddof=0).tolist(),
                         "mean_curve_stats": onset_peak(mean_curve, int(kk[1:])),
                         "peak_ms_centre": msd([r[f"D4_{kk}"]["peak_ms_centre"] for r in res]),
                         "peak_top1": msd([r[f"D4_{kk}"]["peak_top1"] for r in res]),
                         "onset_ms_start": [r[f"D4_{kk}"]["onset_ms_start"] for r in res],
                         "late_over_peak_above_chance": msd([r[f"D4_{kk}"]["late_over_peak_above_chance"]
                                                             for r in res])}
    pk = [r["D4_k1"]["peak_ms_centre"] for r in res]
    S["D4_verdict"] = {"criterion": "k=1 per-bin peak centre in [80, 200] ms in 10/10 users",
                       "peak_ms_centre_per_user": pk, "n_in_range": int(sum(80 <= p <= 200 for p in pk)),
                       "pass": bool(len(res) == 10 and all(80 <= p <= 200 for p in pk))}
    late = S["D4_k1"]["mean_curve_stats"]["late_over_peak_above_chance"]
    S["D5_verdict"] = {"criterion": "user-mean k=1 curve: mean(Top-1 - chance) over bins >= 500 ms / (peak - chance)"
                                    " < 0.25", "ratio": late,
                       "n_users_below_025": int(sum(r["D4_k1"]["late_over_peak_above_chance"] < 0.25 for r in res)),
                       "ratio_raw_top1": S["D4_k1"]["mean_curve_stats"]["late_over_peak_raw"],
                       "ratio_k10": S["D4_k10"]["mean_curve_stats"]["late_over_peak_above_chance"],
                       "pass": bool(late < 0.25)}
    return S


def main():
    subs = sys.argv[1:] or USERS
    res = [run_user(s) for s in subs]
    if subs == USERS:
        save_json({"summary": summarise(res), "per_user": {r["subject"]: r for r in res}}, OUT)
        print(json.dumps({k: v for k, v in summarise(res).items() if "verdict" in k}, indent=1, default=float))


if __name__ == "__main__":
    main()
