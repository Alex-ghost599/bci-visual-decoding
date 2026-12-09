"""Fit the trial-count law from the volume diagnostics (baseline recipe 51f8048, dev metric).

acc = a + b * log2(trials) + c * log2(users), trials in user-worths (16,540 images x 4 viewings).
Points: S-k* (k users, all data), baseline_s0/s1 (7 users), V-* (fixed volume), G-k*-f*o*-s* (grid).
Intervals: bootstrap over runs (2,000 resamples). Prints a table and the fit.
    python3 scripts/fit_volume_law.py [--out docs/experiments/volume_law.json]
"""
import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

AR = Path("/workspace/data/bci/autoresearch")
FIXED = {"S-k1": (1, 1), "S-k2": (2, 2), "S-k4": (4, 4), "baseline_s0": (7, 7), "baseline_s1": (7, 7),
         "V-eq-k2": (2, 1), "V-eq-k4": (4, 1), "V-eq-k7": (7, 1), "V-eq-k7-s1": (7, 1),
         "V-img-k7": (7, 1), "V-k1-frac7": (1, Fraction(1, 7))}


def points():
    pts = []
    for f in sorted(AR.glob("*.json")):
        tag = f.stem
        m = re.fullmatch(r"G-k(\d+)-f(\d+)o(\d+)-s(\d+)", tag)
        if m:
            k, a, b = int(m[1]), int(m[2]), int(m[3])
            users, vol = k, k * Fraction(a, b)
        elif tag in FIXED:
            users, vol = FIXED[tag]
        else:
            continue
        d = json.loads(f.read_text())
        pts.append(dict(tag=tag, users=users, volume=float(vol), metric=d["metric"], zero=d["zero"], cal300=d["cal300"]))
    return pts


def fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pts = points()
    for p in sorted(pts, key=lambda p: (p["users"], p["volume"])):
        print(f"{p['tag']:16s} users={p['users']:2d} volume={p['volume']:6.3f}  metric={p['metric']:.2f}")
    v = np.log2([p["volume"] for p in pts])
    u = np.log2([p["users"] for p in pts])
    y = np.array([p["metric"] for p in pts])
    X = np.stack([np.ones_like(v), v, u], 1)
    coef = fit(X, y)
    rng = np.random.RandomState(0)
    boots = np.array([fit(X[i], y[i]) for i in (rng.randint(0, len(y), len(y)) for _ in range(2000))])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    resid = y - X @ coef
    # curvature check: add a quadratic term in log2(volume)
    Xq = np.concatenate([X, v[:, None] ** 2], 1)
    cq = fit(Xq, y)
    res = {"n_runs": len(y), "intercept": coef[0], "per_doubling_trials": coef[1], "per_doubling_users": coef[2],
           "ci95_trials": [lo[1], hi[1]], "ci95_users": [lo[2], hi[2]], "rmse": float(np.sqrt((resid ** 2).mean())),
           "quadratic_term": cq[3], "points": pts}
    print(f"\nacc = {coef[0]:.2f} + {coef[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}] * log2(trials) "
          f"+ {coef[2]:.2f} [{lo[2]:.2f}, {hi[2]:.2f}] * log2(users)   (n={len(y)}, rmse {res['rmse']:.2f})")
    print(f"quadratic term in log2(trials): {cq[3]:+.3f} (positive = accelerating)")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
