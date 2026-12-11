"""Diagnostic for proposal B: how much of a single trial's EEG do the neighbouring images in the RSVP stream explain?

THINGS-EEG2 shows a new image every 200 ms, while each epoch spans 0-1 s after onset, so a "single trial" also
contains image-specific responses to the previous and next images. A system that displays the images knows them.
We fit cross-validated linear encoding models (ridge) from image features at stream lags L (L = 0 is the trial's
own image, L = +1 the next image, onset 200 ms later, ...) to the epoch, after removing each lag's image-independent
response (the mean ERP, absorbed by per-lag presence indicators). Out-of-sample R^2 per lag tells how much
image-specific variance each neighbour contributes relative to the trial's own image.

  python scripts/overlap_diagnostic.py --subject sub-01 [--variant offline]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

RAW = Path("/workspace/data/bci/things-eeg2-raw/processed")
FEATS = Path("/workspace/data/bci/things-eeg2-atm/compact")
LAGS = (-2, -1, 0, 1, 2, 3, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="sub-01")
    ap.add_argument("--variant", default="offline")
    ap.add_argument("--pcs", type=int, default=64, help="image-feature dimensions (PCA of CLIP ViT-H)")
    ap.add_argument("--lam", type=float, default=None, help="ridge penalty (default: chosen on the first fold)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = RAW / args.variant / args.subject
    tr = np.load(root / "trials.npz")
    keep = tr["partition"] == 0  # training images only (16540, each shown 4 times)
    X = np.load(root / "epochs_f16.npy", mmap_mode="r")
    idx = np.flatnonzero(keep)
    # epoch window 0-1 s (samples 50:300 at 250 Hz), 20 ms bins -> (n, 63, 50)
    Y = torch.from_numpy(np.ascontiguousarray(X[idx][:, :, 50:300])).float().view(len(idx), 63, 50, 5).mean(3)
    Y = Y.flatten(1).to(dev)
    img = tr["image"][idx]
    seq_key = (tr["session"][idx].astype(np.int64) * 10 + tr["partition"][idx]) * 100000 + tr["sequence"][idx]
    pos = tr["position"][idx]
    lookup = {(k, p): i for k, p, i in zip(seq_key, pos, img)}

    feat = torch.load(FEATS / "ViT-H-14_features_train.pt", map_location="cpu", weights_only=True)["img_features"].float()
    feat = feat - feat.mean(0)
    _, _, V = torch.pca_lowrank(feat, q=args.pcs, center=False)
    F = feat @ V
    F = (F / F.std(0)).to(dev)  # (16540, pcs)

    blocks, names = [], []
    for L in LAGS:
        nb = np.array([lookup.get((k, p + L), -1) for k, p in zip(seq_key, pos)])
        present = torch.from_numpy(nb >= 0).float().to(dev)[:, None]
        fl = F[torch.from_numpy(np.maximum(nb, 0)).to(dev)] * present
        blocks.append((L, fl, present))
    # image-independent part: presence indicators per lag (+ intercept); regressed out of Y and of the features
    Z = torch.cat([torch.ones(len(idx), 1, device=dev)] + [b[2] for b in blocks if b[0] != 0], 1)
    ZtZ_inv = torch.linalg.inv(Z.t() @ Z + 1e-6 * torch.eye(Z.size(1), device=dev))  # lag 0 is always present (= intercept)

    def resid(A):
        return A - Z @ (ZtZ_inv @ (Z.t() @ A))
    Yr = resid(Y)
    Xs = {L: resid(fl) for L, fl, _ in blocks}

    # folds by image, so a test trial's own image never appears in training (unseen-image encoding)
    rng = np.random.RandomState(0)
    fold_of_img = rng.randint(0, 5, 16540)
    fold = torch.from_numpy(fold_of_img[img]).to(dev)

    def cv_r2(lags, lam):
        Xm = torch.cat([Xs[L] for L in lags], 1)
        sse = torch.zeros(Yr.size(1), device=dev)
        for f in range(5):
            te, trn = fold == f, fold != f
            A, B = Xm[trn], Yr[trn]
            W = torch.linalg.solve(A.t() @ A + lam * len(A) * torch.eye(A.size(1), device=dev), A.t() @ B)
            sse += ((Yr[te] - Xm[te] @ W) ** 2).sum(0)
        tot = (Yr ** 2).sum(0)
        return float(1 - sse.sum() / tot.sum()), (1 - sse / tot).view(63, 50).mean(0).cpu().numpy()

    lam = args.lam
    if lam is None:  # choose on the trial's own image
        lam = max((0.1, 1.0, 10.0, 100.0, 1000.0), key=lambda l: cv_r2((0,), l)[0])
    res = {"subject": args.subject, "variant": args.variant, "n_trials": int(len(idx)), "lam": lam}
    res["image_independent_share"] = 1 - float((Yr ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
    for L in LAGS:
        r2, curve = cv_r2((L,), lam)
        res[f"lag{L:+d}"] = {"r2": r2, "r2_by_time_20ms": [round(float(c), 5) for c in curve]}
        print(f"lag {L:+d} ({200 * L:+d} ms onset): out-of-sample R^2 {100 * r2:.3f}%", flush=True)
    r_own, _ = cv_r2((0,), lam)
    r_nb, _ = cv_r2(tuple(L for L in LAGS if L != 0), lam)
    r_all, _ = cv_r2(LAGS, lam)
    res.update(own=r_own, neighbours=r_nb, all=r_all)
    print(f"own image {100 * r_own:.3f}%  neighbours {100 * r_nb:.3f}%  all {100 * r_all:.3f}%  (lam {lam})")
    print(f"image-independent (mean-ERP per lag) share of variance: {100 * res['image_independent_share']:.2f}%")
    out = Path(args.out or f"/workspace/data/bci/realism/overlap_{args.subject}_{args.variant}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
