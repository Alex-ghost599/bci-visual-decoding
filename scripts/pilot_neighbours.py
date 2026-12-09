"""P5 pilot: how much do overlapping responses to neighbouring images limit single-trial decoding?

Within-subject, sub-01 raw THINGS-EEG2 (causal MNE variant, whitening fitted on training-concept
trials only). Linear models only:
- decoder: ridge from a trial (63 ch x 25 bins, 0-1 s) to its CLIP image embedding;
- neighbour encoder: ridge from [current, previous, next] image embeddings to the trial; the
  previous/next part is the overlap estimate.
Conditions (val: the benchmark's 200 held-out concepts, 200-way single-trial Top-1, 10 galleries):
    raw        decoder on raw trials
    oracle     subtract the overlap predicted from the TRUE neighbour images (ceiling; not deployable)
    decoded    subtract the overlap predicted from the DECODED neighbour embeddings (two-pass; deployable)
The test set is not touched.
    PYTHONPATH=src python3 scripts/pilot_neighbours.py --out /workspace/data/bci/autoresearch/pilot_neighbours.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bci.adapt.data import concept_split, images_of, load_features
from bci.raw.preprocess import _mvnn

SPLIT_SEED, N_VAL = 20261205, 200


def ridge(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    B = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(X.size(1), device=X.device), Xc.T @ (Y - my))
    return lambda Z: (Z - mx) @ B + my


def top1(pred, img, rows_by_gallery, feats):
    hits = []
    for j, rows in rows_by_gallery.items():
        gal_imgs = np.unique(img[rows])
        g = F.normalize(feats[torch.from_numpy(gal_imgs)], dim=1)
        lut = {k: i for i, k in enumerate(gal_imgs)}
        s = F.normalize(pred[torch.from_numpy(rows)], dim=1) @ g.T
        truth = torch.tensor([lut[k] for k in img[rows]], device=s.device)
        hits.append((s.argmax(1) == truth).float().mean().item())
    return 100 * float(np.mean(hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/workspace/data/bci/things-eeg2-raw/processed/causal/sub-01")
    ap.add_argument("--feats", default="/workspace/data/bci/things-eeg2-atm/compact")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    t = np.load(f"{args.proc}/trials.npz")
    keep = t["partition"] == 0  # training partition only
    ep = np.load(f"{args.proc}/epochs_f16.npy", mmap_mode="r")
    img, ses, seq, pos = (t[k][keep] for k in ("image", "session", "sequence", "position"))
    x = np.asarray(ep[np.flatnonzero(keep)][:, :, 50:300], dtype=np.float32)  # 0-1 s
    feats = load_features(Path(args.feats)).train_img.float().to(dev)

    train_c, val_c = concept_split(SPLIT_SEED, N_VAL)
    is_val = np.isin(img // 10, val_c)
    rng = np.random.RandomState(0)
    w = _mvnn(x[np.flatnonzero(~is_val)[rng.choice((~is_val).sum(), 2000, replace=False)]], rng)
    X = torch.from_numpy(np.einsum("ij,njt->nit", w.astype(np.float32), x)).to(dev)
    X = X.view(len(X), 63, 25, 10).mean(3).flatten(1)  # 40 ms bins
    X = (X - X[torch.from_numpy(~is_val)].mean(0)) / X[torch.from_numpy(~is_val)].std(0)

    # neighbours: same session/sequence, position -1 / +1 (catch slots and sequence ends -> none)
    key = {(a, b, c): i for i, (a, b, c) in enumerate(zip(ses.tolist(), seq.tolist(), pos.tolist()))}
    prev = np.array([key.get((a, b, c - 1), -1) for a, b, c in zip(ses, seq, pos)])
    nxt = np.array([key.get((a, b, c + 1), -1) for a, b, c in zip(ses, seq, pos)])
    Fi = feats[torch.from_numpy(img)]

    def nb(f, idx):  # neighbour features, zeros where there is no neighbour trial
        out = torch.zeros_like(f)
        ok = torch.from_numpy(idx >= 0)
        out[ok] = f[torch.from_numpy(idx[idx >= 0])]
        return out

    tr = torch.from_numpy(~is_val)
    val_rows = {j: np.flatnonzero(is_val & (img % 10 == j)) for j in range(10)}
    res = {}
    lam_d, lam_e = 3e4, 3e3
    dec = ridge(X[tr], Fi[tr], lam_d)
    res["raw"] = top1(dec(X), img, val_rows, feats)

    def cleaned(fp, fn):
        enc = ridge(torch.cat([Fi, fp, fn], 1)[tr], X[tr], lam_e)  # joint encoder
        z = torch.zeros_like(Fi)
        overlap = enc(torch.cat([z, fp, fn], 1)) - enc(torch.cat([z, z, z], 1))
        return X - overlap, enc

    Xo, enc = cleaned(nb(Fi, prev), nb(Fi, nxt))
    res["oracle"] = top1(ridge(Xo[tr], Fi[tr], lam_d)(Xo), img, val_rows, feats)
    D = dec(X)  # first pass: decoded embeddings of every trial
    Xd, _ = cleaned(nb(D, prev), nb(D, nxt))
    res["decoded"] = top1(ridge(Xd[tr], Fi[tr], lam_d)(Xd), img, val_rows, feats)

    # encoding diagnostics on val trials: variance explained by current vs neighbours
    def r2(P, T):
        return float(1 - ((T - P) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())
    v = torch.from_numpy(is_val)
    z = torch.zeros_like(Fi)
    full = enc(torch.cat([Fi, nb(Fi, prev), nb(Fi, nxt)], 1))
    cur = enc(torch.cat([Fi, z, z], 1))
    res["encoding_r2_val"] = {"current+neighbours": r2(full[v], X[v]), "current only": r2(cur[v], X[v])}
    res["n_trials"], res["has_prev"], res["has_next"] = int(len(X)), float((prev >= 0).mean()), float((nxt >= 0).mean())
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
