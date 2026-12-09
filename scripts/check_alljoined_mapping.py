"""Check the Alljoined -> THINGS-EEG2 training-image mapping with an encoding model.

Ridge from CLIP image features to a user's viewing-averaged responses (32 ch x 25 time bins, 0-0.5 s),
fitted on 80% of images and scored on the rest (mean correlation over held-out images). The assumed
mapping should beat the same fit with images shuffled within each concept (tests the within-concept
order) and with images shuffled globally.
    PYTHONPATH=src python3 scripts/check_alljoined_mapping.py --sub sub-01
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from bci.adapt.data import load_features


def score(X, Y, train, test, lam=1e3):
    Xt, Yt = X[train], Y[train]
    mx, my = Xt.mean(0), Yt.mean(0)
    A = (Xt - mx).T @ (Xt - mx) + lam * torch.eye(X.size(1), device=X.device)
    B = torch.linalg.solve(A, (Xt - mx).T @ (Yt - my))
    P = (X[test] - mx) @ B
    T = Y[test] - my
    P, T = P - P.mean(1, keepdim=True), T - T.mean(1, keepdim=True)
    return float(((P * T).sum(1) / (P.norm(dim=1) * T.norm(dim=1) + 1e-8)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="sub-01")
    ap.add_argument("--compact", default="/workspace/data/bci/alljoined/compact")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(os.environ.get("BCI_COMPACT_ROOT", "/workspace/data/bci/things-eeg2-atm/compact"))
    X = load_features(root).train_img.float().to(dev)  # (16540, 1024)
    eeg = np.load(f"{args.compact}/{args.sub}/eeg_training_f16.npy", mmap_mode="r")
    Y = torch.from_numpy(np.asarray(eeg[:, :, :, :125], dtype=np.float32)).mean(1)  # avg views, 0-0.5 s
    Y = Y.view(len(Y), Y.size(1), 25, 5).mean(3).flatten(1).to(dev)  # 20 ms bins
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(X))
    train, test = torch.from_numpy(perm[: int(0.8 * len(X))]), torch.from_numpy(perm[int(0.8 * len(X)):])
    within = (np.arange(len(X)) // 10) * 10 + (np.arange(len(X)) % 10 + 1) % 10  # shift within concept
    res = {"assumed": score(X, Y, train, test),
           "within-concept shifted": score(X[torch.from_numpy(within)], Y, train, test),
           "global shuffle": score(X[torch.from_numpy(rng.permutation(len(X)))], Y, train, test)}
    for k, v in res.items():
        print(f"{args.sub} {k:24s} r = {v:.4f}")


if __name__ == "__main__":
    main()
