"""Stream neighbours for the compact THINGS-EEG2 release (proposal B: explaining away the previous/next images).

For every subject, image and stored training repetition, the ids of the images shown at stream offsets LAGS in the
same RSVP sequence (-1 = unknown: catch target, outside the sequence, or a repetition we cannot map).

Mapping from stored repetitions to showings (verified on sub-01 by correlating the release epochs with our own
raw-derived epochs, 400/400 images, scripts/overlap_diagnostic.py companion check): for images shown exactly 4
times, stored repetition r is the perm[r]-th showing in (session, onset) order, perm = (3, 0, 2, 1). Images shown 5-6
times (about 4%) have no fixed rule and are marked unknown. The order comes from the BIDS events (NEMAR nm000232);
sequences are numbered within blocks, so a stream position is (session, run, block, sequence, img_in_sequence).
Checked against sub-01's raw-derived stream order: 100% agreement at every lag.

Each subject is checked: the previous image (lag -1) must predict that subject's release epochs better
than a shuffled neighbour assignment at 200-400 ms (cross-validated ridge); a wrong mapping gives no difference.

  python scripts/build_neighbours.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BIDS = Path("/workspace/data/bci/things-eeg2-raw/bids")
COMPACT = Path("/workspace/data/bci/things-eeg2-atm/compact")
OUT = Path("/workspace/data/bci/things-eeg2-atm/neighbours")
LAGS = (-2, -1, 1, 2, 3, 4)
PERM = (3, 0, 2, 1)
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]


def build(sub: str) -> np.ndarray:
    showings = defaultdict(list)  # image -> [(session, run, onset, seq_key, pos)]
    stream = {}  # (seq_key, pos) -> image id or -1 for a catch target
    for ses in range(1, 5):
        d = BIDS / sub / f"ses-{ses:02d}" / "eeg"
        for f in sorted(d.glob(f"{sub}_ses-{ses:02d}_task-train_run-*_events.tsv")):
            run = int(f.name.split("run-")[1][:2])
            with open(f) as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    if row["trial_type"] not in ("image", "target"):
                        continue
                    key = (ses, run, int(row["block"]), int(row["sequence"]))  # sequences are numbered within blocks
                    pos = int(row["img_in_sequence"])
                    if row["trial_type"] == "image":
                        img = int(row["tot_img_number"]) - 1
                        stream[key + (pos,)] = img
                        showings[img].append((ses, run, float(row["onset"]), key, pos))
                    else:
                        stream[key + (pos,)] = -1
    nb = np.full((16540, 4, len(LAGS)), -1, np.int32)
    for img, occ in showings.items():
        if len(occ) != 4:
            continue
        occ.sort(key=lambda o: (o[0], o[1], o[2]))  # BIDS onsets restart in every run
        for r in range(4):
            *_, key, pos = occ[PERM[r]]
            for j, L in enumerate(LAGS):
                nb[img, r, j] = stream.get(key + (pos + L,), -1)
    return nb


def check(sub: str, nb: np.ndarray, feats: torch.Tensor, dev) -> dict:
    """Out-of-sample R^2 at 200-400 ms (% of variance) from the features of: the trial's own image (positive control),
    the mapped previous image (lag -1), and a shuffled previous image (negative control). All training trials."""
    X = np.load(COMPACT / sub / "eeg_training_f16.npy", mmap_mode="r")
    Y = torch.from_numpy(np.ascontiguousarray(X[:, :, :, 50:100])).float().to(dev)  # (16540, 4, 63, 50), 200-400 ms (the release array starts at 0 s)
    Y = Y.view(16540, 4, 63, 10, 5).mean(4).flatten(2)  # 20 ms bins
    j = LAGS.index(-1)
    prev = torch.from_numpy(nb[:, :, j].astype(np.int64)).to(dev)
    ok = prev >= 0
    Yk = Y[ok]
    Yk = Yk - Yk.mean(0)
    own = torch.arange(16540, device=dev)[:, None].expand(16540, 4)[ok]
    pv = prev[ok]
    g = torch.Generator(device="cpu").manual_seed(0)
    shuf = pv[torch.randperm(len(pv), generator=g).to(dev)]
    fold = (own % 5)  # folds by the trial's own image
    out = {}
    for name, ids in (("own", own), ("prev", pv), ("prev_shuffled", shuf)):
        A = feats[ids]
        A = A - A.mean(0)
        sse = 0.0
        for f in range(5):
            tr, te = fold != f, fold == f
            W = torch.linalg.solve(A[tr].t() @ A[tr] + 10.0 * tr.sum() * torch.eye(A.size(1), device=dev), A[tr].t() @ Yk[tr])
            sse += float(((Yk[te] - A[te] @ W) ** 2).sum())
        out[name] = 100 * (1 - sse / float((Yk ** 2).sum()))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = torch.load(COMPACT / "ViT-H-14_features_train.pt", map_location="cpu", weights_only=True)["img_features"].float()
    f = f - f.mean(0)
    _, _, V = torch.pca_lowrank(f, q=64, center=False)
    feats = ((f @ V) / (f @ V).std(0)).to(dev)
    report = {}
    for sub in SUBJECTS:
        nb = build(sub)
        known = float((nb >= 0).mean())
        chk = check(sub, nb, feats, dev)
        report[sub] = {"known": known, "r2_200_400ms": chk}
        print(f"{sub}: known {100 * known:.1f}%  R^2 200-400 ms: own {chk['own']:.3f}%  prev {chk['prev']:.3f}%  prev shuffled {chk['prev_shuffled']:.3f}%", flush=True)
        tmp = OUT / f"{sub}.tmp.npz"
        np.savez(tmp, train=nb, lags=np.array(LAGS))
        tmp.rename(OUT / f"{sub}.npz")
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
