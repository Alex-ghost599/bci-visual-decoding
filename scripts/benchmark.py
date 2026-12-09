"""Autoresearch harness: new-user, single-trial EEG->image retrieval (THINGS-EEG2).

READ-ONLY during the autoresearch loop; edits need a separate ``harness:`` commit.

Protocol (deployment-realistic headline):
- Training data: sub-01..07, training concepts only (labels + image features).
- Dev users: sub-08..10, never seen in training. For each dev user the method may use
  * ``unlabeled``: 4,000 single trials of training concepts, **no stimulus ids** (zero-label);
  * ``calib``: 300 labelled single trials (~1 minute of 5 Hz RSVP) of training concepts
    with their image features (one-minute calibration).
- Queries: single viewings of the 200 validation concepts (10 image folds x 200, one
  viewing each), 200-way retrieval against those images' features. Never available to
  the method before scoring.
- Optional ``--extra-root``: additional training users (e.g. 50 THINGS-EEG1 users, one viewing
  of each EEG2 training image), training concepts only; a separate track, not the default metric.
- Training budget: a fixed number of optimiser steps (fair under shared GPUs).
- metric = mean over dev users of 0.5 * (Top-1 zero-label + Top-1 one-minute calibration), in %.
- Test images and sub-08..10's validation-concept trials are never seen by the method;
  the full 10-fold LOSO + test set is reserved for confirming final results.

Consumer-headset track (``--dataset alljoined``): the same protocol on Alljoined-1.6M (32-channel Emotiv,
the same THINGS-EEG2 images and image features): training users sub-01..17, dev users sub-18..20.

Usage: CUDA_VISIBLE_DEVICES=1 python scripts/benchmark.py [--steps 9000] [--out results.json] [--dataset eeg2]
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

from bci.adapt.data import concept_split, images_of, load_features, load_subject
from bci.research import method

TRAIN = [f"sub-{i:02d}" for i in range(1, 8)]
DEV = ["sub-08", "sub-09", "sub-10"]
DATASETS = {  # name -> (data root env/default, training users, dev users)
    "eeg2": ("/workspace/data/bci/things-eeg2-atm/compact", TRAIN, DEV),
    "alljoined": ("/workspace/data/bci/alljoined/compact", [f"sub-{i:02d}" for i in range(1, 18)],
                  ["sub-18", "sub-19", "sub-20"]),
}
SPLIT_SEED, N_VAL, SEED = 20261205, 200, 20261208
N_UNLABELED, N_CALIB = 4000, 300


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=int(os.environ.get("TRAIN_STEPS", 9000)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--extra-root", default=None,
                    help="extra training users in the compact layout (e.g. THINGS-EEG1 aligned to EEG2 images); "
                         "training concepts only, dev users and queries unchanged")
    ap.add_argument("--dataset", default="eeg2", choices=sorted(DATASETS))
    ap.add_argument("--save-model", default=None, help="torch.save the trained model here")
    ap.add_argument("--load-model", default=None,
                    help="skip training and load this model; only valid when train() is unchanged")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    feat_root = Path(os.environ.get("BCI_COMPACT_ROOT", "/workspace/data/bci/things-eeg2-atm/compact"))
    data_default, train_users, dev_users = DATASETS[args.dataset]
    root = feat_root if args.dataset == "eeg2" else Path(data_default)
    device = torch.device("cuda")
    torch.manual_seed(SEED); np.random.seed(SEED)

    feats = load_features(feat_root)
    train_concepts, val_concepts = concept_split(SPLIT_SEED, N_VAL)
    train_images = images_of(train_concepts)
    t0 = time.time()
    train_data = {s: load_subject(root, s).train[torch.from_numpy(train_images)] for s in train_users}
    extra = {}
    if args.extra_root:
        for d in sorted(Path(args.extra_root).glob("sub-*")):
            if (d / "meta.json").exists():
                arr = np.load(d / "eeg_training_f16.npy", mmap_mode="r")
                extra[f"x-{d.name}"] = torch.from_numpy(np.ascontiguousarray(arr[train_images]))
        print(f"extra users: {len(extra)} from {args.extra_root}", flush=True)
    ctx = method.TrainContext(
        subjects=train_users, eeg=train_data, images=train_images, img_feat=feats.train_img,
        txt_feat=feats.train_txt, steps=args.steps, device=device,
        seed=SEED + int(os.environ.get("AR_TRAIN_SEED_OFFSET", 0)),  # offset only for noise estimates
        **({"extra": extra} if extra else {}))
    t_load = time.time() - t0
    t0 = time.time()
    if args.load_model:
        model = torch.load(args.load_model, map_location=device, weights_only=False)
    else:
        model = method.train(ctx)
    if args.save_model:
        torch.save(model, args.save_model)
    t_train = time.time() - t0

    rng = np.random.RandomState(SEED + 1)
    out = {"per_user": {}}
    for s in dev_users:
        data = load_subject(root, s).train
        reps = data.shape[1]
        pick = rng.choice(train_images, size=N_UNLABELED, replace=True)
        unlabeled = data[torch.from_numpy(pick), torch.from_numpy(rng.randint(0, reps, N_UNLABELED))].float()
        cal_img = rng.choice(train_images, size=N_CALIB, replace=False)
        calib_x = data[torch.from_numpy(cal_img), torch.from_numpy(rng.randint(0, reps, N_CALIB))].float()
        calib_f = feats.train_img[torch.from_numpy(cal_img)]
        res = {}
        for track, calib in (("zero", None), ("cal300", (calib_x, calib_f))):
            with torch.enable_grad():
                pred = method.adapt(model, unlabeled, calib, device)
            hits, hits5, rr = [], [], []
            with torch.no_grad():
                for j in range(10):
                    idx = torch.from_numpy(val_concepts * 10 + j)
                    q = data[idx, j % reps].float()
                    scores = pred.scores(q.to(device), feats.train_img[idx].to(device))
                    hits.append((scores.argmax(1).cpu() == torch.arange(len(idx))).float().mean().item())
                    rank = (scores > scores.diagonal()[:, None]).sum(1).cpu().float()  # 0 = correct first
                    hits5.append((rank < 5).float().mean().item())
                    rr.append((1.0 / (rank + 1)).mean().item())
            res[track] = 100 * float(np.mean(hits))
            res[track + "_top5"] = 100 * float(np.mean(hits5))
            res[track + "_mrr"] = 100 * float(np.mean(rr))
        out["per_user"][s] = res
        print(f"{s}: zero {res['zero']:.2f}  cal300 {res['cal300']:.2f}", flush=True)
    zero = float(np.mean([r["zero"] for r in out["per_user"].values()]))
    cal = float(np.mean([r["cal300"] for r in out["per_user"].values()]))
    secondary = {k: float(np.mean([r[k] for r in out["per_user"].values()])) for k in ("zero_top5", "cal300_top5", "zero_mrr", "cal300_mrr")}
    out.update(zero=zero, cal300=cal, metric=0.5 * (zero + cal), **secondary, train_s=round(t_train), load_s=round(t_load))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"zero_label_top1: {zero:.3f}")
    print(f"cal300_top1: {cal:.3f}")
    print(f"train_seconds: {t_train:.0f}")
    print(f"metric: {out['metric']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
