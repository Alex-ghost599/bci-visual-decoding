"""Confirm an autoresearch recipe on the full leave-one-subject-out protocol (10 folds, 9 training users).

Runs ``bci.research.method`` from the checkout this script lives in. For a held-out user:
- trains on the other nine users' training concepts (same step budget as the loop);
- zero-label and one-minute calibration (300 labelled trials) exactly as in scripts/benchmark.py;
- reports validation single-trial Top-1/Top-5 (200 validation concepts x 10 image folds) and
  **descriptive** test numbers: single-trial (each of the first 20 viewings of the 200 test images,
  averaged) and the 80-viewing average, 200-way against the test images.

  CUDA_VISIBLE_DEVICES=0 python scripts/loso_confirm.py --heldout sub-03 --out <dir>/sub-03.json
"""

from __future__ import annotations

import argparse
import dataclasses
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

SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]
SPLIT_SEED, N_VAL, SEED = 20261205, 200, 20261208
N_UNLABELED, N_CALIB = 4000, 300


def chan_cov(x: torch.Tensor) -> torch.Tensor:
    """(B, C, T) trials -> (C, C) average time-demeaned channel covariance (float32)."""
    x = x.float()
    x = x - x.mean(2, keepdim=True)
    return torch.einsum("bct,bdt->cd", x, x) / (x.size(0) * x.size(2))


def _msqrt(C: torch.Tensor, power: float) -> torch.Tensor:
    w, V = torch.linalg.eigh(C.double())
    return (V * w.clamp_min(w.max() * 1e-6) ** power @ V.t()).float()


def align_user(held, steps, C_lab, train_images, device, shift=14, clip=8.0, gfp_lab=None, max_shift=30):
    """Label-free per-user alignment of a held-out user's EEG (all their trials, with statistics from 4000 of their
    training-image trials only): clip at `clip` SD per channel, shift `shift` samples earlier (zero-padded end),
    recolour the channel covariance onto C_lab. Returns a new SubjectData (float16, CPU)."""
    g = np.random.RandomState(SEED + 41)
    rows, reps = torch.from_numpy(g.choice(train_images, 4000)), torch.from_numpy(g.randint(0, held.train.shape[1], 4000))

    def apply(x, sd=None, M=None):  # (..., C, T) f16 CPU -> same
        out = torch.empty_like(x)
        flat, oflat = x.view(-1, *x.shape[-2:]), out.view(-1, *x.shape[-2:])
        for i in range(0, flat.size(0), 4096):
            b = flat[i : i + 4096].to(device).float()
            if "clip" in steps:
                b = torch.maximum(torch.minimum(b, clip * sd[:, None]), -clip * sd[:, None])
            if "shift" in steps:
                b = torch.cat([b[..., shift:], torch.zeros_like(b[..., :shift])], -1)
            if M is not None:
                b = torch.einsum("ij,bjt->bit", M, b)
            oflat[i : i + 4096] = b.half().cpu()
        return out

    sample = held.train[rows, reps].to(device).float()  # (4000, C, T)
    sd = sample.std(dim=(0, 2))
    if "xshift" in steps:  # per-user latency, label-free: align the user's evoked GFP to the lab users' (0..max_shift)
        steps = [("shift" if s_ == "xshift" else s_) for s_ in steps]
        gu = torch.maximum(torch.minimum(sample, clip * sd[:, None]), -clip * sd[:, None]).mean(0).std(0)
        L = gu.numel() - max_shift
        cc = [torch.corrcoef(torch.stack([gu[k : k + L], gfp_lab[:L]]))[0, 1].item() for k in range(max_shift + 1)]
        shift = int(np.argmax(cc))
    if "clip" in steps or "shift" in steps:  # statistics for the recolouring after clipping / shifting
        sample = apply(held.train[rows, reps], sd).to(device).float()
    M = _msqrt(C_lab, 0.5) @ _msqrt(chan_cov(sample), -0.5) if "recolour" in steps else None
    out = dataclasses.replace(held, train=apply(held.train, sd, M), test=apply(held.test, sd, M))
    out._shift = shift if "shift" in steps else 0
    return out


def topk(scores: torch.Tensor) -> tuple[float, float]:
    """Top-1/Top-5 with pessimistic ties (a tie with the target counts against it), so constant or degenerate
    scores land at or below chance instead of at 100%."""
    target = scores.diag()[:, None]
    rank = (scores >= target).sum(1) - 1
    return float((rank < 1).float().mean()), float((rank < 5).float().mean())


def controls(method, model, held, feats, train_images, val_concepts, unlabeled, calib, device) -> dict:
    """Course-brief controls; both should sit at chance (0.5 Top-1, 2.5 Top-5 for 200-way).
    shuffle: the real predictor, but queries are scored against a permuted gallery order (wrong pairing).
    label_shuffle (calibrated track): real EEG, but the calibration trials are paired with permuted images; should not
    beat the zero-label track (calibration gains must come from correct labels).
    no_eeg: every input from the new user (unlabelled pool, calibration trials, queries) replaced by Gaussian noise
    with the user's per-(channel, time) standard deviation; calibration labels kept. Tests whether priors on the
    image side (hubness correction, recentring, target means) alone produce above-chance retrieval."""
    data, reps = held.train, held.train.shape[1]
    sd = data[torch.from_numpy(train_images[:2000]), 0].float().std(0)
    g = torch.Generator().manual_seed(SEED + 5)
    noise = lambda shape: torch.randn(shape, generator=g) * sd
    test_gal = feats.test_img.to(device)
    perm = torch.randperm(200, generator=g)
    out = {}
    for track, c in (("zero", None), ("cal300", calib)):
        for name in ("shuffle", "no_eeg") + (("label_shuffle",) if c is not None else ()):
            if name == "no_eeg":
                u = noise(unlabeled.shape)
                cc = None if c is None else (noise(c[0].shape), c[1])
            elif name == "label_shuffle":  # real EEG, calibration trials paired with the wrong images
                u, cc = unlabeled, (c[0], c[1][torch.randperm(c[1].size(0), generator=g)])
            else:
                u, cc = unlabeled, c
            with torch.enable_grad():
                pred = method.adapt(model, u, cc, device)
            with torch.no_grad():
                v1 = []
                for j in range(10):
                    idx = torch.from_numpy(val_concepts * 10 + j)
                    q = noise((len(idx),) + tuple(sd.shape)) if name == "no_eeg" else data[idx, j % reps].float()
                    gal = feats.train_img[idx][perm] if name == "shuffle" else feats.train_img[idx]
                    v1.append(topk(pred.scores(q.to(device), gal.to(device))))
                q80 = noise((200,) + tuple(sd.shape)) if name == "no_eeg" else held.test.float().mean(1)
                a1, a5 = topk(pred.scores(q80.to(device), test_gal[perm] if name == "shuffle" else test_gal))
            out[f"{track}_{name}"] = {"val_single_top1": 100 * float(np.mean([v[0] for v in v1])),
                                      "val_single_top5": 100 * float(np.mean([v[1] for v in v1])),
                                      "test_avg80_top1": 100 * a1, "test_avg80_top5": 100 * a5}
            print("control", track, name, json.dumps({k: round(v, 2) for k, v in out[f"{track}_{name}"].items()}), flush=True)
    return out


NB_DIR = Path("/workspace/data/bci/things-eeg2-atm/neighbours")
LADDER_N = (50, 200, 1000, 4000)  # unlabelled trials of the new user
LADDER_M = (0, 30, 100, 300, 1000)  # labelled calibration trials
LADDER_K_VAL = (1, 2, 3, 4)  # query = average of k viewings (validation images have 4)
LADDER_K_TEST = (1, 2, 3, 5, 10, 20, 80)  # test images have 80 (descriptive); k <= 20 stays within one session


def ladder(method, model, held, feats, train_images, val_concepts, device) -> dict:
    """Top-1 over the grid. Unlabelled and calibration pools are nested (the first n / m of one draw), so curves are
    paired; calibration images are training concepts only, disjoint from validation concepts by construction."""
    data, reps = held.train, held.train.shape[1]
    rng = np.random.RandomState(SEED + 7)
    pick = rng.choice(train_images, size=max(LADDER_N), replace=True)
    pool = data[torch.from_numpy(pick), torch.from_numpy(rng.randint(0, reps, max(LADDER_N)))].float()
    cal_img = rng.choice(train_images, size=max(LADDER_M), replace=False)
    cal_x = data[torch.from_numpy(cal_img), torch.from_numpy(rng.randint(0, reps, max(LADDER_M)))].float()
    cal_f = feats.train_img[torch.from_numpy(cal_img)]
    test_gal = feats.test_img.to(device)
    krng = torch.Generator().manual_seed(SEED + 8)
    out = {}
    for n in LADDER_N:
        for m in LADDER_M:
            with torch.enable_grad():
                pred = method.adapt(model, pool[:n], None if m == 0 else (cal_x[:m], cal_f[:m]), device)
            row = {}
            with torch.no_grad():
                for k in LADDER_K_VAL:
                    acc = []
                    for j in range(10):
                        idx = torch.from_numpy(val_concepts * 10 + j)
                        q = data[idx][:, torch.randperm(reps, generator=krng)[:k]].float().mean(1)
                        acc.append(topk(pred.scores(q.to(device), feats.train_img[idx].to(device)))[0])
                    row[f"val_k{k}"] = 100 * float(np.mean(acc))
                R_test = held.test.shape[1]
                for k in LADDER_K_TEST:
                    if k > R_test and k != 80:
                        continue
                    acc = []
                    for r in range(0, max(R_test - k, 0) + 1, k):  # disjoint full blocks of k stored viewings (k = 80: all)
                        q = held.test[:, r : r + k].float().mean(1)
                        acc.append(topk(pred.scores(q.to(device), test_gal))[0])
                    row[f"test_k{k}"] = 100 * float(np.mean(acc))
            out[f"n{n}_m{m}"] = row
            print("ladder", n, m, json.dumps({a: round(b, 2) for a, b in row.items()}), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--controls", action="store_true",
                    help="also report a pairing-shuffle and a no-EEG control for the trained model (evaluation-level)")
    ap.add_argument("--shuffle-train", action="store_true",
                    help="control: train on consistently mismatched EEG-image pairs (evaluation unchanged)")
    ap.add_argument("--train-users", type=int, default=0,
                    help="data-scaling study: train on a random subset of U of the 9 training users (0 = all)")
    ap.add_argument("--image-frac", type=float, default=1.0,
                    help="data-scaling study: train on a random fraction of the training images (same subset for every user)")
    ap.add_argument("--neighbours", action="store_true",
                    help="proposal B: give the method the stream neighbours of every training trial, and correct the held-out "
                         "user's training-image trials with method.neighbour_correct (test trials: no mapping, uncorrected)")
    ap.add_argument("--neighbours-shuffled", action="store_true",
                    help="control for --neighbours: every trial gets another trial's neighbours (same subject)")
    ap.add_argument("--extra-root", default=None,
                    help="proposal C: extra training users in the compact layout (e.g. 49 THINGS-EEG1 users, one viewing of "
                         "each EEG2 training image), passed as ctx.extra['users']; training images only")
    ap.add_argument("--heldout-root", default=None,
                    help="cross-dataset test (e.g. Alljoined, consumer headset): held-out users come from this compact root; "
                         "--heldout may be a comma-separated list, all evaluated with one model trained on all 10 EEG2 users "
                         "restricted to the held-out data's channels")
    ap.add_argument("--align", default="none",
                    help="with --heldout-root: comma-separated label-free alignments of each held-out user's EEG, each "
                         "evaluated (zero/cal300) with the same model: none, clip (8 SD), shift (56 ms earlier: the "
                         "Alljoined latency), recolour (x -> C_lab^1/2 C_user^-1/2 x: channel covariance of 4000 of the "
                         "user's unlabelled training-image trials mapped onto the lab users' average), and '+' combinations; "
                         "the first entry also gets the ladder/dump")
    ap.add_argument("--train-seed", type=int, default=0,
                    help="offset added to the training seed (model initialisation, batches, augmentation); evaluation "
                         "draws (unlabelled/calibration pools, controls) are unchanged. Replicates must set it.")
    ap.add_argument("--save-model", default=None,
                    help="save the trained model to DIR/<heldout>.pt via method.save_model (weights + per-model statistics)")
    ap.add_argument("--load-model", default=None,
                    help="skip training: load DIR/<heldout>.pt via method.load_model (only with the same method code)")
    ap.add_argument("--dump-emb", default=None,
                    help="save the held-out user's per-head embeddings (method.dump_embeddings) to DIR/<user>.npz, for "
                         "offline per-user adaptation studies (no pickles)")
    ap.add_argument("--ladder", action="store_true",
                    help="also evaluate the realism ladder: unlabelled n x labelled m x query repetitions k")
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists():
        print("done already"); return 0
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    root = Path(os.environ.get("BCI_COMPACT_ROOT", "/workspace/data/bci/things-eeg2-atm/compact"))
    device = torch.device("cuda")
    torch.manual_seed(SEED); np.random.seed(SEED)
    feats = load_features(root)
    train_concepts, val_concepts = concept_split(SPLIT_SEED, N_VAL)
    train_images = images_of(train_concepts)
    heldouts = args.heldout.split(",")
    ch_idx = None
    if args.heldout_root:  # other dataset: train on every EEG2 user, on the channels the held-out headset has
        train_subj = list(SUBJECTS)
        ho_ch = json.loads((Path(args.heldout_root) / heldouts[0] / "meta.json").read_text())["ch_names"]
        eeg2_ch = json.loads((root / SUBJECTS[0] / "meta.json").read_text())["training"]["ch_names"]
        ch_idx = torch.tensor([eeg2_ch.index(c) for c in ho_ch])
    else:
        assert len(heldouts) == 1, "several held-out users only with --heldout-root"
        train_subj = [s for s in SUBJECTS if s != args.heldout]
    eval_images = train_images  # the held-out user's unlabelled / calibration pools always draw from all training images
    sub_rng = np.random.RandomState(SEED + 11 + int(heldouts[0][-2:]))  # a different subset in every fold
    if args.train_users:
        train_subj = sorted(sub_rng.choice(train_subj, args.train_users, replace=False).tolist())
    if args.image_frac < 1.0:
        train_images = np.sort(sub_rng.choice(train_images, int(round(args.image_frac * len(train_images))), replace=False))
    rows = train_images
    if args.shuffle_train:  # same permutation for every user: a consistent but wrong EEG-image pairing
        rows = train_images[np.random.RandomState(SEED + 99).permutation(len(train_images))]
    eeg = {s: load_subject(root, s).train[torch.from_numpy(rows)] for s in train_subj}
    if ch_idx is not None:
        eeg = {s: x[:, :, ch_idx].contiguous() for s, x in eeg.items()}
    ctx = method.TrainContext(subjects=train_subj, eeg=eeg, images=train_images, img_feat=feats.train_img,
                              txt_feat=feats.train_txt, steps=args.steps, device=device,
                              seed=SEED + args.train_seed)
    if args.extra_root:
        users = {}
        for d in sorted(Path(args.extra_root).glob("sub-*")):
            if (d / "meta.json").exists():
                arr = np.load(d / "eeg_training_f16.npy", mmap_mode="r")
                users[f"x-{d.name}"] = torch.from_numpy(np.ascontiguousarray(arr[train_images]))
        print(f"extra users: {len(users)} from {args.extra_root}", flush=True)
        ctx.extra = {**(ctx.extra or {}), "users": users}
    use_nb = args.neighbours or args.neighbours_shuffled
    if use_nb:
        def nb_table(s):
            nb = np.load(NB_DIR / f"{s}.npz")["train"]  # (16540 images, 4 reps, lags) global image ids, -1 unknown
            if args.neighbours_shuffled:  # another (image, rep)'s neighbours: same statistics, no relation to the stream
                flat = nb.reshape(-1, nb.shape[2])
                nb = flat[np.random.RandomState(SEED + 21 + int(s[-2:])).permutation(len(flat))].reshape(nb.shape)
            return nb
        ctx.extra = {**(ctx.extra or {}), "neighbours": {s: nb_table(s) for s in train_subj}}
    t0 = time.time()
    model_file = f"{heldouts[0] if not args.heldout_root else 'all-' + Path(args.heldout_root).parent.name}.pt"
    if args.load_model:
        model = method.load_model(Path(args.load_model) / model_file, device)
    else:
        model = method.train(ctx)
    t_train = time.time() - t0
    if args.save_model:
        Path(args.save_model).mkdir(parents=True, exist_ok=True)
        tmp = Path(args.save_model) / (model_file + ".tmp")
        method.save_model(model, tmp)
        os.replace(tmp, Path(args.save_model) / model_file)
    C_lab = gfp_lab = None
    if "xshift" in args.align:  # lab users' global field power of the mean evoked response (for per-user latency)
        g = np.random.RandomState(SEED + 32)
        erps = [x_[torch.from_numpy(g.randint(0, x_.shape[0], 4000)), torch.from_numpy(g.randint(0, x_.shape[1], 4000))]
                .to(device).float().mean(0) for x_ in eeg.values()]
        gfp_lab = torch.stack([e.std(0) for e in erps]).mean(0)
    if "recolour" in args.align:  # lab users' average single-trial channel covariance (time-demeaned), training rows
        g = np.random.RandomState(SEED + 31)
        covs = []
        for s_, x_ in eeg.items():
            xi = x_[torch.from_numpy(g.randint(0, x_.shape[0], 2000)), torch.from_numpy(g.randint(0, x_.shape[1], 2000))]
            covs.append(chan_cov(xi.to(device)))
        C_lab = torch.stack(covs).mean(0)
    del eeg

    train_images = eval_images

    def evaluate(name, align="none", extras=True):
        held = load_subject(Path(args.heldout_root) if args.heldout_root else root, name)
        if align != "none":
            held = align_user(held, align.split("+"), C_lab, eval_images, device, gfp_lab=gfp_lab)
            print(name, align, "shift", getattr(held, "_shift", None), flush=True)
        if use_nb:  # explain away the known stream neighbours of the held-out user's training-image trials
            held = dataclasses.replace(held, train=method.neighbour_correct(model, held.train, nb_table(name), device))
        data, reps = held.train, held.train.shape[1]
        rng = np.random.RandomState(SEED + 1)
        pick = rng.choice(train_images, size=N_UNLABELED, replace=True)
        unlabeled = data[torch.from_numpy(pick), torch.from_numpy(rng.randint(0, reps, N_UNLABELED))].float()
        cal_img = rng.choice(train_images, size=N_CALIB, replace=False)
        calib = (data[torch.from_numpy(cal_img), torch.from_numpy(rng.randint(0, reps, N_CALIB))].float(),
                 feats.train_img[torch.from_numpy(cal_img)])
        res = {"heldout": name, "train_s": round(t_train), "steps": args.steps, "train_seed": SEED + args.train_seed,
               "neighbours": ("shuffled" if args.neighbours_shuffled else "real") if use_nb else None,
               "extra_users": len((ctx.extra or {}).get("users", {})),
               "train_users": train_subj, "n_train_images": int(len(ctx.images))}
        model.heldout_name = name  # for methods with per-user resources trained on the other users (e.g. posterior nets)
        model.heldout_other_dataset = bool(args.heldout_root)  # then such resources come from all training users
        test_gal = feats.test_img.to(device)
        tracks = [("zero", None, method.adapt), ("cal300", calib, method.adapt)]
        for vname, fn in getattr(method, "ADAPT_VARIANTS", {}).items():  # paired comparisons on the same model
            tracks.append((f"cal300_{vname}", calib, fn))
        for track, c, fn in tracks:
            with torch.enable_grad():
                pred = fn(model, unlabeled, c, device)
            with torch.no_grad():
                v1, v5 = [], []
                for j in range(10):
                    idx = torch.from_numpy(val_concepts * 10 + j)
                    a, b = topk(pred.scores(data[idx, j % reps].float().to(device), feats.train_img[idx].to(device)))
                    v1.append(a); v5.append(b)
                s1, s5 = [], []
                for r in range(20):
                    a, b = topk(pred.scores(held.test[:, r].float().to(device), test_gal))
                    s1.append(a); s5.append(b)
                a1, a5 = topk(pred.scores(held.test.float().mean(1).to(device), test_gal))
            res[track] = {"val_single_top1": 100 * np.mean(v1), "val_single_top5": 100 * np.mean(v5),
                          "test_single_top1_descriptive": 100 * np.mean(s1),
                          "test_single_top5_descriptive": 100 * np.mean(s5),
                          "test_avg80_top1_descriptive": 100 * a1, "test_avg80_top5_descriptive": 100 * a5}
            print(name, track, json.dumps({k: round(v, 2) for k, v in res[track].items()}), flush=True)
        if args.dump_emb and extras:
            arrs = method.dump_embeddings(model, held, device)
            d = Path(args.dump_emb); d.mkdir(parents=True, exist_ok=True)
            tmp = d / f"{name}.tmp.npz"
            np.savez(tmp, **arrs)
            os.replace(tmp, d / f"{name}.npz")
        if args.controls and extras:
            res["controls"] = controls(method, model, held, feats, train_images, val_concepts, unlabeled, calib, device)
        if args.ladder and extras:
            res["ladder"] = ladder(method, model, held, feats, train_images, val_concepts, device)
        return res

    if args.heldout_root:
        res = {"heldout_root": args.heldout_root, "train_s": round(t_train), "train_users": train_subj,
               "align": args.align.split(","), "users": {}}
        aligns = args.align.split(",")
        for h in heldouts:
            res["users"][h] = evaluate(h, aligns[0])
            res["users"][h]["align"] = {}
            for a in aligns[1:]:
                r_ = evaluate(h, a, extras=False)
                res["users"][h]["align"][a] = {t: v for t, v in r_.items() if t == "zero" or t.startswith("cal300")}
    else:
        res = evaluate(heldouts[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
