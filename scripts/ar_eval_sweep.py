"""Evaluation-only sweep of ``method.EVAL`` settings on a saved model (paired, no training noise).

  CUDA_VISIBLE_DEVICES=1 python scripts/ar_eval_sweep.py --model <model.pt> --grid '{"csls_k":[5,10,20]}'
Reuses the benchmark's dev users, unlabelled/calibration sampling and queries.
"""
import argparse, itertools, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import benchmark as B
from bci.adapt.data import concept_split, images_of, load_features, load_subject
from bci.research import method

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--grid", default="{}")
ap.add_argument("--n-calib", default=None, help="comma list: calibration-set sizes (a calibration curve)")
args = ap.parse_args()
root = Path(os.environ.get("BCI_COMPACT_ROOT", "/workspace/data/bci/things-eeg2-atm/compact"))
device = torch.device("cuda")
feats = load_features(root)
train_concepts, val_concepts = concept_split(B.SPLIT_SEED, B.N_VAL)
train_images = images_of(train_concepts)
model = torch.load(args.model, map_location=device, weights_only=False)
rng = np.random.RandomState(B.SEED + 1)
users = []
sizes = [int(n) for n in args.n_calib.split(",")] if args.n_calib else [B.N_CALIB]
for s in B.DEV:  # identical sampling order to benchmark.py (for the default calibration size)
    data = load_subject(root, s).train
    reps = data.shape[1]
    pick = rng.choice(train_images, size=B.N_UNLABELED, replace=True)
    unl = data[torch.from_numpy(pick), torch.from_numpy(rng.randint(0, reps, B.N_UNLABELED))].float()
    cal_img = rng.choice(train_images, size=max(sizes), replace=False)  # nested calibration sets
    cal_rep = rng.randint(0, reps, max(sizes))
    cx = data[torch.from_numpy(cal_img), torch.from_numpy(cal_rep)].float()
    users.append((data, reps, unl, (cx, feats.train_img[torch.from_numpy(cal_img)])))
grid = json.loads(args.grid)
keys = list(grid)
if not hasattr(method, "EVAL"):
    method.EVAL = {}  # methods without tunable per-user settings
base = dict(method.EVAL)
for combo in itertools.product(*[grid[k] for k in keys]):
    method.EVAL.update(base); method.EVAL.update(dict(zip(keys, combo)))
    res = {"zero": [], **{f"cal{n}": [] for n in sizes}}
    for data, reps, unl, calib in users:
        for track, c in [("zero", None)] + [(f"cal{n}", (calib[0][:n], calib[1][:n])) for n in sizes]:
            with torch.enable_grad():
                pred = method.adapt(model, unl, c, device)
            hits = []
            with torch.no_grad():
                for j in range(10):
                    idx = torch.from_numpy(val_concepts * 10 + j)
                    sc = pred.scores(data[idx, j % reps].float().to(device), feats.train_img[idx].to(device))
                    hits.append((sc.argmax(1).cpu() == torch.arange(len(idx))).float().mean().item())
            res[track].append(100 * np.mean(hits))
    out = {k: round(float(np.mean(v)), 3) for k, v in res.items()}
    print(json.dumps({**dict(zip(keys, combo)), **out}), flush=True)
