"""Shared helpers for the data-nature analyses (scripts/data_nature/*.py).

- Concept split identical to scripts/loso_confirm.py (SPLIT_SEED 20261205, 200 val concepts).
- Session map: for each training image and stored repetition r, the session (1-4) it was recorded in, from the BIDS
  events (same rule as scripts/build_neighbours.py: for images shown exactly 4 times, stored rep r is showing
  PERM[r] in (session, run, onset) order; others are 0 = unknown). Day 1 = sessions 1-2, day 2 = sessions 3-4.
- Embeddings: /workspace/data/bci/emb/STACKk/sub-XX.npz (out-of-sample: each user's from the fold that held it out).
Outputs of analyses go to OUT_ROOT (/workspace/data/bci/data_nature).
"""
from __future__ import annotations

import collections
import glob
import json
import os
from pathlib import Path

import numpy as np

SPLIT_SEED, N_VAL, EVAL_SEED = 20261205, 200, 20261208
N_TRAIN_CONCEPTS, IMAGES_PER_CONCEPT = 1654, 10
BIDS = "/workspace/data/bci/things-eeg2-raw/bids"
EMB = "/workspace/data/bci/emb/STACKk"
NETS = "/workspace/data/bci/emb/STACKk-nets"
COMPACT = "/workspace/data/bci/things-eeg2-atm/compact"
AR = "/workspace/data/bci/autoresearch"
OUT_ROOT = Path("/workspace/data/bci/data_nature")
PERM = (3, 0, 2, 1)
USERS = [f"sub-{i:02d}" for i in range(1, 11)]


def concept_split():
    p = np.random.RandomState(SPLIT_SEED).permutation(N_TRAIN_CONCEPTS)
    return np.sort(p[N_VAL:]), np.sort(p[:N_VAL])  # train concepts, val concepts


def images_of(concepts):
    return (np.asarray(concepts)[:, None] * IMAGES_PER_CONCEPT + np.arange(IMAGES_PER_CONCEPT)[None]).reshape(-1)


def session_map(sub: str) -> np.ndarray:
    """(16540, 4) int8: session 1-4 of each stored training repetition; 0 = unknown. Cached under OUT_ROOT/sesmap."""
    cache = OUT_ROOT / "sesmap" / f"{sub}.npy"
    if cache.exists():
        return np.load(cache)
    import pandas as pd
    occ = collections.defaultdict(list)
    for ses in range(1, 5):
        for f in sorted(glob.glob(f"{BIDS}/{sub}/ses-{ses:02d}/eeg/*task-train_run-*_events.tsv")):
            run = int(f.split("run-")[1][:2])
            d = pd.read_csv(f, sep="\t", usecols=["onset", "trial_type", "tot_img_number"])
            d = d[d.trial_type == "image"]
            for img, on in zip(d.tot_img_number.astype(int) - 1, d.onset):
                occ[img].append((ses, run, on))
    S = np.zeros((16540, 4), np.int8)
    for img, o in occ.items():
        if len(o) != 4 or img >= 16540:
            continue
        o.sort()
        for r in range(4):
            S[img, r] = o[PERM[r]][0]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, S)
    os.replace(tmp, cache)
    return S


def day_of(S: np.ndarray) -> np.ndarray:
    """Day (1/2) per (image, rep) from a session map; 0 = unknown."""
    return np.where(S == 0, 0, np.where(S <= 2, 1, 2)).astype(np.int8)


def normalize(x, axis=-1):
    return x / np.linalg.norm(x, axis=axis, keepdims=True)


def load_emb(sub: str) -> dict:
    z = np.load(f"{EMB}/{sub}.npz")
    return {k: (z[k].astype(np.float32) if z[k].dtype != np.dtype("<U15") else z[k]) for k in z.files}


def save_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)
