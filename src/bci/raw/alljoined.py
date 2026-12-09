"""Convert Alljoined-1.6M (preprocessed release) to the compact layout used by the harness.

Input: ``scripts/fetch_alljoined.sh`` output, ``<root>/preprocessed_eeg/sub-XX/``:
    preprocessed_eeg_{training,test}_flat.npy   despite the name, bare pickles (protocol 5) of a dict
        {preprocessed_eeg_data: float64 (trials, 32, 250), configs, ch_names, times}; already epoched at
        250 Hz and noise-normalised (MVNN) by the authors
    experiment_metadata_categories.parquet      one row per presented stimulus; the data rows are the
        rows of one partition with ``dropped == False``, in file order
Images are THINGS-EEG2's (``repr_eeg2``): ``category_num * 10 + category_img_num`` indexes the sorted
EEG2 training set; concept names are checked against the EEG2 listing for every image.

The pickles are read with a restricted unpickler that resolves only numpy's array-rebuilding
functions, so a tampered file cannot run code.

Output: ``<out>/sub-XX/``
    eeg_training_f16.npy   (16540, 4, 32, 250) float16, first 4 viewings of each training image (images with
                           fewer kept viewings repeat them; true counts in n_views.npy)
    eeg_test_f16.npy       (200, R, 32, 250) float16, test images in category order, R = min viewings
    meta.json              channel names, counts, std; written last (marks the subject done)

    python -m bci.raw.alljoined --root /workspace/data/bci/alljoined/raw \
        --eeg2-images /workspace/data/bci/things-eeg1/eeg2_images_set_listing.txt \
        --out /workspace/data/bci/alljoined/compact --workers 3
"""

from __future__ import annotations

import argparse
import io
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bci.raw.preprocess import _atomic_json, _atomic_save, _mvnn
from bci.raw.things_eeg1 import eeg2_training_names

N_REPS_TRAIN = 4
_ALLOWED = {
    ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing global {module}.{name}")
        if name == "_frombuffer":  # numpy 1.x has no numpy._core
            from numpy.core import numeric
            return numeric._frombuffer
        if name == "_reconstruct":
            from numpy.core import multiarray
            return multiarray._reconstruct
        return getattr(np, name)


def load_restricted(path: Path | io.BufferedIOBase) -> dict:
    if isinstance(path, (str, Path)):
        with open(path, "rb") as f:
            return _NumpyOnlyUnpickler(f).load()
    return _NumpyOnlyUnpickler(path).load()


def image_index(meta, names: list[str]) -> np.ndarray:
    """EEG2 training-image row for each metadata row; checks the concept name of every image."""
    idx = meta["category_num"].to_numpy() * 10 + meta["category_img_num"].to_numpy()
    concept = np.array([n.rsplit("_", 1)[0] for n in names])  # e.g. aardvark_01b.jpg -> aardvark
    want = meta["category_name"].astype(str).to_numpy()
    bad = concept[idx] != want
    if bad.any():
        raise RuntimeError(f"{int(bad.sum())} images whose concept does not match the EEG2 listing")
    return idx


def process_subject(root: str, sub: str, names: list[str], out: str) -> str:
    import pandas as pd

    src, out_dir = Path(root) / "preprocessed_eeg" / sub, Path(out) / sub
    if (out_dir / "meta.json").exists():
        return f"{sub} done"
    meta = pd.read_parquet(src / "experiment_metadata_categories.parquet")
    meta = meta[~meta["dropped"].astype(bool)]
    out_dir.mkdir(parents=True, exist_ok=True)
    info, w = {"whitening": "release MVNN"}, None
    for part, fname in (("stim_train", "training"), ("stim_test", "test")):
        d = load_restricted(src / f"preprocessed_eeg_{fname}_flat.npy")
        x = d["preprocessed_eeg_data"]
        m = meta[meta["partition"] == part]
        if len(m) != len(x):
            raise RuntimeError(f"{sub} {part}: {len(x)} trials vs {len(m)} metadata rows")
        if part == "stim_train" and np.median(x[:2000].std(axis=(1, 2))) < 1e-3:
            # some release files (sub-08) are in volts without MVNN: whiten them like the others,
            # fitted on training trials only
            w = _mvnn(x * 1e6, np.random.RandomState(0))
            info["whitening"] = "ours (release file in volts without MVNN)"
        if w is not None:
            x = np.einsum("ij,njt->nit", w, x * 1e6)
        if part == "stim_train":
            idx = image_index(m, names)
            if len(set(idx.tolist())) != len(names):
                raise RuntimeError(f"{sub}: {len(set(idx.tolist()))} unique training images")
            store = np.zeros((len(names), N_REPS_TRAIN) + x.shape[1:], dtype=np.float16)
            seen = np.zeros(len(names), dtype=int)
            for i, k in enumerate(idx):  # first N viewings in presentation order
                if seen[k] < N_REPS_TRAIN:
                    store[k, seen[k]] = x[i]
                seen[k] += 1
            if seen.min() < 1:
                raise RuntimeError(f"{sub}: an image has no viewing")
            for k in np.flatnonzero(seen < N_REPS_TRAIN):  # a few trials were rejected by the authors:
                for j in range(seen[k], N_REPS_TRAIN):     # repeat kept viewings, true counts in n_views.npy
                    store[k, j] = store[k, j % seen[k]]
            _atomic_save(out_dir / "eeg_training_f16.npy", store)
            _atomic_save(out_dir / "n_views.npy", np.minimum(seen, N_REPS_TRAIN).astype(np.int8))
            info.update(n_train_trials=int(len(x)), n_images_short=int((seen < N_REPS_TRAIN).sum()),
                        std=float(store[:500].astype(np.float32).std()))
        else:
            cats = m["category_num"].to_numpy()
            order = np.unique(cats)
            reps = min(int((cats == c).sum()) for c in order)
            store = np.stack([x[np.flatnonzero(cats == c)[:reps]] for c in order]).astype(np.float16)
            _atomic_save(out_dir / "eeg_test_f16.npy", store)
            info.update(n_test_trials=int(len(x)), test_reps=reps, test_categories=[int(c) for c in order])
        ch, times, cfg = list(d["ch_names"]), np.asarray(d["times"]).tolist(), d.get("configs", {})
        del d, x
    _atomic_json(out_dir / "meta.json", {"subject": sub, "source": "Alljoined-1.6M preprocessed_eeg",
                                         "ch_names": ch, "sfreq": 250, "times": [times[0], times[-1]],
                                         "configs": {k: str(v) for k, v in cfg.items()}, **info})
    return f"{sub} ok std={info['std']:.3f} test_reps={info['test_reps']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--eeg2-images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    names = eeg2_training_names(Path(args.eeg2_images))
    subs = args.subjects.split(",") if args.subjects else [f"sub-{i:02d}" for i in range(1, 21)]
    ready = [s for s in subs if all((Path(args.root) / "preprocessed_eeg" / s / f).exists() for f in
             ("preprocessed_eeg_training_flat.npy", "preprocessed_eeg_test_flat.npy",
              "experiment_metadata_categories.parquet"))]
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {s: ex.submit(process_subject, args.root, s, names, args.out) for s in ready}
        for s, f in futs.items():
            try:
                print(f.result(), flush=True)
            except Exception as e:  # report and continue with the other subjects
                print(f"{s} FAILED: {e}", flush=True)
    print(f"{len(ready)} of {len(subs)} subjects had complete downloads", flush=True)


if __name__ == "__main__":
    main()
