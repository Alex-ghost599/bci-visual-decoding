"""Export one subject in the layout of the published preprocessed release.

The course training code (``bci.train``, ``bci.evaluate_repetitions``) reads
``<root>/Preprocessed_data_250Hz/sub-XX/preprocessed_eeg_{training,test}.npy``
(pickled dicts: ``preprocessed_eeg_data`` (images, reps, 63, 250), ``times``,
``ch_names``) and the CLIP feature files in ``<root>``. This writes such a root
from either our processed raw variants or the ATM release store, so the same
recipe can be trained on each:

``release``          the ATM release (compact float16 store)
``offline``          our reproduction of the release preprocessing
``causal``           causal filters, one global scale fitted on training trials
``causal_whitened``  causal filters, plus Ledoit-Wolf whitening fitted on the
                     training partition only (no test data, no per-session fit)

Repetitions are the first 4 (training) / 80 (test) in time order. Arrays are
stored as float16; the loader casts them to float32.

Usage::

    python -m bci.raw.export_release_format --kind causal_whitened --subject sub-01 \
        --processed PROCESSED --release-compact COMPACT --out ROOT
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

N_TRAIN, N_TEST = 16540, 200
REPS = {0: 4, 1: 80}
TIMES = (np.arange(250) / 250.0).astype(np.float32)  # 0 to 0.996 s


def _arrays_from_processed(processed: Path, variant: str, sub: str) -> tuple[dict, list[str]]:
    d = processed / variant / sub
    x = np.load(d / "epochs_f16.npy", mmap_mode="r")
    t = np.load(d / "trials.npz")
    names = json.loads((d / "meta.json").read_text())["ch_names"]
    out = {}
    for part, n_img in ((0, N_TRAIN), (1, N_TEST)):
        reps = REPS[part]
        sel = np.flatnonzero((t["partition"] == part) & (t["repetition"] < reps))
        arr = np.zeros((n_img, reps, x.shape[1], 250), np.float32)
        filled = np.zeros((n_img, reps), bool)
        for start in range(0, sel.size, 8192):
            idx = sel[start:start + 8192]
            arr[t["image"][idx], t["repetition"][idx]] = x[idx][..., 50:].astype(np.float32)
            filled[t["image"][idx], t["repetition"][idx]] = True
        if not filled.all():
            raise RuntimeError(f"{sub} partition {part}: {(~filled).sum()} missing (image, rep) cells")
        out[part] = arr
    return out, names


def _whitener(train: np.ndarray, n_fit: int = 4000, seed: int = 0) -> np.ndarray:
    from sklearn.covariance import ledoit_wolf

    flat = train.reshape(-1, train.shape[-2], train.shape[-1])
    idx = np.sort(np.random.RandomState(seed).choice(len(flat), size=min(n_fit, len(flat)), replace=False))
    sigma = np.mean([ledoit_wolf(flat[i].T.astype(np.float64))[0] for i in idx], axis=0)
    w, v = np.linalg.eigh(sigma)
    return ((v / np.sqrt(np.maximum(w, 1e-12 * w.max()))) @ v.T).astype(np.float32)


def _save_record(path: Path, data: np.ndarray, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"preprocessed_eeg_data": data.astype(np.float16), "times": TIMES, "ch_names": names}
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, np.array(rec, dtype=object), allow_pickle=True)
    os.replace(tmp, path)


def export(kind: str, sub: str, processed: Path, release_compact: Path, out: Path) -> None:
    eeg_dir = out / "Preprocessed_data_250Hz" / sub
    if (eeg_dir / "done.json").exists():
        print(f"{kind} {sub}: exists")
        return
    if kind == "release":
        c = release_compact / sub
        arrays = {0: np.load(c / "eeg_training_f16.npy").astype(np.float32),
                  1: np.load(c / "eeg_test_f16.npy").astype(np.float32)}
        names = json.loads((c / "meta.json").read_text())["test"]["ch_names"]
        info = {"source": "ATM release"}
    else:
        variant = "offline" if kind == "offline" else "causal"
        arrays, names = _arrays_from_processed(processed, variant, sub)
        info = {"source": f"processed/{variant}"}
        if kind == "causal":
            scale = float(arrays[0].std())
            arrays = {k: v / scale for k, v in arrays.items()}
            info["global_scale_uv"] = scale
        elif kind == "causal_whitened":
            w = _whitener(arrays[0])
            arrays = {k: np.einsum("ij,nrjt->nrit", w, v) for k, v in arrays.items()}
            info["whitening"] = "Ledoit-Wolf, averaged over 4000 training epochs; training partition only"
        elif kind != "offline":
            raise ValueError(kind)
    _save_record(eeg_dir / "preprocessed_eeg_training.npy", arrays[0], names)
    _save_record(eeg_dir / "preprocessed_eeg_test.npy", arrays[1], names)
    for f in ("ViT-H-14_features_train.pt", "ViT-H-14_features_test.pt"):
        link = out / f
        if not link.exists():
            link.symlink_to(release_compact / f)
    (eeg_dir / "done.json").write_text(json.dumps({"kind": kind, **info,
                                                   "train_std": float(arrays[0].std()),
                                                   "test_std": float(arrays[1].std())}))
    print(f"{kind} {sub}: written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["release", "offline", "causal", "causal_whitened"])
    ap.add_argument("--subject", required=True)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--release-compact", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    export(a.kind, a.subject, a.processed, a.release_compact, a.out)


if __name__ == "__main__":
    main()
