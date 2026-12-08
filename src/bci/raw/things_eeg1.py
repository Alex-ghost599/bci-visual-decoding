"""THINGS-EEG1 (OpenNeuro ds003825; Grootswagers et al. 2022) -> compact store aligned to THINGS-EEG2.

Every THINGS-EEG2 training image (16,540) was also shown, once, to each of the 50 THINGS-EEG1
participants (10 Hz RSVP, 50 ms on). This converts the preprocessed continuous EEGLAB derivatives
(250 Hz, 64 channels) into the THINGS-EEG2 compact layout so the existing image features apply:

    <out>/sub-XX/eeg_training_f16.npy   (16540, 1, 63, 250) float16, rows = EEG2 training-image index
    <out>/sub-XX/meta.json

Steps (matching our ``offline`` variant of THINGS-EEG2): re-reference to Fz (THINGS-EEG2's data lack
Fz, consistent with an Fz reference) and drop it, reorder to THINGS-EEG2's 63 release channels,
zero-phase IIR band-pass 0.1-100 Hz + 50 Hz notch, epochs -0.2..0.996 s around stimulus onsets with
pre-stimulus baseline, keep 0..1 s (250 samples), per-participant Ledoit-Wolf MVNN. Images of
THINGS-EEG2 test concepts never appear (they are not in the training-image set).

  /workspace/envs/bci-local/bin/python -m bci.raw.things_eeg1 --root <ds003825> --eeg2-images <list> --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bci.raw.preprocess import RELEASE_CHANNELS, _atomic_json, _atomic_save, _mvnn

ONSET = "E  1"


def eeg2_training_names(listing: Path) -> list[str]:
    """Sorted THINGS-EEG2 training-image file names (index = feature row)."""
    lines = [l.strip() for l in listing.read_text().splitlines() if "training_images/" in l and l.strip().endswith(".jpg")]
    return [l.split("/")[-1] for l in sorted(lines)]


def process_subject(root: str, sub: str, names: list[str], out: str) -> str:
    import mne

    out_dir = Path(out) / sub
    if (out_dir / "meta.json").exists():
        return f"{sub} done"
    raw = mne.io.read_raw_eeglab(Path(root) / "derivatives" / "eeglab" / f"{sub}_task-rsvp_continuous.set",
                                 preload=True, verbose="error")
    raw.set_eeg_reference(["Fz"], verbose="error")
    raw.drop_channels(["Fz"])
    lut = {c.lower(): c for c in raw.ch_names}
    raw.reorder_channels([lut[c.lower()] for c in RELEASE_CHANNELS])
    iir = dict(order=2, ftype="butter", output="sos")
    raw.filter(0.1, 100.0, method="iir", iir_params=iir, phase="zero", verbose="error")
    raw.notch_filter(50.0, method="iir", phase="zero", verbose="error")
    events, ids = mne.events_from_annotations(raw, event_id={ONSET: 1}, verbose="error")
    rows = list(csv.DictReader(open(Path(root) / sub / "eeg" / f"{sub}_task-rsvp_events.tsv"), delimiter="\t"))
    if len(events) != len(rows):
        raise RuntimeError(f"{sub}: {len(events)} onsets vs {len(rows)} event rows")
    for r in rows:  # some participants' tables (e.g. sub-06) only have the stimulus path
        r.setdefault("stimname", r["stim"].replace("\\", "/").split("/")[-1])
    index = {n: i for i, n in enumerate(names)}
    keep = np.array([r["stimname"] in index for r in rows])
    ep = mne.Epochs(raw, events[keep], tmin=-0.2, tmax=0.996, baseline=(None, 0), preload=True,
                    reject=None, verbose="error")
    if len(ep) != keep.sum():
        raise RuntimeError(f"{sub}: dropped epochs")
    x = ep.get_data(copy=False)[:, :, 50:300] * 1e6  # 0..1 s, uV
    rng = np.random.RandomState(0)
    w = _mvnn(x, rng)
    x = np.einsum("ij,njt->nit", w, x).astype(np.float32)
    rows_k = [r for r, k in zip(rows, keep) if k]
    order = np.array([index[r["stimname"]] for r in rows_k])
    if len(set(order.tolist())) != len(names):
        raise RuntimeError(f"{sub}: {len(set(order.tolist()))} unique images, expected {len(names)}")
    store = np.empty((len(names), 1, x.shape[1], x.shape[2]), dtype=np.float16)
    store[order, 0] = x
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_save(out_dir / "eeg_training_f16.npy", store)
    _atomic_json(out_dir / "meta.json", {"subject": sub, "source": "ds003825 derivatives/eeglab",
                                         "n_trials": int(len(order)), "ch_names": list(RELEASE_CHANNELS),
                                         "reference": "Fz", "sfreq": 250, "window_s": [0.0, 1.0],
                                         "std": float(x.std())})
    return f"{sub} ok std={x.std():.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--eeg2-images", required=True, help="text listing of the THINGS-EEG2 images_set archive")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    names = eeg2_training_names(Path(args.eeg2_images))
    assert len(names) == 16540, len(names)
    subs = args.subjects.split(",") if args.subjects else [f"sub-{i:02d}" for i in range(1, 51)]
    ready = [s for s in subs if (Path(args.root) / "derivatives" / "eeglab" / f"{s}_task-rsvp_continuous.fdt").exists()
             and (Path(args.root) / s / "eeg" / f"{s}_task-rsvp_events.tsv").exists()]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {s: pool.submit(process_subject, args.root, s, names, args.out) for s in ready}
        for s, fut in futures.items():
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # report and continue with the other participants
                print(f"{s} FAILED: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
