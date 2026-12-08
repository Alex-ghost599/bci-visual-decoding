"""Preprocess the raw THINGS-EEG2 recordings with MNE into per-subject trial stores.

Input: the authors' raw release (OSF crxs4), one ``raw_eeg_{training,test}.npy`` per
subject and session. Each is a pickled dict with continuous 1000 Hz data in volts
(63 EEG channels plus a ``stim`` channel whose one-sample pulses carry the image
number: 1..16540 for training, 1..200 for test, 99999 for catch targets). Files are
read with the restricted unpickler from :mod:`bci.compact_eeg`.

Two variants are built from the same code, so that the only differences are the
ones that matter for deployment:

``causal`` (deployment)
    Forward (causal) IIR band-pass and 50 Hz notch applied to the continuous
    stream from its start, baseline from pre-stimulus samples only, and no
    statistic computed over a session. Anything adaptive (whitening, alignment)
    belongs to the model and may use only data available at that point.
``offline`` (release-like)
    Zero-phase filters and per-session multivariate noise normalisation (MVNN,
    Ledoit-Wolf covariance averaged over epochs, Gifford et al. 2022), fitted on
    the whole session. This approximates the published preprocessing.

Both are epoched from -0.2 to 0.996 s and decimated to 250 Hz (300 samples), so
``epochs[..., 50:]`` matches the ATM release window (0 to 0.996 s, 250 samples).

Output under ``OUT/<variant>/sub-XX/``::

    epochs_f16.npy   (N, 63, 300) float16; microvolts (causal) or whitened units (offline)
    trials.npz       per-trial arrays, in session and time order:
                     session (1..4), partition (0 train, 1 test), image (0-based within
                     partition), repetition (0-based occurrence of that image for the
                     subject), sequence (index within session and partition),
                     position (0-based place in its RSVP sequence), onset_s (seconds
                     from the start of the partition's recording)
    meta.json        channels (release order), CapTrak positions and impedances per session, times,
                     filter settings, counts
    done.json        written last; its presence marks the subject complete

Resumable: per-file parts are cached under ``OUT/_parts`` and reused; finished
subjects are skipped. Subjects are processed as soon as their 8 files exist.

Usage::

    python -m bci.raw.preprocess --raw-root RAW --bids-root BIDS --out OUT \
        [--subjects sub-01,...] [--workers 3] [--wait]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SFREQ = 1000
TMIN, TMAX = -0.2, 0.999  # 1200 samples at 1000 Hz -> 300 at 250 Hz
DECIM = 4
CATCH = 99999
SEQ_GAP_S = 0.35  # SOA is 200 ms; a longer gap starts a new RSVP sequence
SESSIONS = (1, 2, 3, 4)
# Channel order of the published preprocessed release (and the ATM mirror). The raw files
# store channels in acquisition order; outputs are reordered to this order.
RELEASE_CHANNELS = (
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "F2", "F4",
    "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "FT10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5",
    "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
    "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
)
PARTITIONS = ("training", "test")


@dataclass(frozen=True)
class Variant:
    name: str
    phase: str  # "forward" (causal) or "zero"
    mvnn: bool
    l_freq: float = 0.1
    h_freq: float = 100.0
    notch: float = 50.0
    iir_order: int = 2


VARIANTS = {
    "causal": Variant("causal", phase="forward", mvnn=False),
    "offline": Variant("offline", phase="zero", mvnn=True),
}


def _atomic_save(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def raw_file(raw_root: Path, sub: str, ses: int, part: str) -> Path:
    return raw_root / sub / f"ses-{ses:02d}" / f"raw_eeg_{part}.npy"


def _load_raw(path: Path):
    import mne

    from bci.compact_eeg import safe_load_record

    rec = safe_load_record(path)
    data = np.asarray(rec["raw_eeg_data"], dtype=np.float64)
    names, types = list(rec["ch_names"]), list(rec["ch_types"])
    if int(rec["sfreq"]) != SFREQ:
        raise ValueError(f"{path}: sfreq {rec['sfreq']}")
    info = mne.create_info(names, SFREQ, types, verbose=False)
    raw = mne.io.RawArray(data, info, verbose=False)
    events = mne.find_events(raw, stim_channel="stim", shortest_event=1, verbose=False)
    raw.pick("eeg")
    return raw, events


def _filter(raw, variant: Variant):
    iir = dict(order=variant.iir_order, ftype="butter", output="sos")
    raw.filter(variant.l_freq, variant.h_freq, method="iir", iir_params=iir,
               phase=variant.phase, verbose=False)
    raw.notch_filter(variant.notch, method="iir", phase=variant.phase, verbose=False)
    return raw


def _epochs(raw, events: np.ndarray) -> np.ndarray:
    import mne

    keep = events[events[:, 2] != CATCH]
    ep = mne.Epochs(raw, keep, event_id=None, tmin=TMIN, tmax=TMAX, baseline=(None, 0),
                    decim=DECIM, preload=True, reject=None, flat=None,
                    reject_by_annotation=False, event_repeated="drop", verbose=False)
    if len(ep) != len(keep):
        raise RuntimeError(f"dropped epochs: {len(keep)} events, {len(ep)} epochs")
    return ep.get_data(copy=False).astype(np.float32)  # volts, (n, 63, 300)


def _sequence_info(onsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gaps = np.diff(onsets, prepend=-np.inf) > SEQ_GAP_S * SFREQ
    seq = np.cumsum(gaps) - 1
    pos = np.zeros_like(seq)
    for s in np.unique(seq):
        idx = np.flatnonzero(seq == s)
        pos[idx] = np.arange(idx.size)
    return seq, pos


def process_file(raw_root: str, parts_root: str, sub: str, ses: int, part: str) -> str:
    """Filter and epoch one recording for every variant; cache the result."""
    out = Path(parts_root) / sub / f"ses-{ses:02d}_{part}"
    if (out / "ok").exists():
        return str(out)
    out.mkdir(parents=True, exist_ok=True)
    raw0, events = _load_raw(raw_file(Path(raw_root), sub, ses, part))
    seq, pos = _sequence_info(events[:, 0])  # catch targets occupy sequence slots
    keep = events[:, 2] != CATCH
    trials = events[keep]
    np.savez(out / "events.tmp.npz", sample=trials[:, 0], code=trials[:, 2], sequence=seq[keep],
             position=pos[keep], n_catch=int((~keep).sum()),
             n_samples=raw0.n_times)
    os.replace(out / "events.tmp.npz", out / "events.npz")
    for variant in VARIANTS.values():
        x = _epochs(_filter(raw0.copy(), variant), events)
        _atomic_save(out / f"{variant.name}_f16.npy", (x * 1e6).astype(np.float16))
    (out / "ok").write_text("")
    return str(out)


def _mvnn(x_uv: np.ndarray, rng: np.random.RandomState, n_fit: int = 4000) -> np.ndarray:
    """Whitening matrix from Ledoit-Wolf channel covariances averaged over epochs."""
    from sklearn.covariance import ledoit_wolf

    idx = rng.choice(len(x_uv), size=min(n_fit, len(x_uv)), replace=False)
    sigma = np.mean([ledoit_wolf(x_uv[i].T.astype(np.float64))[0] for i in np.sort(idx)], axis=0)
    w, v = np.linalg.eigh(sigma)
    return (v / np.sqrt(np.maximum(w, 1e-12 * w.max()))) @ v.T


def _electrodes(bids_root: Path, sub: str, ses: int, names: list[str]) -> dict:
    f = bids_root / sub / f"ses-{ses:02d}" / "eeg" / f"{sub}_ses-{ses:02d}_space-CapTrak_electrodes.tsv"
    if not f.exists():
        return {}
    rows = [line.rstrip("\n").split("\t") for line in f.read_text(encoding="utf-8-sig").splitlines()]
    head, body = rows[0], {r[0]: r[1:] for r in rows[1:]}
    col = {c: i - 1 for i, c in enumerate(head)}
    pos = [[float(body[n][col[a]]) for a in "xyz"] if n in body else [np.nan] * 3 for n in names]
    imp = [float(body[n][col["impedance"]]) if n in body and "impedance" in col
           and body[n][col["impedance"]] not in ("n/a", "") else float("nan") for n in names]
    return {"pos_m": pos, "impedance_kohm": imp}


def assemble(sub: str, raw_root: Path, bids_root: Path, out_root: Path, parts_root: Path) -> None:
    from bci.compact_eeg import safe_load_record

    first = safe_load_record(raw_file(raw_root, sub, 1, "test"))
    raw_names = [n for n, t in zip(first["ch_names"], first["ch_types"]) if t == "eeg"]
    del first
    names = list(RELEASE_CHANNELS) if sorted(raw_names) == sorted(RELEASE_CHANNELS) else raw_names
    ch_order = np.array([raw_names.index(n) for n in names])
    cols = {k: [] for k in ("session", "partition", "image", "sequence", "position", "onset_s")}
    order = [(ses, p) for ses in SESSIONS for p in PARTITIONS]
    counts = {}
    for ses, part in order:
        ev = np.load(parts_root / sub / f"ses-{ses:02d}_{part}" / "events.npz")
        n = len(ev["code"])
        counts[f"ses-{ses:02d}_{part}"] = {"trials": n, "catch": int(ev["n_catch"])}
        cols["session"].append(np.full(n, ses, np.int8))
        cols["partition"].append(np.full(n, PARTITIONS.index(part), np.int8))
        cols["image"].append((ev["code"] - 1).astype(np.int32))
        cols["sequence"].append(ev["sequence"].astype(np.int32))
        cols["position"].append(ev["position"].astype(np.int16))
        cols["onset_s"].append((ev["sample"] / SFREQ).astype(np.float64))
    meta_arrays = {k: np.concatenate(v) for k, v in cols.items()}
    key = meta_arrays["partition"].astype(np.int64) * 100000 + meta_arrays["image"]
    rep = np.zeros(key.size, np.int16)
    seen: dict[int, int] = {}
    for i, k in enumerate(key.tolist()):
        rep[i] = seen.get(k, 0)
        seen[k] = rep[i] + 1
    meta_arrays["repetition"] = rep
    electrodes = {f"ses-{s:02d}": _electrodes(bids_root, sub, s, names) for s in SESSIONS}

    for variant in VARIANTS.values():
        dst = out_root / variant.name / sub
        if (dst / "done.json").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        n_total = sum(c["trials"] for c in counts.values())
        tmp = dst / "epochs_f16.tmp.npy"
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n_total, len(names), 300))
        i = 0
        for ses in SESSIONS:
            chunks = [np.load(parts_root / sub / f"ses-{ses:02d}_{p}" / f"{variant.name}_f16.npy")[:, ch_order]
                      for p in PARTITIONS]
            if variant.mvnn:
                xs = np.concatenate(chunks).astype(np.float32)
                w = _mvnn(xs, np.random.RandomState(ses)).astype(np.float32)
                chunks = [np.einsum("ij,njt->nit", w, c.astype(np.float32)) for c in chunks]
            for c in chunks:
                arr[i:i + len(c)] = c.astype(np.float16)
                i += len(c)
        arr.flush()
        del arr
        os.replace(tmp, dst / "epochs_f16.npy")
        np.savez(dst / "trials.tmp.npz", **meta_arrays)
        os.replace(dst / "trials.tmp.npz", dst / "trials.npz")
        _atomic_json(dst / "meta.json", {
            "subject": sub, "variant": asdict(variant), "ch_names": names,
            "sfreq": SFREQ // DECIM, "tmin": TMIN, "n_samples": 300,
            "release_window": "epochs[..., 50:] = 0 to 0.996 s",
            "units": "whitened" if variant.mvnn else "microvolts",
            "counts": counts, "n_trials": n_total, "electrodes": electrodes,
            "source": "OSF crxs4 raw release via HF gasparyanartur/things-eeg2",
        })
        _atomic_json(dst / "done.json", {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def _ready(raw_root: Path, sub: str) -> bool:
    return all(raw_file(raw_root, sub, s, p).exists() for s in SESSIONS for p in PARTITIONS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--bids-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subjects", default=",".join(f"sub-{i:02d}" for i in range(1, 11)))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--wait", action="store_true", help="wait for missing raw files")
    args = ap.parse_args()
    parts_root = args.out / "_parts"
    pending = args.subjects.split(",")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while pending:
            progressed = False
            for sub in list(pending):
                if all((args.out / v / sub / "done.json").exists() for v in VARIANTS):
                    print(f"{sub} done", flush=True)
                    pending.remove(sub)
                    continue
                if not _ready(args.raw_root, sub):
                    continue
                t0 = time.time()
                jobs = [pool.submit(process_file, str(args.raw_root), str(parts_root), sub, s, p)
                        for s in SESSIONS for p in PARTITIONS]
                for j in jobs:
                    j.result()
                assemble(sub, args.raw_root, args.bids_root, args.out, parts_root)
                for d in (parts_root / sub).glob("*"):
                    for f in d.iterdir():
                        f.unlink()
                    d.rmdir()
                print(f"{sub} assembled in {time.time() - t0:.0f}s", flush=True)
                pending.remove(sub)
                progressed = True
            if pending and not progressed:
                if not args.wait:
                    print(f"raw files missing for {pending}", flush=True)
                    break
                time.sleep(60)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
