"""Convert the ATM THINGS-EEG2 release to compact float16 arrays without unsafe unpickling.

The release stores each subject as a pickled dict inside a ``.npy`` file
(``np.load(..., allow_pickle=True)``). Unpickling a downloaded file can execute
arbitrary code, so this module reads it with a restricted unpickler that only
reconstructs numpy arrays, dtypes and builtin containers.

Output per subject directory::

    eeg_training_f16.npy   (images, repetitions, channels, samples) float16
    eeg_test_f16.npy       (images, repetitions, channels, samples) float16
    meta.json              channel names, times, shapes, conversion error

Usage: python -I compact_eeg.py SRC_TRAIN.npy SRC_TEST.npy OUT_DIR
"""

from __future__ import annotations

import io
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("collections", "OrderedDict"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_load_record(path: Path) -> dict:
    """Read a pickled-object .npy file, allowing only numpy/builtin globals."""
    with open(path, "rb") as handle:
        magic = handle.read(6)
        handle.seek(0)
        if magic == b"\x93NUMPY":
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                _, _, dtype = np.lib.format.read_array_header_1_0(handle)
            else:
                _, _, dtype = np.lib.format.read_array_header_2_0(handle)
            if dtype != np.dtype(object):
                raise TypeError(f"{path}: expected an object array, got {dtype}")
        elif magic[:1] != b"\x80":
            # np.load(allow_pickle=True) also accepts a bare pickle stream.
            raise TypeError(f"{path}: neither .npy nor pickle data")
        record = _SafeUnpickler(io.BufferedReader(handle)).load()
    if isinstance(record, np.ndarray) and record.shape == ():
        record = record.item()
    if not isinstance(record, dict):
        raise TypeError(f"{path}: expected a dict record, got {type(record)}")
    return record


def _atomic_save(path: Path, array: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def convert(src: Path, out: Path, stem: str) -> dict:
    record = safe_load_record(src)
    data = np.asarray(record["preprocessed_eeg_data"])
    if data.ndim != 4:
        raise ValueError(f"{src}: expected 4-D EEG, got {data.shape}")
    compact = data.astype(np.float16)
    max_abs = float(np.max(np.abs(data)))
    max_err = float(np.max(np.abs(compact.astype(np.float64) - data)))
    if not np.isfinite(compact).all():
        raise ValueError(f"{src}: float16 overflow (max |x| = {max_abs})")
    _atomic_save(out / f"eeg_{stem}_f16.npy", compact)
    times = np.asarray(record.get("times", []), dtype=np.float64)
    return {
        "source": src.name,
        "shape": list(data.shape),
        "source_dtype": str(data.dtype),
        "max_abs": max_abs,
        "max_abs_f16_error": max_err,
        "times": times.tolist(),
        "ch_names": [str(ch) for ch in record.get("ch_names", [])],
    }


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    src_train, src_test, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    meta = {"training": convert(src_train, out, "training"), "test": convert(src_test, out, "test")}
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out / "meta.json")
    for split, info in meta.items():
        print(f"{out.name} {split}: shape={info['shape']} max|x|={info['max_abs']:.3g} f16_err={info['max_abs_f16_error']:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
