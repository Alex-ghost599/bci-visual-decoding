"""End-to-end check of bci.raw.preprocess on a synthetic raw recording.

Skipped when MNE is not installed (use the venv from scripts/setup_local_env.sh).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import mne  # noqa: F401
    HAVE_MNE = True
except ImportError:  # pragma: no cover
    HAVE_MNE = False


def _fake_recording(path: Path, codes: list[int], rng: np.random.RandomState) -> None:
    sfreq, n_eeg = 1000, 63
    onsets = []
    t = 5000
    for i, _ in enumerate(codes):
        if i and i % 20 == 0:
            t += 1500  # gap between RSVP sequences
        onsets.append(t)
        t += 200
    n = t + 3000
    data = rng.randn(n_eeg + 1, n) * 1e-5
    data[-1] = 0
    for o, c in zip(onsets, codes):
        data[-1, o] = c
        data[:n_eeg, o + 100:o + 200] += 5e-6  # an evoked bump 100-200 ms after onset
    rec = {"raw_eeg_data": data, "ch_names": [f"E{i}" for i in range(n_eeg)] + ["stim"],
           "ch_types": ["eeg"] * n_eeg + ["stim"], "sfreq": sfreq, "highpass": 0.01, "lowpass": 100}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array(rec, dtype=object), allow_pickle=True)


@unittest.skipUnless(HAVE_MNE, "mne not installed")
class PreprocessTest(unittest.TestCase):
    def test_process_and_assemble(self):
        from bci.raw import preprocess as pp

        rng = np.random.RandomState(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_root, parts, out = root / "raw", root / "parts", root / "out"
            for ses in pp.SESSIONS:
                train = [int(c) for c in rng.permutation(np.arange(1, 41))]
                train[7] = pp.CATCH
                test = [int(c) for c in rng.permutation(np.tile(np.arange(1, 11), 2))]
                _fake_recording(pp.raw_file(raw_root, "sub-01", ses, "training"), train, rng)
                _fake_recording(pp.raw_file(raw_root, "sub-01", ses, "test"), test, rng)
                for part in pp.PARTITIONS:
                    pp.process_file(str(raw_root), str(parts), "sub-01", ses, part)
            pp.assemble("sub-01", raw_root, root / "bids", out, parts)

            for variant in pp.VARIANTS:
                d = out / variant / "sub-01"
                self.assertTrue((d / "done.json").exists())
                x = np.load(d / "epochs_f16.npy")
                tr = np.load(d / "trials.npz")
                n = 4 * (39 + 20)  # one catch trial per training run is dropped
                self.assertEqual(x.shape, (n, 63, 300))
                self.assertTrue(np.isfinite(x.astype(np.float32)).all())
                self.assertEqual(len(tr["image"]), n)
                # Test images appear twice per session -> repetitions 0..7 over 4 sessions.
                test_rep = tr["repetition"][tr["partition"] == 1]
                self.assertEqual(test_rep.max(), 7)
                self.assertEqual(int(tr["position"].max()), 19)
                # The catch trial still occupies its sequence slot.
                first_train = (tr["session"] == 1) & (tr["partition"] == 0)
                self.assertEqual(tr["position"][first_train][7], 8)
            causal = np.load(out / "causal" / "sub-01" / "epochs_f16.npy").astype(np.float32)
            # Baseline-corrected microvolts: pre-stimulus mean near zero, bump after 100 ms.
            self.assertLess(abs(causal[:, :, :50].mean()), 0.2)
            self.assertGreater(causal[:, :, 80:100].mean(), 2.0)


if __name__ == "__main__":
    unittest.main()
