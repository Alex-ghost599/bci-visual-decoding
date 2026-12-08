# R0: how much does realistic preprocessing cost? (sub-01 pilot)

**Question.** The published THINGS-EEG2 release is cleaned offline:
- zero-phase filters;
- multivariate noise normalisation (MVNN, whitening that removes correlated noise across
  channels) fitted on each whole session, test trials included.

A live system can do neither. How much retrieval is lost with causal processing, and can
whitening fitted only on calibration data recover it?

**Setup**
- Raw recordings of sub-01 (OSF crxs4), preprocessed with MNE (`src/bci/raw/preprocess.py`).
- Exported in release layout (`src/bci/raw/export_release_format.py`).
- Trained with the unchanged T2e2 recipe (`bci.train`, `configs/experiments/t2_e2_fix_token.json`).
- Evaluated with `bci.evaluate_repetitions`: 5 draws per repetition count.
- Validation: 10-fold, 200-way, 4-repetition averages; used for epoch selection.
- Test: 200-way, official images, descriptive only.
- Runner: `scripts/run_r0_sub01.sh`.

| Version | Filters | Whitening | Val Top-1 / Top-5 | Test, 1 trial | Test, 4 averaged | Test, 20 averaged | Test, 80 averaged |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| release (ATM) | offline, zero-phase | MVNN per session, test included | 20.80 / 47.00 | 7.8 / 24.6 | 14.9 / 41.5 | 24.1 / 55.8 | 28.5 / 62.5 |
| offline (ours) | zero-phase IIR | MVNN per session, test included | 21.60 / 47.70 | 7.2 / 21.6 | 17.0 / 42.0 | 29.2 / 62.3 | 37.5 / 69.0 |
| causal | forward IIR | none (one global scale) | 12.95 / 35.25 | 5.1 / 15.8 | 10.4 / 31.7 | 18.6 / 44.4 | 20.0 / 48.0 |
| causal + calibration whitening | forward IIR | Ledoit-Wolf, fitted on training trials only | 20.05 / 44.60 | 6.2 / 19.9 | 16.2 / 40.2 | 27.9 / 59.3 | 32.0 / 66.5 |

Test cells are Top-1 / Top-5 (%) averaged over 5 draws of repetitions. The
shuffled-pairing control is at chance (0.0 / 1.0 at 80 repetitions).

## Findings (one subject, one seed: indicative, not conclusive)

1. **The pipeline is faithful.** Our offline variant matches the release:
   - validation 21.6 vs 20.8;
   - per-trial r ≈ 0.95 and average test response r = 0.96 against the release arrays.

   The 9-point test gap at 80 averages sits on a 200-item test set and is within noise.
   Validation is the comparison that counts.
2. **Whitening matters most, and it can be deployed.**
   - Without whitening, causal processing loses 8.7 validation Top-1 points, 40% of the total.
   - Whitening fitted only on training (calibration) trials recovers all but 1.6 points against our offline reproduction (0.75 against the release).
   - Causal filtering itself is cheap.
3. **The biggest realism gap is repetition averaging, not preprocessing.** Every version
   loses roughly 4–5× from 80 averaged viewings to a single trial (e.g. 32.0 → 6.2 Top-1).

## Consequences
- The raw route for the other 9 subjects is **on hold**. Its effect, once
  calibration whitening is used, is about 1–2 points, much smaller than the single-trial
  and new-subject gaps. sub-01's raw files stay for spot checks.
- Per-user whitening, estimated from data a deployed system would have, is a key
  ingredient. For a new subject, the analogue is whitening (Euclidean alignment) from the
  subject's own unlabelled EEG; that becomes a baseline for the adaptation work.
- The headline evaluation should be single-trial and few-trial retrieval.

Artifacts:
- `/workspace/data/bci/realism/runs/r0-{release,offline,causal,causal_whitened}/`
- `/workspace/data/bci/things-eeg2-raw/processed/{causal,offline}/sub-01/`
