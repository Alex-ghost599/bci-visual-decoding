# New-Split Confirmation Plan

**Status:** confirmation for the E8 + E5 candidate.

## Why

E8 (Gaussian-noise training) plus E5 CSLS reached **38.20% / 71.35%** on the
original split, versus **36.35% / 68.95%** for E5. The raw E8 model was only
25.75% / 56.35%, so the gain depends on the calibration interaction. Before
treating it as a contribution, we must check that it is not specific to the
original 1,454/200 concept split.

## New split

- Keep the same THINGS-EEG2 data and the same 200-image test set.
- Change only the concept split seed from `20261205` to `20261207`.
- Retrain baseline and E8 under the same new split, then select CSLS on the new
  held-out validation concepts and evaluate the test set once.
- Compare B0-new, B0-new+E5, E8-new, and E8-new+E5.

## Promotion rule

E8+E5 is confirmed only if it remains above B0-new+E5 on the new split, with
per-subject support and a near-chance pairing shuffle. Otherwise it is recorded
as split-dependent and not promoted.
