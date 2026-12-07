# Gaussian-Noise Training Plan

**Status:** E8 in the registry. Training-side augmentation.

## Question

Does adding small Gaussian noise to the EEG waveform during training improve
robustness and 200-way retrieval?

## Single change

`configs/experiments/gaussian_noise.json` sets:

```json
"train": {"noise_std": 0.1}
```

Noise is added only to training items, after channel dropout (disabled here) and
before the encoder. Validation/test data are clean. All other settings match the
baseline.

## Comparison

- B0 baseline and E5-calibrated baseline.
- E8 raw and E8 + validation-selected E5 CSLS.
- Same split, gallery, labels, repetitions, and one test evaluation.
- Per-subject reporting and pairing shuffle.

A test-only gain is recorded as mixed/negative; promotion requires validation
support.
