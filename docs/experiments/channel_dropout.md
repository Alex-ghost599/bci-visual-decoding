# Channel-Dropout Training Plan

**Status:** E7 in the registry. Training-side augmentation.

## Question

Does randomly dropping 10% of EEG channels during training improve robustness and
200-way retrieval?

## Single change

`configs/experiments/channel_dropout.json` sets:

```json
"train": {"channel_dropout": 0.1}
```

Each training item independently keeps each channel with probability 0.9. The
validation and test inputs are not augmented. Model, data split, optimizer,
learning rate, batch size, alpha, epochs, patience, and all other settings match
the baseline.

## Comparison

- B0 baseline and E5-calibrated baseline.
- E7 raw and E7 followed by validation-selected E5 CSLS calibration.
- Same test gallery, labels, 80 repetitions, and one final test evaluation.
- Pairing shuffle and per-subject reporting.

Promotion requires a validation improvement and a consistent test result; a
test-only gain is recorded as negative/mixed.
