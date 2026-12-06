# Repetition-Consistent Training Plan

**Status:** E2 in the registry. This is a training-side method experiment; it
requires a separate run and is not part of the diagnostic control.

## Question

Does training on random repetition averages improve retrieval at low repetition
counts without hurting the full 80-repetition score?

The baseline trains on four individual repetitions per image. At test time it
averages 80 repetitions at the waveform level. This creates a train/test noise
mismatch. The method averages a random non-empty subset of the four training
repetitions before the encoder, so the encoder sees inputs with test-like
averaging.

## Fixed material

- Same THINGS-EEG2 release, subjects, test gallery, labels, and test repetitions.
- Same ATM-S architecture, optimizer, learning rate, batch size, alpha, dropout,
  max epochs, patience, and gradient clipping as the course-compliant baseline.
- Same concept-disjoint split seed and the same selection/final protocol:
  select on 1,454 concepts, validate on 200 held-out concepts, retrain on all
  1,654 concepts for the selected epoch count, and evaluate the test set once.

## Single change

`configs/experiments/repetition_consistent.json` sets:

```json
"repetition_mode": "average_random"
```

For every training item, the dataset draws a random non-empty subset of the four
repetitions for that image and averages it at the waveform level. The number of
sampled items per epoch, the batch size, and the optimization budget are
unchanged. The baseline config uses `"repetition_mode": "individual"`.

## Controls

- Baseline: `baseline-atms-all-1gpu-20261206T1010Z`.
- Same validation split and epoch-selection rule.
- Pairing shuffle at the final test evaluation.
- Per-subject reporting and a second seed if the gain is close to the noise floor.

## Evaluation

Use `src/bci/evaluate_repetitions.py` on the E2 final checkpoints with
`r=1,2,5,10,20,40,80`. Report both the full curve and the comparison at `r=80`.
Do not choose the epoch or method using test results.

## Promotion rule

Promote only if the method is better on the validation-side selection and the test
comparison is supported by per-subject results and the pairing control. If it only
helps at low repetition counts, report that as an efficiency result, not as a
general accuracy improvement.
