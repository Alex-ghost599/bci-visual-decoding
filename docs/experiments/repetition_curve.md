# Repetition-Count Experiment Plan

**Status:** primary follow-up experiment. This is separate from the diagnostic
control run in `_local/agents/control/`, which is not part of the course
submission.

## 1. Motivation

The baseline averages 80 test repetitions per image. Collection and preprocessing
cost scales with this number, while the model is trained on only four repetitions
per training image. The baseline therefore leaves an important practical question
open: how much test evidence is actually needed?

This experiment changes only the number of test repetitions averaged. It does not
retrain, fine-tune, or modify the baseline models.

## 2. Research question

With the candidate gallery, model checkpoints, labels, and preprocessing fixed,
how does 200-way retrieval performance change as the number of averaged test
repetitions decreases from 80 to 1?

Secondary question: what is the smallest repetition count that reaches 95% of each
subject's 80-repetition score?

## 3. Data and fixed material

- Dataset: the verified THINGS-EEG2 ATM release already on AFS; all files passed
  the release `SHA256SUMS`.
- Test split: 200 images, one image per concept, 80 repetitions per image.
- Gallery: the 200 test image features from `ViT-H-14_features_test.pt`.
- Models: the ten final checkpoints from baseline run
  `baseline-atms-all-1gpu-20261206T1010Z`.
- Preprocessing, gallery order, labels, model architecture, and logit scale are
  unchanged.
- No training data is used and no model parameter is updated.

## 4. Independent variable

The only experimental variable is the number of test repetitions averaged:

```text
r = 1, 2, 5, 10, 20, 40, 80
```

For each subject, `draws = 5` independent random permutations of the 80 test
repetitions are generated. For every `r`, the first `r` entries of each
permutation are averaged before the model forward pass. The same permutation is
used across all `r` values within a draw, so the curve is nested and comparable.
`r = 80` has one draw because every draw is identical.

## 5. Procedure

For each subject and each `(r, draw)` pair:

1. Select the first `r` repetition indices from the draw's permutation.
2. Average those EEG repetitions at the waveform level.
3. Run the frozen subject-specific ATM-S model on the averaged waveform.
4. Score the 200 queries against the fixed 200-image gallery.
5. Record Top-1 and Top-5.

All `r` values are reported. No `r` is selected as "best" using test performance.

## 6. Controls

- **Full-evidence reference:** `r = 80`, the baseline evaluation protocol.
- **Pairing shuffle:** keep the `r = 80` EEG fixed and permute the query rows
  relative to the gallery labels. Top-1 and Top-5 should fall to chance. This
  checks that the evaluation is not leaking the pairing.
- **Repeated random subsets:** report the standard deviation across the five
  draws within each subject, and the standard deviation across subject means.

## 7. Metrics and summaries

- Per-subject Top-1/Top-5 for every `(r, draw)`.
- Mean and sample standard deviation across draws per subject.
- Mean and sample standard deviation across the ten subject means for every `r`.
- Smallest `r` reaching 95% of each subject's `r = 80` Top-1 and Top-5.
- Pairing-shuffle Top-1/Top-5.

The statistical unit is stated explicitly: draw-level variability within a
subject, and subject-level variability across the cohort.

## 8. Outputs

The run writes to:

```text
/data/afs/<account>/bci/runs/exp-repetition-curve-<timestamp>/
```

- `summary.json`
- `summary.md`
- `per_subject.csv`
- run configuration and baseline manifest

The code entry point is `src/bci/evaluate_repetitions.py`; the configuration is
`configs/experiments/repetition_curve.json`.

## 9. Scope

This plan covers the frozen-model repetition curve only. Any training-side method
that changes how repetitions are sampled or averaged requires a separate plan,
separate run ID, and its own controlled comparison against the same baseline.
