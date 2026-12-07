# Optimization Comparison and Selected Contribution

This note compares the experiments that produced usable, auditable evidence
against the course-compliant baseline. The fixed-40/no-clipping diagnostic run is
excluded by design and is not part of this comparison.

## Baseline

Run `baseline-atms-all-1gpu-20261206T1010Z`, 10 subjects:

- Top-1: **25.15% +/- 5.99**
- Top-5: **56.45% +/- 7.34**
- 200-way test gallery, 80 test repetitions averaged per image, exact-image
  concept-disjoint validation and one final test evaluation.

## Comparison

| Scheme | What changed | Validation | Test | Decision |
| --- | --- | --- | --- | --- |
| B0 baseline | None | 21.80% / 46.40% | 25.15% / 56.45% | Reference |
| E0 repetition efficiency | Test repetition count only; frozen models | Not a model-selection experiment | 20 reps: 23.29% / 53.43%; 40 reps: 24.54% / 55.34% | Supporting efficiency result: 20 reps retain 92.6% Top-1 / 94.6% Top-5 |
| E1 inference aggregation | Mean embedding/logit instead of mean waveform | 20.55% / 47.50% vs 21.80% / 46.45% | 28.50% / 59.10% | **Rejected**: test gain did not survive held-out validation |
| E2 repetition-consistent training | Random 1-4 repetition average during training | 20.80% / 42.85% vs 21.80% / 46.40% | 29.55% / 62.00% vs 25.15% / 56.45% | **Not promoted**: test gain, validation lower |
| E3 channel subsets | Predefined posterior24 / visual17 / occipital8 | Same protocol | 24.75% / 53.60%; 24.50% / 54.20%; 20.00% / 49.60% | **Rejected**: all below baseline |
| E4 time-window masking | Predefined early / mid / late windows | Same protocol | 23.00% / 52.80%; 22.40% / 53.40%; 2.20% / 8.50% | **Rejected**: all below baseline |
| E6 multi-positive training | Same-image repetitions treated as positives | 22.20% / 46.30% | 23.40% / 54.15%; E6+E5 34.60% / 66.05% | **Rejected**: below B0 and E5 |
| E7 channel dropout | 10% channel dropout during training | same protocol | 24.80% / 55.60%; E7+E5 36.25% / 69.05% | **Not better**: tie with E5 |
| E8 Gaussian noise | Gaussian noise during training | same protocol | 25.75% / 56.35%; E8+E5 38.20% / 71.35% split 1, 36.45% / 69.20% split 2 | **Not confirmed**: split-dependent |
| E5 similarity calibration | Validation-selected CSLS on frozen scores | **25.20% / 51.60%** vs 21.80% / 46.40% | **36.35% / 68.95%** vs 25.15% / 56.45% | **Selected contribution** |

## Selected contribution: CSLS calibration

The selected method is `csls_logit_5`: a CSLS-style correction of the 200-way
dot-product scores with `k=5`. It subtracts the mean top-5 similarity of each
query and each gallery item, then re-ranks.

- No training, no new parameters, and no change to the EEG encoder.
- Method and `k` selected on 200 held-out concepts using selection-stage
  checkpoints; the final test was evaluated once.
- Test Top-1 improves from **25.15% to 36.35%** and Top-5 from **56.45% to
  68.95%**.
- All ten subjects improve; the gain is not driven by one outlier.
- Pairing-shuffle control is **0.45% Top-1 / 2.25% Top-5**, near chance.
- The full validation/test tables are in `docs/experiments/calibration_results.md`.

This is a real inference-side contribution and a candidate for the course
report. The remaining limitation is that the calibration was selected on one
200-concept validation split; a second split is a useful robustness check but
was not available in the same run.

## Supporting result: repetition efficiency

The frozen-model repetition curve remains a useful, validated efficiency result:

- 20 repetitions retain 92.6% Top-1 / 94.6% Top-5 of the 80-repetition score.
- 40 repetitions are close to saturation (97.6% / 98.0%).
- Single-trial retrieval is only 8.32% / 24.70%.
- Per-subject 95% thresholds range from 10 to 80 repetitions.

This is a data-collection contribution; it does not change the model.

## Why E1 was not promoted

The final-model test result looked strong, but the selection-stage validation
check was mixed. Choosing the aggregation rule using the final test set would be
test leakage. E1 remains a negative/mixed exploratory result.

## Work still queued

E2, E3, and E4 have code, configs, and plans ready. Their spot submissions waited
for GPU capacity during the observation window. No result is fabricated for
them. Their results can be added without changing the selected E5 contribution.

## Reproduce the selected result

```bash
BCI_ROOT=/data/afs/<account>/bci \
PYTHONPATH=src python -m bci.evaluate_calibration \
  --config configs/experiments/calibration.json \
  --baseline-run /data/afs/<account>/bci/runs/baseline-atms-all-1gpu-20261206T1010Z \
  --output-dir exp-calibration-reproduction \
  --device cuda
```

Reported artifacts: `runs/exp-calibration-cpu-20261206T1830Z/`.
