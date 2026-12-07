# Similarity-Calibration Results

Run: `exp-calibration-cpu-20261206T1830Z`  
Baseline run: `baseline-atms-all-1gpu-20261206T1010Z`  
Scope: inference-only; no training or fine-tuning. The calibration method and
`k` were selected on 200 held-out training concepts using the selection-stage
checkpoints, then evaluated once on the final test models.

## Selected method

`csls_logit_5`: CSLS correction on the raw 200-way dot-product scores with
`k=5`.

**This is transductive batch calibration.** The query-side top-k mean `qk`
subtracts a per-row constant and has no effect on the ranking of that row. All
observed gain comes from the gallery-side `gk`, which uses the other 199 test
queries. It is therefore labeled `TRANSDUCTIVE (batch test-time)` in the new
three-column protocol and is not an inductive result. The encoder is unchanged.

## Validation result

| Method | Top-1 | Top-5 |
| --- | ---: | ---: |
| baseline | 21.80% | 46.40% |
| selected `csls_logit_5` | **25.20%** | **51.60%** |

## Test result

| Method | Top-1 | Top-5 |
| --- | ---: | ---: |
| baseline | 25.15% | 56.45% |
| selected `csls_logit_5` | **36.35%** | **68.95%** |

All ten subjects improved on the test set:

| Subject | Selected Top-1 | Selected Top-5 |
| --- | ---: | ---: |
| sub-01 | 30.00% | 67.00% |
| sub-02 | 33.50% | 61.00% |
| sub-03 | 35.50% | 72.00% |
| sub-04 | 39.00% | 72.50% |
| sub-05 | 27.50% | 56.00% |
| sub-06 | 32.50% | 68.50% |
| sub-07 | 37.00% | 70.00% |
| sub-08 | 48.00% | 80.00% |
| sub-09 | 41.50% | 70.00% |
| sub-10 | 39.00% | 72.50% |

Pairing-shuffle controls for the selected method were **0.45% Top-1 / 2.25%
Top-5** on both validation and test, near chance.

## Interpretation

This is a validated inference-side improvement:

- No new parameters, no fine-tuning, and no change to the EEG encoder.
- The method was chosen before the test pass using held-out concepts.
- The gain is consistent across all ten subjects, not a single-subject outlier.
- The pairing control rules out a trivial gallery lookup.

It is a strong candidate for the final course contribution: it improves the
200-way retrieval metric without requiring more EEG data or retraining.

## Caveat

The calibration was selected on the 200-concept validation split and uses a
fixed `k=5`. A second validation split or seed is a useful robustness check but
was not available within the same run. The result is reported with that
limitation.
