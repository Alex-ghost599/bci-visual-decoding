# Step 0: Three-Column Baseline Alignment

The three columns are reported separately:

- **Inductive Raw**: one test query at a time, no calibration.
- **Inductive Calibrated**: calibration statistics fitted from validation EEG
  only; no other test query is read.
- **Transductive Calibrated [TRANSDUCTIVE (batch test-time)]**: methods such as
  Dual-Softmax/Sinkhorn use the 200 test queries as a batch. This is an offline
  upper-bound control, not the main inductive result.

Validation is the 10-fold exact-image 200-way protocol (2,000 queries per
subject); `val_img0` is retained in the per-epoch logs for comparison with the
old single-fold runs.

## Frozen-model baseline

| Model | Validation Raw | Validation Inductive | Test Raw | Test Inductive | Test Transductive |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 18.27 / 45.32 | 23.48 / 51.81 | 25.15 / 56.50 | **37.25 / 69.75** | 47.20 / 75.30 |
| E2 repetition-consistent (strict rerun) | 17.96 / 43.09 | 19.93 / 46.08 | 23.50 / 61.50 | 29.50 / 66.00 | 39.00 / 70.00 |

## Answers

1. **Inductive calibration preserves the E5 gain.** B0 reaches 37.25% / 69.75%
   inductively, versus 36.35% / 68.95% for the old transductive E5 CSLS. The E5
   gain was therefore mostly available without reading other test queries.
2. **E2 does not survive the corrected protocol.** E2 does not improve raw test
   Top-1 (23.50% vs 25.15%) and is lower on 10-fold validation and inductive test
   (29.50% vs 37.25%). It is not selected under the strict three-column rule.
3. The transductive Dual-Softmax upper bound is about 47% Top-1 for B0. It is
   explicitly not comparable to the inductive column.

The 37.25 figure is the strict-reference rerun (`runs/step0-b0-v2b/`), replacing the pre-fix 36.70 in earlier notes.

Artifacts: `runs/step0-b0-v2b/`, `runs/step0-e2-v2/`.
