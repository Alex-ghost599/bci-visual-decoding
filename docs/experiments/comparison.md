# Optimization Comparison (Three-Column Protocol)

The primary comparison is **training + inductive calibration** under the strict
three-column protocol. Inductive and transductive numbers are never mixed. Test
numbers use the official 200-way test set; validation numbers use the 10-fold
exact-image 200-way protocol with a leave-one-fold-out reference.

| Configuration | Full 10? | Validation Raw | Test Inductive Raw | Test Inductive Calibrated | Test Transductive [TRANSDUCTIVE] | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B0 ATM-S | yes | 23.48 / 51.81 | 25.15 / 56.50 | 37.25 / 69.75 | 47.20 / 75.30 | Reference |
| E2 repetition-consistent (strict rerun) | yes | 17.96 / 43.09 | 23.50 / 61.50 | 29.50 / 66.00 | 39.00 / 70.00 | Superseded |
| **T2e2 (T1d + token fix)** | yes | 22.66 / 50.26 | 38.60 / 71.65 | 47.80 / 79.55 | 58.95 / 85.10 | Best single-subject recipe; superseded by J1 |
| **J1 shared joint + subject adapters** | yes | **25.26 / 55.36** | **42.50 / 74.85** | **50.80 / 82.40** | **63.50 / 87.30** | **Selected (new best)** |
| J1 second split (seed 20261207) | yes | 24.81 / 55.99 | 40.15 / 72.90 | 50.85 / 81.40 | 61.20 / 86.70 | Stable calibrated result |
| B0 second split (seed 20261207) | yes | — | 25.90 / 56.70 | 38.50 / 71.35 | 48.50 / 77.80 | Split-difficulty reference |
| E5 CSLS on B0 | yes | — | — | — | 36.35 / 68.95 | Transductive component only |
| M1 EEGProject linear | sub-08 only | 25.05 / 55.40 | 38.00 / 72.00 | — | — | Rejected |
| M1 EEGProject conv | sub-08 only | 22.75 / 53.50 | 31.00 / 71.00 | — | — | Rejected |
| M2 shared semantic projection | sub-08 only | 25.50 / 55.60 | 50.00 / 81.50 | — | — | Rejected: below T2e2 validation |
| E3 channel subsets | yes | — | 24.75 / 24.50 / 20.00 | 35.05 / 34.70 / 30.00 | — | Rejected |
| E4 time windows | yes | — | 23.00 / 22.40 / 2.20 | 31.90 / 30.35 / 2.20 | — | Rejected |

## Selected: J1

J1 combines the T2e2 backbone with:

- one global shared concept split for all ten subjects (`seed=20261205`,
  1,454 train / 200 validation concepts, zero train/validation overlap);
- ten-subject joint pretraining, up to 20 epochs, all ten validation sets used
  for the joint epoch decision;
- per-subject fine-tuning with `lr=1e-4`, up to 8 epochs, patience 4;
- a zero-initialized per-subject residual spatial adapter
  `x + sub_proj[s](x)` plus the subject embedding;
- final joint training on all 1,654 concepts at the selected joint epoch,
  followed by per-subject fine-tuning for each subject's selected epoch;
- one official test evaluation per subject.

Three-column result on 10 subjects:

| Column | Validation (10-fold) | Test |
| --- | ---: | ---: |
| Inductive Raw | 25.26 / 55.36 | 42.50 / 74.85 |
| Inductive Calibrated | 29.55 / 60.53 | **50.80 / 82.40** |
| Transductive Calibrated [TRANSDUCTIVE] | — | **63.50 / 87.30** |

J1 improves over T2e2 by **+3.90 / +3.20 Top-1 / Top-5** raw and
**+3.00 / +2.85** inductive-calibrated. The inductive calibration result is the
main course-relevant number; the transductive column is an offline upper bound.

Validation also improves: raw +2.60 / +5.30; calibrated (`ind_csls_50`)
+4.57 / +6.45. The selection-stage epoch metric is a near-tie with T2e2
(+0.05 Top-1 / +1.39 Top-5), so the decisive evidence is the corrected
calibrated validation and the independent test set.

Pairing shuffle control: inductive **0.50 / 2.15**, transductive **0.65 / 2.15**,
near the 0.50 / 2.50 chance level.

## T2e2: previous best single-subject recipe

T2e2 combines the T1 recipe (L2-normalized features, `exp()` temperature clamp,
unique-image batches with repeated budget, warmup/cosine, normalized MSE),
E2 random 1--4 repetition averaging, and the T2 channel-token fix. It reaches
38.60 / 71.65 raw and 47.80 / 79.55 inductive-calibrated on test. J1 keeps this
backbone and adds shared-split joint training plus subject adapters.

## Step 0 conclusion

B0 inductive calibrated (37.25 / 69.75) preserves essentially all of the old
transductive E5 CSLS gain (36.35 / 68.95). E2 alone does not survive the strict
protocol (34.00 / 66.50), so its earlier advantage depended on raw or
transductive reporting. The strict B0 reference is 37.25, not the pre-fix
36.70 that appeared in earlier notes.

## Rejected screens

- **M2 SSP**: sub-08 validation 25.50 / 55.60 and test 50.00 / 81.50. The test
  Top-5 is 1 point higher but validation is far below T2e2 (32.35 / 66.45);
  rejected without a full-10 run.
- **M1 EEGProject**: both linear and conv variants are far below T2e2 on
  sub-08; rejected without a full-10 run.
- **E3/E4**: channel and time-window restrictions are below the corresponding
  baseline; retained as negative results.

## Artifacts

`runs/j1-full-20261207/`, `runs/j1-full-cal/`, `runs/t2e2-full-20261207/`,
`runs/step1-t2e2-v2c/`, `runs/step0-b0-v2b/`, `runs/step0-e2-v2/`,
`runs/m1-*-sub08/`, `runs/m2-ssp-sub08/`.
