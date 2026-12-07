# Optimization Comparison (Three-Column Protocol)

The primary comparison is now **training + E5/inductive calibration** under the
strict three-column protocol. Inductive and transductive numbers are never
mixed.

| Configuration | Test Inductive Raw | Test Inductive Calibrated | Test Transductive [TRANSDUCTIVE] | Verdict |
| --- | ---: | ---: | ---: | --- |
| B0 | 25.15 / 56.50 | 36.70 / 69.75 | 47.20 / 75.30 | Reference |
| E2 repetition-consistent | 29.60 / 62.00 | 34.00 / 66.50 | 44.00 / 74.90 | Superseded |
| **T2e2 (T1d + token fix)** | **38.60 / 71.65** | **47.95 / 79.60** | **58.95 / 85.10** | **Selected** |
| E5 CSLS on B0 | — | — | 36.35 / 68.95 | Transductive component only |
| E8 Gaussian + CSLS | — | — | 38.20 / 71.35 split 1; 36.45 / 69.20 split 2 | Not confirmed |
| M2 shared semantic projection | residual image projector | sub-08 val 25.50/55.60; test 50.00/81.50 | — | Rejected: below T2e2 validation |
| M1 EEGProject | sub-08 38.00 / 72.00 (linear); 31.00 / 71.00 (conv) | — | — | Rejected |
| E3 channel subsets | 24.75 / 24.50 / 20.00 | 35.05 / 34.70 / 30.00 | — | Rejected |
| E4 time windows | 23.00 / 22.40 / 2.20 | 31.90 / 30.35 / 2.20 | — | Rejected |

## Selected: T2e2

T2e2 combines:

- T1 recipe: L2-normalized contrastive features, `exp()` temperature clamp,
  unique-image batches with repeated batch budget, warmup + cosine schedule, and
  normalized MSE auxiliary loss.
- E2 random 1-4 repetition averaging.
- T2 fix: retain the 63 real channel tokens and remove the prepended subject
  token before the spatial convolution.

Three-column result on 10 subjects:

| Column | Validation (10-fold) | Test |
| --- | ---: | ---: |
| Inductive Raw | — | 38.60 / 71.65 |
| Inductive Calibrated | 25.21 / 53.97 | **47.95 / 79.60** |
| Transductive Calibrated [TRANSDUCTIVE] | 27.44 / 55.99 | **58.95 / 85.10** |

Inductive test improves over B0 inductive by **+11.25 Top-1 / +9.85 Top-5**;
validation also improves (**+1.73 / +2.16**). The pairing shuffle is near
chance. The transductive Sinkhorn/Dual-Softmax column is an offline upper bound,
not the main result.

## Step 0 conclusion

B0 inductive calibrated (36.70 / 69.75) preserves essentially all of the old
transductive E5 CSLS gain (36.35 / 68.95). E2 without the new recipe does not
survive the strict protocol (34.00 / 66.50); its earlier advantage depended on
raw/transductive reporting.

## Not completed in this pass

- M2 shared semantic projection (SSP) was not implemented or evaluated.
- J1 10-subject joint pretraining/fine-tuning was not implemented or evaluated.
- T1b full-10 was stopped after partial progress once T1d/T2 superseded it.
- No results are claimed for M2 or J1.

Artifacts: `runs/t2e2-full-20261207/`, `runs/step1-t2e2-v2b/`,
`runs/step0-b0-v2/`, `runs/step0-e2-v2/`, `runs/m1-*-sub08/`.
