# Step 1: T1/T2 Results

## Sub-08 quick screen

| Recipe | Val 10-fold | Raw test | Notes |
| --- | ---: | ---: | --- |
| T1a batch512 | 30.40 / 65.20 | 40.50 / 74.50 | L2 + exp temperature + unique-image batches + warmup/cosine |
| T1b batch512 + MSE | **30.45 / 65.60** | 40.50 / 75.00 | best T1 without E2 |
| T1c batch1024 | 28.80 / 62.00 | 38.00 / 68.50 | larger batch did not help |
| T1d T1b + E2 averaging | 32.00 / 64.65 | **46.50 / 77.50** | E2 adds a large raw gain |
| T2 T1d + token-fix | **32.35 / 66.45** | **50.50 / 80.50** | best sub-08 recipe |

## Full 10-subject T2 (T1d + token fix)

Run `t2e2-full-20261207`, raw test **38.50% / 71.65%**.

Three-column evaluation (`step1-t2e2-v2b`):

| Column | Validation | Test |
| --- | ---: | ---: |
| Inductive Raw | — | 38.60 / 71.65 |
| Inductive Calibrated | 25.21 / 53.97 | **47.95 / 79.60** |
| Transductive Calibrated [TRANSDUCTIVE] | 27.44 / 55.99 | **58.95 / 85.10** |

The inductive result improves over B0 inductive (36.70 / 69.75) by
**+11.25 Top-1 / +9.85 Top-5** on test, while validation also improves over B0
(25.21 / 53.97 vs 23.48 / 51.81). Pairing shuffle is near chance.

T1b full-10 was stopped after partial progress once T1d/T2 superseded it; the
partial run is not reported as a full result.
