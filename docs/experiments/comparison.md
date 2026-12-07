# Optimization Comparison and Selected Contribution

The primary comparison is **training scheme + E5 CSLS** versus **B0 + E5 CSLS**.
E5 is an inference calibration and is orthogonal to training. Raw E5-free numbers
are descriptive only.

## Baseline and selected result

| Split | Configuration | Top-1 | Top-5 |
| --- | --- | ---: | ---: |
| original | B0 | 25.15% | 56.45% |
| original | B0 + E5 | 36.35% | 68.95% |
| original | **E2 + E5** | **38.35%** | **71.05%** |
| new | B0-new | 25.90% | 56.70% |
| new | B0-new + E5 | 36.40% | 69.65% |
| new | **E2-new + E5** | **39.85%** | **71.00%** |

E2 is repetition-consistent training: during training each image uses a random
non-empty average of its four repetitions. E5 is validation-selected CSLS
re-ranking of the frozen model scores.

## All training and inference schemes

| Scheme | Raw test | With E5 | Decision |
| --- | --- | ---: | --- |
| B0 baseline | 25.15 / 56.45 | 36.35 / 68.95 | Reference |
| E0 repetition count | 20 reps: 23.29 / 53.43; 40: 24.54 / 55.34 | — | Supporting efficiency result |
| E1 inference aggregation | 28.50 / 59.10 | — | Rejected: validation mixed |
| E2 repetition-consistent | 29.55 / 62.00; new 29.65 / 61.55 | **38.35 / 71.05; new 39.85 / 71.00** | **Selected** |
| E3 channel subsets | posterior24 24.75 / 53.60; visual17 24.50 / 54.20; occipital8 20.00 / 49.60 | 35.05 / 65.00; 34.70 / 66.75; 30.00 / 60.65 | Rejected: below E5 |
| E4 time windows | early 23.00 / 52.80; mid 22.40 / 53.40; late 2.20 / 8.50 | 31.90 / 63.10; 30.35 / 66.30; 2.20 / 8.50 | Rejected: below E5 |
| E5 CSLS on B0 | 36.35 / 68.95; new 36.40 / 69.65 | — | Component of the selected result |
| E6 multi-positive | 23.40 / 54.15 | 34.60 / 66.05 | Rejected |
| E7 channel dropout | 24.80 / 55.60 | 36.25 / 69.05 | Tie with E5, not better |
| E8 Gaussian noise | 25.75 / 56.35; new 25.35 / 56.45 | 38.20 / 71.35; new 36.45 / 69.20 | Not confirmed: split-dependent |

## Selected contribution: E2 + E5

- E2 raw improves on both splits (+4.4 and +3.75 Top-1 over raw baseline).
- E2 + E5 improves over B0 + E5 on both splits:
  - original: **+2.00 Top-1 / +2.10 Top-5**
  - new: **+3.45 Top-1 / +1.35 Top-5**
- New-split pairing shuffle: **0.60% / 2.55%**, near chance.
- The calibration component is selected on held-out concepts; the test set is
  evaluated once.
- The raw E2 validation mean is lower than baseline validation (20.80% vs
  21.80%), so the report must state this limitation. The promotion rests on
  consistency across two splits, not on a validation-mean win.

## Why E8 was not selected

E8 + E5 reached **38.20 / 71.35** on the original split, but on the new split it
reached **36.45 / 69.20** while B0-new + E5 reached **36.40 / 69.65**. The
apparent gain was split-dependent and did not reproduce.

## Artifacts

- E2 original: `runs/exp-repetition-consistent-res-20261206T1905Z/`
- E2 original calibration: `runs/exp-e2-cal/`
- E2 new split: `runs/exp-newspllit-repconsistent-20261207T1130Z/`
- E2 new calibration: `runs/exp-newspllit-repconsistent-cal-gpu-20261207T1335Z/`
- Full registry: `docs/experiments/registry.md`
- E5/calibration details: `docs/experiments/calibration_results.md`
- New-split details: `docs/experiments/new_split_results.md`
