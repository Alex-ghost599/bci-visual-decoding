# Multi-Positive Training Results

Run: `exp-multipos-20261207T0730Z`  
Baseline: `baseline-atms-all-1gpu-20261206T1010Z`

## Results

| Configuration | Top-1 | Top-5 |
| --- | ---: | ---: |
| B0 baseline | 25.15% | 56.45% |
| E6 raw | 23.40% | 54.15% |
| E6 + E5 CSLS | 34.60% | 66.05% |
| B0 + E5 CSLS | **36.35%** | **68.95%** |

Validation for E6 was 22.20% / 46.30%, close to but not better than the
baseline validation. The test mean is lower, and one subject (sub-02) collapsed
to 4.50% Top-1, so the multi-positive loss is not robust across subjects.

## Decision

E6 is **not promoted**. It is retained as a negative training-side result: treating
same-image repetitions as positives did not improve the baseline or the
E5-calibrated result.
