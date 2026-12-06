# Repetition-Consistent Training Results

Run: `exp-repetition-consistent-res-20261206T1905Z`  
Baseline: `baseline-atms-all-1gpu-20261206T1010Z`  
Single change: `repetition_mode="average_random"`.

## Results

| Split | E2 | Baseline |
| --- | ---: | ---: |
| Validation Top-1 | 20.80% | 21.80% |
| Validation Top-5 | 42.85% | 46.40% |
| Test Top-1 | **29.55%** | 25.15% |
| Test Top-5 | **62.00%** | 56.45% |

Test per subject: 23.5, 23.0, 33.5, 31.5, 23.0, 29.0, 32.5, 38.5, 24.0,
37.0 Top-1. The test mean improves, but the validation mean is lower than the
baseline.

## Decision

**Not promoted.** The test gain is not supported by the selection-side
validation result, so promoting E2 would repeat the E1 mistake of choosing a
method from test data. It remains an exploratory/mixed training-side result.

If reported, state explicitly that the method improved one test run but did not
improve the held-out validation mean.
