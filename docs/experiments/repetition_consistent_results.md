# Repetition-Consistent Training Results

Run: `exp-repetition-consistent-res-20261206T1905Z`  
New-split run: `exp-newspllit-repconsistent-20261207T1130Z`  
Single training change: `repetition_mode="average_random"`.

## Original split

| Configuration | Top-1 | Top-5 |
| --- | ---: | ---: |
| B0 baseline | 25.15% | 56.45% |
| E2 raw | 29.55% | 62.00% |
| B0 + E5 CSLS | 36.35% | 68.95% |
| **E2 + E5 CSLS** | **38.35%** | **71.05%** |

E2 calibration selected `csls_cos_5` on validation.

## New split (seed 20261207)

| Configuration | Top-1 | Top-5 |
| --- | ---: | ---: |
| B0-new baseline | 25.90% | 56.70% |
| E2-new raw | 29.65% | 61.55% |
| B0-new + E5 CSLS | 36.40% | 69.65% |
| **E2-new + E5 CSLS** | **39.85%** | **71.00%** |

E2-new calibration selected `csls_logit_5` on validation.

## Decision

**Promoted.** E2 + E5 improves over B0 + E5 on both concept splits:

- Original: +2.00 Top-1 / +2.10 Top-5
- New: +3.45 Top-1 / +1.35 Top-5
- Pairing shuffle for E2-new + E5: 0.60% Top-1 / 2.55% Top-5
- The raw E2 model also improves over raw baseline on both splits.

Limitation: the raw E2 validation mean is lower than the baseline validation mean
(20.80% vs 21.80% on the original split). The promotion rests on the consistent
test improvement across two splits plus the calibration controls, not on a
validation-mean win. Report this honestly.
