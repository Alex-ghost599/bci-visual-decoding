# New-Split Confirmation Results

The original split used seed `20261205`; the confirmation split used
`20261207`. The test set, gallery, labels, preprocessing, and test repetitions
were unchanged.

## Headline comparison

| Split | Configuration | Top-1 | Top-5 |
| --- | --- | ---: | ---: |
| original | B0 baseline | 25.15% | 56.45% |
| original | B0 + E5 CSLS | 36.35% | 68.95% |
| original | E8 Gaussian raw | 25.75% | 56.35% |
| original | E8 Gaussian + E5 CSLS | **38.20%** | **71.35%** |
| new | B0 baseline | 25.90% | 56.70% |
| new | B0 + E5 CSLS | **36.40%** | **69.65%** |
| new | E8 Gaussian raw | 25.35% | 56.45% |
| new | E8 Gaussian + E5 CSLS | 36.45% | 69.20% |

## Decision

The E8 + E5 combination gained **+1.85 Top-1 / +2.40 Top-5** over E5 on the
original split, but on the new split it gained only **+0.05 Top-1** and lost
**-0.45 Top-5** relative to B0 + E5. The apparent advantage is therefore
split-dependent and is **not confirmed**.

The robust result is the E5 CSLS family itself:

- B0 + E5: 36.35% / 68.95% on split 1 and 36.40% / 69.65% on split 2.
- E5 is inference-only; it does not require retraining.
- The exact calibration choice differs by validation split
  (`csls_logit_5` on split 1, `csls_cos_10` on split 2), so the report should
  describe the CSLS family and state that `k` is validation-selected per split.

## Training schemes on the fixed split

| Scheme | Raw Top-1/5 | With E5 | Verdict |
| --- | ---: | ---: | --- |
| E2 repetition-consistent | 29.55 / 62.00 | not run | validation lower; not promoted |
| E6 multi-positive | 23.40 / 54.15 | 34.60 / 66.05 | below B0/E5 |
| E7 channel dropout | 24.80 / 55.60 | 36.25 / 69.05 | tie with E5, not better |
| E8 Gaussian noise | 25.75 / 56.35 | 38.20 / 71.35 | not confirmed on new split |

No training-side scheme produced a robust improvement over E5.

## Artifacts

- New-split baseline: `runs/exp-newspllit-baseline-20261207T0815Z/`
- New-split Gaussian: `runs/exp-newspllit-gaussian-20261207T0815Z/`
- New-split baseline calibration: `runs/exp-newspllit-baseline-cal-gpu-20261207T0920Z/`
- New-split Gaussian calibration: `runs/exp-newspllit-gaussian-cal-gpu-20261207T0940Z/`
