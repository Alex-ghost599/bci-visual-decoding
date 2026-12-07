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
| new | E2 repetition-consistent raw | 29.65% | 61.55% |
| new | **E2 repetition-consistent + E5 CSLS** | **39.85%** | **71.00%** |

## Decision

The E8 + E5 combination gained **+1.85 Top-1 / +2.40 Top-5** over E5 on the
original split, but on the new split it gained only **+0.05 Top-1** and lost
**-0.45 Top-5** relative to B0 + E5. The apparent advantage is split-dependent
and **not confirmed**.

The E2 + E5 combination is confirmed on both splits:

- Original: **38.35% / 71.05%**, +2.00 Top-1 / +2.10 Top-5 over B0 + E5.
- New: **39.85% / 71.00%**, +3.45 Top-1 / +1.35 Top-5 over B0-new + E5.
- New-split E2 raw is 29.65% / 61.55%.
- New-split pairing shuffle for E2 + E5 is 0.60% / 2.55%, near chance.

The exact CSLS variant differs by validation split (`csls_cos_5` vs
`csls_logit_5` on E2), so report the CSLS family with validation-selected `k`,
not one fixed variant.

## Training schemes on the fixed split

| Scheme | Raw Top-1/5 | With E5 | Verdict |
| --- | ---: | ---: | --- |
| E2 repetition-consistent | 29.55 / 62.00 | **38.35 / 71.05** | **Promoted and confirmed on both splits** |
| E6 multi-positive | 23.40 / 54.15 | 34.60 / 66.05 | Below B0/E5 |
| E7 channel dropout | 24.80 / 55.60 | 36.25 / 69.05 | Tie with E5, not better |
| E8 Gaussian noise | 25.75 / 56.35 | 38.20 / 71.35 split 1; 36.45 / 69.20 split 2 | Not confirmed |

E2 + E5 is the selected training-side result. The earlier contradictory E2 row
and "no training-side scheme" conclusion have been removed.

## Artifacts

- New-split baseline: `runs/exp-newspllit-baseline-20261207T0815Z/`
- New-split Gaussian: `runs/exp-newspllit-gaussian-20261207T0815Z/`
- New-split baseline calibration: `runs/exp-newspllit-baseline-cal-gpu-20261207T0920Z/`
- New-split Gaussian calibration: `runs/exp-newspllit-gaussian-cal-gpu-20261207T0940Z/`
