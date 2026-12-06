# Repetition-Count Results (Phase 0)

Run: `exp-repetition-curve-20261206T1320Z`  
Baseline run: `baseline-atms-all-1gpu-20261206T1010Z`  
Scope: frozen final models; no training or fine-tuning. The only variable is the
number of test repetitions averaged.

## Cohort curve

| r | Top-1 mean +/- std | Top-5 mean +/- std | Top-1 relative to r=80 |
| ---: | ---: | ---: | ---: |
| 1 | 8.32% +/- 1.97 | 24.70% +/- 4.77 | 33.1% |
| 2 | 12.21% +/- 3.18 | 33.49% +/- 5.38 | 48.6% |
| 5 | 17.92% +/- 4.60 | 44.02% +/- 7.42 | 71.3% |
| 10 | 20.96% +/- 5.66 | 49.82% +/- 7.47 | 83.3% |
| 20 | 23.29% +/- 5.30 | 53.43% +/- 7.24 | 92.6% |
| 40 | 24.54% +/- 5.44 | 55.34% +/- 7.28 | 97.6% |
| 80 | 25.15% +/- 5.99 | 56.45% +/- 7.34 | 100% |

Each `r < 80` value is the mean over five random nested repetition subsets per
subject; the std is the sample standard deviation across the ten subject means.
`r=80` is the full-evidence reference.

## Interpretation

- Single-trial retrieval is much weaker: 8.32% Top-1 / 24.70% Top-5.
- **20 repetitions** retain **92.6% of the 80-repetition Top-1** and **94.6% of
  the 80-repetition Top-5** at the cohort level.
- **40 repetitions** are close to saturation: 97.6% Top-1 and 98.0% Top-5.
- The cohort result does not hold for every subject. The per-subject 95%
  thresholds range from 10 to 80 repetitions, so a single deployment choice
  should be reported together with subject-level variation.

## Pairing control

At `r=80`, permuting the EEG query rows relative to the gallery labels produced
Top-1 between 0.0% and 1.0% and Top-5 between 1.5% and 4.0% across subjects,
consistent with chance. This supports the interpretation that the retrieval
scores depend on the learned EEG-image pairing.

## Decision

For the next training-side study, use **r=20** as the efficiency reference and
**r=40** as the conservative reference. Keep `r=80` as the full-evidence
baseline. All three should be reported; do not select a repetition count using
the test set.

Artifacts: `runs/exp-repetition-curve-20261206T1320Z/summary.md`,
`summary.json`, and `per_subject.csv` under the AFS project root.
