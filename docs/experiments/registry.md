# Experiment Registry

Only experiments that can enter the course submission are listed here. The
fixed-40/no-clipping diagnostic control is tracked separately under
`_local/agents/control/` and AFS `control/`; it is not part of this registry.

Status vocabulary: `planned`, `running`, `done`, `promoted`, `rejected`,
`negative`.

| ID | Status | Question | Single change | Run / artifact | Decision |
| --- | --- | --- | --- | --- | --- |
| B0 | done | Reproduce ATM-S on THINGS-EEG2 with the course-compliant protocol | Baseline | `baseline-atms-all-1gpu-20261206T1010Z` | Reference for all comparisons: Top-1 25.15% +/- 5.99, Top-5 56.45% +/- 7.34 |
| E0 | done | How many test repetitions are needed? | Test repetition count only; frozen models | `exp-repetition-curve-20261206T1320Z` | Supporting efficiency result: 20 reps retain 92.6% Top-1 / 94.6% Top-5; 40 reps near saturation; per-subject range 10-80 |
| E1 | rejected | Does aggregation in embedding or logit space beat waveform averaging? | Inference aggregation only; frozen models | `exp-aggregation-20261206T1340Z` | Exploratory test gain (+3.35 Top-1 at r=80) not promoted |
| E1v | done | Does embedding aggregation beat waveform on held-out validation concepts? | Frozen selection checkpoints + 200 held-out concepts | `exp-aggregation-validation-20261206T1355Z` | Mixed: Top-1 20.55% vs 21.80%, Top-5 47.50% vs 46.45%; E1 remains rejected |
| E2 | negative | Does repetition-consistent training improve low-repetition retrieval? | Training repetition sampling/averaging only | `exp-repetition-consistent-res-20261206T1905Z` | Test 29.55% / 62.00% but validation 20.80% / 42.85% vs baseline 21.80% / 46.40%; not promoted |
| E3 | negative | Do predefined channel subsets preserve retrieval? | Channel subset only | `exp-channels-posterior24-20261206`, `visual17`, `occipital8` | All below baseline: 24.75 / 24.50 / 20.00 Top-1; rejected |
| E4 | negative | Does a shorter predefined time window help? | Time-window masking only | `exp-time-early/mid/late-20261206` | All below baseline; early 23.00, mid 22.40, late 2.20 Top-1; rejected |
| E8 | negative | Does Gaussian EEG noise during training improve retrieval? | Gaussian noise only | `exp-gaussian-noise-20261207T0810Z` | Raw 25.75% / 56.35%; E8+E5 38.20% / 71.35% on split 1, but 36.45% / 69.20% vs B0+E5 36.40% / 69.65% on split 2; not confirmed |
| E7 | negative | Does channel dropout during training improve retrieval? | Channel dropout only | `exp-channel-dropout-20261207T0740Z` | Raw 24.80% / 55.60%; E7+E5 36.25% / 69.05%, tie with E5; not better |
| E6 | negative | Does multi-positive image contrastive training improve retrieval? | Same-image repetitions treated as positives | `exp-multipos-20261207T0730Z` | Raw 23.40% / 54.15%; E6+E5 34.60% / 66.05%, both below B0/E5; rejected |
| E5 | promoted | Can similarity calibration improve retrieval? | Inference calibration only | `exp-calibration-cpu-20261206T1830Z`; new split `exp-newspllit-baseline-cal-gpu-20261207T0920Z` | **Selected contribution**: CSLS family; split 1 36.35% / 68.95%, split 2 36.40% / 69.65%; all subjects improve; shuffle near chance |

## Promotion rule

A candidate is promoted only if:

1. it beats or matches baseline under the same gallery, labels, repetitions, and
   preprocessing;
2. the choice was supported by validation-side evidence, not test results;
3. the pairing shuffle control is near chance;
4. the gain survives per-subject reporting and a second seed or a predefined
   robustness check.

Negative results stay in the registry and in the report. They are useful
evidence, not failures to hide.
