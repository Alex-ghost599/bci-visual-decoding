# Experiment Registry

Only experiments that can enter the course submission are listed here. The
fixed-40/no-clipping diagnostic control is tracked separately under
`_local/agents/control/` and AFS `control/`; it is not part of this registry.

Status vocabulary: `planned`, `running`, `done`, `promoted`, `rejected`,
`negative`.

| ID | Status | Question | Single change | Run / artifact | Decision |
| --- | --- | --- | --- | --- | --- |
| B0 | done | Reproduce ATM-S on THINGS-EEG2 with the course-compliant protocol | Baseline | `baseline-atms-all-1gpu-20261206T1010Z`; `b0-split2-20261207` | Reference split 1: raw 25.15 / 56.50; inductive 37.25 / 69.75; transductive 47.20 / 75.30. Split 2: raw 25.90 / 56.70; inductive 38.50 / 71.35; transductive 48.50 / 77.80 |
| E0 | done | How many test repetitions are needed? | Test repetition count only; frozen models | `exp-repetition-curve-20261206T1320Z` | Supporting efficiency result: 20 reps retain 92.6% Top-1 / 94.6% Top-5; 40 reps near saturation; per-subject range 10-80 |
| E1 | rejected | Does aggregation in embedding or logit space beat waveform averaging? | Inference aggregation only; frozen models | `exp-aggregation-20261206T1340Z` | Exploratory test gain (+3.35 Top-1 at r=80) not promoted |
| E1v | done | Does embedding aggregation beat waveform on held-out validation concepts? | Frozen selection checkpoints + 200 held-out concepts | `exp-aggregation-validation-20261206T1355Z` | Mixed: Top-1 20.55% vs 21.80%, Top-5 47.50% vs 46.45%; E1 remains rejected |
| E2 | superseded | Does repetition-consistent training improve retrieval? | Training repetition sampling/averaging only | `exp-repetition-consistent-res-20261206T1905Z`; `exp-newspllit-repconsistent-20261207T1130Z` | Superseded: strict 10-fold validation 17.96 / 43.09; strict rerun raw 23.50 / 61.50, inductive 29.50 / 66.00; old E2+E5 gain did not survive the three-column protocol |
| E3 | negative | Do predefined channel subsets preserve retrieval? | Channel subset only | `exp-channels-posterior24-20261206`, `visual17`, `occipital8` | Raw and +E5 all below E5; rejected |
| E4 | negative | Does a shorter predefined time window help? | Time-window masking only | `exp-time-early/mid/late-20261206` | Raw and +E5 all below E5; rejected |
| E8 | negative | Does Gaussian EEG noise during training improve retrieval? | Gaussian noise only | `exp-gaussian-noise-20261207T0810Z` | Raw 25.75% / 56.35%; E8+E5 38.20% / 71.35% split 1, 36.45% / 69.20% split 2 vs B0+E5 36.40% / 69.65%; not confirmed |
| E7 | negative | Does channel dropout during training improve retrieval? | Channel dropout only | `exp-channel-dropout-20261207T0740Z` | Raw 24.80% / 55.60%; E7+E5 36.25% / 69.05%, tie with E5; not better |
| E6 | negative | Does multi-positive image contrastive training improve retrieval? | Same-image repetitions treated as positives | `exp-multipos-20261207T0730Z` | Raw 23.40% / 54.15%; E6+E5 34.60% / 66.05%, both below B0/E5; rejected |
| E5 | component | Can similarity calibration improve retrieval? | Inference calibration only | `exp-calibration-cpu-20261206T1830Z`; `exp-newspllit-baseline-cal-gpu-20261207T0920Z` | Transductive component: B0+E5 36.35 / 68.95; inductive calibration on B0 reaches 37.25 / 69.75 without test-batch statistics; kept as calibration component, not a separate promotion |

| T1a | negative | Does modern contrastive recipe help? | L2, exp temperature, unique-image batches, warmup/cosine | `t1a-r4-sub08` | Sub-08 40.50 / 74.50; T1b/T1d/T2 better |
| T1b | negative | Add normalized MSE auxiliary loss | MSE weight 0.1 | `t1b-r4-sub08` | Sub-08 40.50 / 75.00; full-10 stopped when superseded |
| T1c | negative | Larger batch 1024 | batch size only | `t1c-r4-sub08` | Sub-08 38.00 / 68.50; worse |
| T1d | component | Add E2 repetition averaging to T1b | E2 averaging only | `t1d-r4-sub08` | Sub-08 46.50 / 77.50 |
| T2 | component | Fix subject-token/channel truncation in T1d | one slice fix | `t2e2-full-20261207`; `step1-t2e2-v2c` | Raw 38.60 / 71.65; inductive 47.80 / 79.55; best single-subject recipe; superseded by J1 |
| M1 | negative | Lightweight EEGProject encoder | architecture only | `m1-linear-sub08`, `m1-conv-sub08` | Sub-08 38.00/72.00 and 31.00/71.00; below T2 |
| M2 | negative | Shared semantic projection | image projection head | `m2-ssp-sub08` | Val 25.50/55.60, Test 50.00/81.50; below T2e2 validation; rejected |
| J1 | promoted | Joint 10-subject pretraining + fine-tuning with shared split | joint training + subject adapters | `j1-full-20261207`; `j1-full-cal`; `j1-split2-20261207`; `j1-split2-cal` | Split 1 selection val 25.26 / 55.36; test raw 42.50 / 74.85; inductive 50.80 / 82.40; transductive 63.50 / 87.30. Split 2 (seed 20261207) inductive 50.85 / 81.40. Shared split audit passes; new best, stable across two concept splits |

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
