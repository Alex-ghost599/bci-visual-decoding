# Experiment Registry

Only experiments that can enter the course submission are listed here. The
fixed-40/no-clipping diagnostic control is tracked separately under
`_local/agents/control/` and AFS `control/`; it is not part of this registry.

Status vocabulary: `planned`, `running`, `done`, `promoted`, `rejected`,
`negative`.

| ID | Status | Question | Single change | Run / artifact | Decision |
| --- | --- | --- | --- | --- | --- |
| B0 | done | Reproduce ATM-S on THINGS-EEG2 with the course-compliant protocol | Baseline | `baseline-atms-all-1gpu-20261206T1010Z` | Reference for all comparisons: Top-1 25.15% +/- 5.99, Top-5 56.45% +/- 7.34 |
| E0 | done | How many test repetitions are needed? | Test repetition count only; frozen models | `exp-repetition-curve-20261206T1320Z` | 20 repetitions retain 92.6% Top-1 / 94.6% Top-5 of the 80-repetition score; report the full curve, no test-based selection |
| E1 | running | Does aggregation in embedding or logit space beat waveform averaging? | Inference aggregation only; frozen models | `exp-aggregation-*` | Pending |
| E1v | running | Does embedding aggregation beat waveform on held-out validation concepts? | Frozen selection checkpoints + 200 held-out concepts | `exp-aggregation-validation-*` | Pending; required before E1 can be promoted |
| E2 | planned | Does repetition-consistent training improve low-repetition retrieval? | Training repetition sampling/averaging only | `exp-repetition-consistent-*` | Code/config ready; first ACP create returned `MEMBER_QUOTA_EXCEEDED`; retry after E1v/control release GPUs |
| E3 | planned | Do predefined channel subsets preserve retrieval? | Channel subset only | TBD | Predefine anatomical sets before looking at test results |
| E4 | planned | Does a shorter predefined time window help? | Time window only | TBD | Requires dynamic token-size support and a separate code review |
| E5 | planned | Does pooling subjects improve low-performing subjects? | Training data pooling only | TBD | Expensive; requires leave-one-subject-out or an explicitly stated seen-subject protocol |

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
