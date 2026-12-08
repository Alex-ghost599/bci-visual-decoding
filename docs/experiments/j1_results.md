# Step 3 J1: Shared-Split Joint Training

## Compliance

J1 uses `protocol.shared_split = true`: every subject uses the same 200
validation concepts and the same 1,454 training concepts. The split seed is
`20261205`; there is no `subject_index` offset. An audit on the actual split
returns:

- all ten `val_concepts` arrays are element-wise equal;
- all ten `train_concepts` arrays are element-wise equal;
- `train_concepts ∩ val_concepts = 0`;
- 1,454 training concepts and 200 validation concepts.

The unit test `test_shared_split_is_identical_across_subjects` enforces the same
properties. This prevents concept leakage across subjects during joint training.

Memory safety: the ten training arrays are stored as `float16` in the joint
dataset (about 21 GB total) and converted to `float32` per sampled item. The
training process also keeps the `float32` arrays used by validation/fine-tuning;
the ACP node had sufficient memory and the full run completed without OOM.

## Architecture and training

The backbone is T2e2:

- ATMS with `strip_subject_token = true`;
- L2-normalized contrastive features and `exp()` temperature clamping;
- unique-image batches with repeated batch budget;
- warmup + cosine learning-rate schedule;
- normalized MSE auxiliary loss;
- E2 random 1--4 repetition averaging.

J1 adds a zero-initialized per-subject residual spatial adapter,
`x + sub_proj[s](x)`, plus the existing subject embedding. At initialization the
adapter is exactly the T2e2 function.

Selection:

1. Joint training on the ten subjects' 1,454 shared training concepts for up to
   20 epochs; the best joint validation epoch was **20** (19.76 / 48.13).
2. Per-subject fine-tuning from that joint checkpoint with `lr = 1e-4`, up to 8
   epochs and patience 4. Selected fine-tune epochs were 6, 5, 8, 8, 7, 8, 7, 8,
   8, 7 for sub-01 through sub-10.

Final:

1. Re-run joint training on all 1,654 concepts for the selected 20 epochs.
2. Fine-tune each subject for its selected fine-tune epoch on all 1,654
   concepts; epoch 0 would retain the joint model, but no subject selected 0.
3. Evaluate the official 200-way test once per subject.

## Results

Ten-subject means (sample standard deviation across subjects):

| Column | Selection validation (10-fold) | Test (200-way) |
| --- | ---: | ---: |
| Inductive Raw | 25.26 / 55.36 | **42.50 / 74.85** |
| Inductive Calibrated | 29.55 / 60.53 | **50.80 / 82.40** |
| Transductive Calibrated [TRANSDUCTIVE (batch test-time)] | — | **63.50 / 87.30** |

The calibration table uses the fixed strict leave-one-fold-out validation
reference. Inductive Calibrated selected `ind_csls_50` or `ind_csls_l2_50` per
subject; the transductive column selected `trans_dual_0.5_3` or
`trans_dual_0.5_5` per subject.

Pairing shuffle control after calibration: inductive **0.50 / 2.15**, transductive
**0.65 / 2.15**; both are near the 0.50 / 2.50 chance level.

## Second split robustness (seed 20261207)

The same J1 architecture and recipe were rerun from scratch with
`protocol.seed = 20261207` and `shared_split = true`. The split has 1,454
training and 200 validation concepts; the ten subjects share both arrays and the
train/validation intersection is zero.

| Column | Split 20261205 | Split 20261207 |
| --- | ---: | ---: |
| Inductive Raw | 42.50 / 74.85 | 40.15 / 72.90 |
| Inductive Calibrated | 50.80 / 82.40 | 50.85 / 81.40 |
| Transductive Calibrated [TRANSDUCTIVE] | 63.50 / 87.30 | 61.20 / 86.70 |
| Validation raw | 25.26 / 55.36 | 24.81 / 55.99 |
| Validation calibrated (`ind_csls_50`) | 29.55 / 60.53 | 30.79 / 61.55 |
| B0 raw reference | 25.15 / 56.50 | 25.90 / 56.70 (per-subject split) |
| B0 inductive reference | 37.25 / 69.75 | 38.50 / 71.35 (per-subject split) |

On split 2, J1 beats the B0 rerun by **+14.25 / +16.20** raw,
**+12.35 / +10.05** inductive, and **+12.70 / +8.90** transductive. The B0
rerun uses the original per-subject concept split rather than J1's shared
split; its purpose is a split-difficulty reference, not an exact split-matched
control.

The calibrated test Top-1 changes by +0.05 across splits and Top-5 by -1.00;
the inductive result is stable. Raw Top-1 drops by 2.35 and transductive Top-1
by 2.30 on the second split. Both splits still beat the B0 reference by a wide
margin. Pairing shuffle on split 2 is 0.45 / 2.30 inductive and 0.55 / 2.25
transductive.

## Comparison with T2e2

| Metric | T2e2 | J1 | J1 - T2e2 |
| --- | ---: | ---: | ---: |
| Validation raw | 22.66 / 50.26 | 25.26 / 55.36 | +2.60 / +5.30 |
| Validation calibrated (`ind_csls_50`) | 24.98 / 53.84 | 29.55 / 60.53 | +4.57 / +6.45 |
| Test raw | 38.60 / 71.65 | 42.50 / 74.85 | +3.90 / +3.20 |
| Test inductive calibrated | 47.80 / 79.55 | 50.80 / 82.40 | +3.00 / +2.85 |
| Test transductive [TRANSDUCTIVE] | 58.95 / 85.10 | 63.50 / 87.30 | +4.55 / +2.20 |

The selection-stage epoch metric for J1 (25.26 / 55.36) is a near-tie with
T2e2's training-time 10-fold mean (25.21 / 53.97): +0.05 Top-1, +1.39 Top-5.
The stronger evidence is the calibrated validation (+4.57 / +6.45) and the
independent test set (+3.90 / +3.20 raw; +3.00 / +2.85 calibrated).

## Failure analysis

The J1 split-1 final models were re-scored on the official test set
(`runs/j1-full-cal/failure_analysis.json`, 2,000 subject-image pairs):

- Top-1 correct: 850 / 2,000 (42.50%)
- Top-5 correct: 1,497 / 2,000 (74.85%)
- Top-5 failures: 503
- Near misses (rank 2--5): 647

The most frequent all-subject Top-5 failures were concepts such as
`00130_paperweight`, `00020_bottle_opener`, `00070_eel`, `00122_okra`,
`00097_hummingbird`, and `00149_recorder` (10 failures each across the ten
subjects). Examples of gross errors include banana predicted as table (rank 13),
baseball bat predicted as glove (rank 21), and basil predicted as glove (rank
16). The pattern is consistent with fine-grained object/scene confusion rather
than a label-order failure; the full per-pair list is in the JSON artifact.

## Time cost

On one A100-class worker, the full J1 training and final evaluation took roughly
45 minutes in `j1-full-20261207`; the three-column calibration evaluation took
roughly 15 minutes. DINOv2 feature extraction over 16,740 images took about 5
minutes; three-level blurred CLIP extraction took about 8 minutes.

## Decision

J1 is promoted as the new best full-10 result. T2e2 remains the best
single-subject recipe and the backbone of J1.

The two-split rerun changes the split seed, not the training seed; both runs use
the same initialization and training seed. The claim is therefore "stable across
two concept splits under the fixed training seed", not a multi-seed training
variance estimate.

Artifacts: `runs/j1-full-20261207/`, `runs/j1-full-cal/`,
`configs/experiments/j1_shared_joint.json`, `src/bci/train_joint.py`.
