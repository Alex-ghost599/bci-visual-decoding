# D1: does masked-EEG test-time training help a new subject?

**Question.** A model is trained on 9 subjects and never sees the 10th. Can
self-supervised updates on the new subject's *unlabelled* EEG improve retrieval
for that subject?

**Setup** (`configs/experiments/d1_ttt_alignment.json`, `src/bci/adapt/ttt_diagnostic.py`)
- Leave one subject out, all 10 folds.
- **Stage A.** A subject-agnostic T2e2 encoder is trained on the 9 training subjects with
  `clip + masked reconstruction`. The epoch is selected on the training subjects' validation
  concepts only.
- **Stage B.** The encoder is frozen; only a zero-initialised 63×63 spatial adapter is updated
  for 64 SGD steps.
- **Conditions:**
  - `recon`: masked reconstruction on the new subject's unlabelled trials (plain test-time training);
  - `recon_wrong`: the same on a training subject's trials (control);
  - `oracle`: the retrieval loss with the new subject's labels (adapter capacity, not a method).
- **Metrics.**
  - Validation: 200-way retrieval on 200 held-out concepts, 10 folds, 2,000 queries, 4-repetition averages.
  - ρ is the gradient cosine between the two losses with respect to the adapter.
  - β is the transfer slope, ΔL_ret / ΔL_rec.
  - Test numbers (80-repetition averages) are descriptive only.

## Results (10 folds, mean; ± is the SD across subjects)

| Condition | lr | Val Top-1 step 0 → 64 | Val Top-5 | ρ step 0 → 64 | β (median) | Folds improved | Test Top-1 (descr.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| recon | 0.01 | 7.80 → 7.84 ± 1.87 | 24.26 → 24.18 | +0.005 → +0.001 | −0.08 | 4/10 | 10.9 → 10.9 |
| recon | 0.1 | 7.80 → 7.54 ± 2.26 | 24.26 → 23.58 | +0.005 → −0.036 | −0.18 | 4/10 | 10.9 → 10.4 |
| recon | 1.0 | 7.80 → 0.93 ± 0.22 | 24.26 → 5.17 | +0.005 → −0.131 | −1.43 | 0/10 | 10.9 → 1.5 |
| recon_wrong | 0.1 | 7.80 → 7.44 ± 2.28 | 24.26 → 23.34 | +0.005 → −0.030 | −0.23 | 4/10 | 10.9 → 10.3 |
| oracle | 0.01 | 7.80 → 9.50 ± 1.85 | 24.26 → 28.11 | +0.005 → +0.009 | n/a | 10/10 | 10.9 → 13.6 |
| oracle | 0.1 | 7.80 → 11.76 ± 2.00 | 24.26 → 33.06 | +0.005 → −0.000 | n/a | 10/10 | 10.9 → 17.7 |

The oracle's β is undefined in practice: its reconstruction loss barely changes,
so the slope divides by about zero.

## Findings

1. **Plain masked-reconstruction test-time training does not help a new subject.**
   - At the start, ρ ≈ 0. As the adapter fits reconstruction, ρ turns negative.
   - Reconstruction loss falls 0.72 → 0.05 while retrieval collapses to near chance (0.9%).
   - β < 0 in every fold. The PrimeTTT paper's untrained baseline had a weak but positive slope (0.24); ours goes the wrong way.
2. **The new subject's own data is no better than another subject's.** `recon_wrong`
   matches `recon`, so the objective captures nothing subject-specific that matters for retrieval.
3. **The adapter has room to improve.** With labels, the same 63×63 adapter adds
   +3.96 Top-1 and +8.8 Top-5 on validation, on every fold.
4. **The cross-subject gap is large.** New-subject zero-shot validation Top-1 is 7.8%.
   Same-subject T2e2 validation is about 23–32% (`t1_t2_results.md`).

**Interpretation.** Most EEG variance is background activity and artifacts, so
reconstructing the raw signal mostly models noise. That motivates:
- inner objectives in latent space (`latent_mask`) and stimulus-equivalence
  objectives (`equivalence`) in `src/metaalign/inner.py`;
- meta-learning the adaptation so the inner objective pulls the same way as
  retrieval (PrimeTTT-style), with ρ/β as the go/no-go diagnostic.

Gate G1 (`docs/research/plan_minimal.md`) passes on its first branch: plain
test-time training is ineffective, so continue to meta-learning.

Artifacts: `/workspace/data/bci/runs/d1-ttt-alignment/fold-sub-*/{stageA_done,stageB}.json`.
