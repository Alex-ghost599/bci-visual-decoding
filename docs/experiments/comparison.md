# Optimization Comparison and Selected Contribution

This note compares the experiments that produced usable, auditable evidence
against the course-compliant baseline. The fixed-40/no-clipping diagnostic run is
excluded by design and is not part of this comparison.

## Baseline

Run `baseline-atms-all-1gpu-20261206T1010Z`, 10 subjects:

- Top-1: **25.15% +/- 5.99**
- Top-5: **56.45% +/- 7.34**
- 200-way test gallery, 80 test repetitions averaged per image, exact-image
  concept-disjoint validation and one final test evaluation.

## Comparison of attempted optimizations

| Scheme | What changed | Test evidence | Validation evidence | Decision |
| --- | --- | --- | --- | --- |
| B0 baseline | None | 25.15% / 56.45% | 21.80% / 46.45% on the 200-concept, 4-repetition validation check | Reference |
| E0 repetition efficiency | Test repetition count only; frozen models | 20 reps: **23.29% / 53.43%**; 40 reps: 24.54% / 55.34%; 80 reps: 25.15% / 56.45% | Not a model-selection experiment; all r values are reported and the pairing shuffle is near chance | **Selected contribution**: 20 reps retain 92.6% Top-1 / 94.6% Top-5 of the 80-rep score |
| E1 inference aggregation | Mean embeddings/logits instead of mean waveform; frozen models | 80 reps: **28.50% / 59.10%**, a +3.35 Top-1 exploratory gain | At r=4, embedding 20.55% / 47.50% vs waveform 21.80% / 46.45% | **Rejected**: test gain did not survive held-out validation |
| E2 repetition-consistent training | Random 1-4 repetition average during training; one factor only | Not completed | Same protocol designed; spot submission blocked by cluster capacity | No claim yet |
| E3 channel subsets | Predefined posterior24 / visual17 / occipital8; one factor only | Not completed | Predefined before test; configs and sweep ready | No claim yet |

## Selected contribution

The validated contribution is the **repetition-efficiency protocol**:

- Reducing test averaging from 80 to **20 repetitions** keeps **92.6% of the
  Top-1** and **94.6% of the Top-5** at the cohort level.
- **40 repetitions** are close to saturation (97.6% Top-1 / 98.0% Top-5).
- A single repetition drops to **8.32% Top-1 / 24.70% Top-5**, which quantifies
  why the averaging budget matters.
- The result is not uniform across subjects: the smallest count reaching 95% of
  the 80-repetition score ranges from 10 to 80. The report must show per-subject
  thresholds rather than claiming that 20 is universally sufficient.
- The pairing shuffle is near chance, and the analysis uses frozen checkpoints
  with the same gallery, labels, preprocessing, and five nested repetition
  subsets.

This is an evidence-cost contribution, not a claim of a higher model accuracy.
It is directly aligned with the course's suggested "reduce repetition averaging"
research cut and with practical BCI collection cost.

## Why E1 was not promoted

The final-model test result looked strong, but the selection-stage validation
check was mixed. Using the final checkpoints and the 80-repetition test set to
select the aggregation rule would be test leakage. The honest decision is to keep
E1 as a negative/mixed exploratory result.

## Work not completed

E2 and E3 are implemented and have plans/configs, but the cluster had no free GPU
capacity during the observation window. No result is fabricated for them. The
spot supervisor for E2 is retained so a future free slot can resume the same run
ID without redoing completed subjects.

## Reproduce the selected result

```bash
BCI_ROOT=/data/afs/<account>/bci \
PYTHONPATH=src python -m bci.evaluate_repetitions \
  --config configs/experiments/repetition_curve.json \
  --baseline-run /data/afs/<account>/bci/runs/baseline-atms-all-1gpu-20261206T1010Z \
  --output-dir exp-repetition-curve-reproduction
```

Artifacts for the reported run: `runs/exp-repetition-curve-20261206T1320Z/`.
