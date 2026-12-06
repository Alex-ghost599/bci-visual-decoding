# Inference-Aggregation Experiment Plan

**Status:** rejected after the validation check. See
`docs/experiments/aggregation_results.md`.

This experiment does not retrain a model.

## Question

At a fixed test repetition budget, does aggregation in embedding space or logit
space outperform the baseline's waveform averaging?

The baseline averages EEG repetitions at the waveform level, then runs one
forward pass. That is not the only possible aggregation: one can embed each
repetition separately and average embeddings, or average the resulting similarity
logits. Because the encoder is nonlinear, these choices can differ.

## Fixed material

- Ten final checkpoints from `baseline-atms-all-1gpu-20261206T1010Z`.
- The same 200-image test gallery, labels, preprocessing, and checkpoint
  configuration as the baseline.
- The same nested repetition permutations and `r = 1,2,5,10,20,40,80`.

## Modes

| Mode | Procedure |
| --- | --- |
| waveform | Average EEG repetitions, then one model forward pass (baseline reference) |
| embedding | Forward each repetition separately, average the 1,024-d embeddings, then score |
| logits | Forward each repetition separately, compute per-repetition 200-way logits, average logits, then rank |

## Controls and reporting

- Report all three modes at every `r`; do not select a mode using test results.
- Permute query rows relative to gallery labels at `r=80` for the pairing control.
- Report per-subject values and mean +/- sample standard deviation across subjects.
- Because the final checkpoints were trained on all 1,654 concepts, this run is
  exploratory only. If a mode looks better, it must be re-checked on the
  selection-stage models and the 200 held-out validation concepts before it can
  be promoted.

## Outputs

`runs/exp-aggregation-<timestamp>/` with `summary.json`, `summary.md`, and
`per_subject.csv`. Code: `src/bci/evaluate_aggregation.py`.
