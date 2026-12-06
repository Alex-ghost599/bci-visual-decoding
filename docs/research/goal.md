# Research Goal: Improve the ATM-S Visual-Decoding Baseline

## Goal

Build a reproducible, RSI-style experiment loop around the course-compliant
ATM-S baseline on THINGS-EEG2. The loop should discover training or inference
changes that improve 200-way image retrieval, or reduce the evidence needed to
reach the same performance, while keeping every comparison traceable to the
baseline.

Why it matters: the course rewards reproducibility, controlled research design,
and honest analysis of failures. A collection of one-factor experiments with
paired controls is more valuable than a single leaderboard number, and the
resulting protocol can be reused by the team.

## Context

- Audience: the three-person course team and the instructor. Shared project
  documents and deliverables are written in English.
- Existing baseline: run `baseline-atms-all-1gpu-20261206T1010Z`, 10 subjects,
  mean Top-1 25.15% and Top-5 56.45%.
- Existing protocol evidence: `docs/experiments/repetition_curve.md` and
  `docs/experiments/repetition_curve_results.md`. The frozen-model curve shows
  that 20 test repetitions retain about 92.6% of the 80-repetition Top-1.
- Code: `src/bci/`, especially `model.py`, `data.py`, `train.py`, and
  `evaluate_repetitions.py`.
- Configs: `configs/experiments/atms_baseline.json` and
  `configs/experiments/repetition_curve.json`.
- Data: the SHA256-verified THINGS-EEG2 ATM release under the AFS project root.
- Read first: `README.md`, `docs/experiments/repetition_curve.md`,
  `docs/experiments/repetition_curve_results.md`, and the baseline run's
  `manifest.txt` and `summary.md`.
- The fixed-40-epoch diagnostic run is intentionally outside this research
  programme. It is stored only under `_local/agents/control/` and AFS
  `control/`; it is not evidence for the course submission.

## Done looks like

- `docs/research/goal.md` and `docs/experiments/registry.md` are maintained.
- Each experiment has: a one-sentence hypothesis, one changed factor, a config,
  a code commit, a run ID, logs, metrics, per-subject results, a pairing control,
  and a decision.
- The test set is evaluated once for promoted methods; it is never used for
  epoch, hyperparameter, or method selection.
- The final package contains a results section with positive and negative
  findings, limitations, and a reproducibility path from a clean checkout.
- A reader can rerun every reported number from the config and checkpoint
  without access to the agent's local notes.

## Avoid

- Test-set epoch or hyperparameter selection.
- Changing several factors in one run and attributing the result to one of them.
- Mixing the fixed-40/no-clipping diagnostic control into `README.md`,
  `_local/submission/`, or the report.
- Changing the gallery, test split, label order, or preprocessing between
  baseline and candidate.
- Reporting only favourable seeds or subjects, or deleting failed experiments.
- Claiming a method is validated before a validation-side selection exists.
- Chasing architecture changes without a measurable hypothesis and a paired
  control.

## Resource policy

- Use `reserved` for the baseline and for validation runs that must finish.
- Use `spot` for exploratory training, which is expected to be interrupted.
- A spot job keeps the same run ID when resubmitted. Completed subjects and
  completed selection/final stages are skipped, so a retry does not redo work.
- Aggregate or report a spot run only after all ten subjects have final metrics.
  Partial subject results are not comparable to the baseline.
- Never cancel a running reserved job to make room for a speculative spot run.

## Check your work

Before presenting a result:

1. Re-run unit tests and shape checks.
2. Confirm the config differs from baseline only in the intended factor.
3. Confirm the gallery, labels, test repetitions, and checkpoints match baseline.
4. Run the EEG-image pairing shuffle control; Top-1 should be near chance.
5. Report per-subject values and mean +/- sample standard deviation.
6. Verify the run manifest, data SHA256, and code commit.
7. Confirm no test-set number was used to choose the method or epoch.
8. Confirm the control-only run and local notes are excluded from the submission.
