# Training-Optimization Goal

## Goal

Find a training-side change that improves 200-way retrieval over the
course-compliant baseline **after the same E5 CSLS inference calibration**, using
a fixed split for the search. E5 is an inference method and is orthogonal to
training; raw E5-free numbers are descriptive, not the promotion criterion. If a candidate looks better, retrain baseline and
candidate under a second concept split and confirm that the advantage is not a
split artifact.

Why it matters: the course rewards reproducible, controlled improvements. A
single test-set gain is not enough; the candidate must survive validation-side
selection and a second split.

## Context

- Audience: the three-person course team and the instructor. Shared documents
  are in English.
- Baseline: `baseline-atms-all-1gpu-20261206T1010Z`, 25.15% / 56.45%.
- Selected inference method: E5 CSLS calibration, 36.35% / 68.95% on the original
  split and 36.40% / 69.65% on the new split.
- Read first: `docs/experiments/comparison.md`,
  `docs/experiments/calibration_results.md`, `docs/experiments/registry.md`,
  `src/bci/train.py`, `src/bci/data.py`, `src/bci/model.py`.
- Fixed split search: seed `20261205`, 1,454/200 concepts.
- New split confirmation: seed `20261207`.

## Done looks like

- One registry entry per training scheme.
- Each experiment has a single change, config, run ID, logs, per-subject metrics,
  validation/test separation, and pairing shuffle.
- Every training scheme is compared raw **and with the same validation-selected
  E5 CSLS**; the primary comparison is B0+E5 vs scheme+E5.
- Any candidate that beats E5 is retrained and re-evaluated on the new split.
- A final results note selects or rejects each scheme; negative results remain.

## Avoid

- Test-set epoch or method selection.
- Comparing a training scheme only against raw baseline while ignoring E5, or
  rejecting a scheme because its raw validation is lower before applying E5.
- Claiming a gain from one split without the new-split confirmation.
- Mixing the diagnostic fixed-40/no-clipping control into the submission.
- Changing multiple training factors at once.

## Check your work

- Unit tests pass.
- Baseline/E5 numbers reproduce exactly on the same split.
- Validation selected before test; test evaluated once.
- Per-subject results and shuffle controls are present.
- New-split baseline and candidate use the same new seed and protocol.
- No data or local notes are committed.
