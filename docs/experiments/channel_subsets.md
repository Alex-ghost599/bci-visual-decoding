# Channel-Subset Experiment Plan

**Status:** E3 in the registry. Training-side ablation; not yet run.

## Question

Can a predefined posterior or occipital channel set preserve 200-way retrieval
performance relative to all 63 channels?

This is a deployment-cost question, not a bid for a higher leaderboard score.
The reference paper reports that all regions together are best and that the
occipital region is the strongest single region, so a negative or partial result
is expected. A clear trade-off is still useful.

## Predefined channel sets

| Name | Count | Channels |
| --- | ---: | --- |
| full | 63 | baseline |
| posterior24 | 24 | CP5, CP3, CP1, CPz, CP2, CP4, CP6, P7, P5, P3, P1, Pz, P2, P4, P6, P8, PO7, PO3, POz, PO4, PO8, O1, Oz, O2 |
| visual17 | 17 | P7, P5, P3, P1, Pz, P2, P4, P6, P8, PO7, PO3, POz, PO4, PO8, O1, Oz, O2 |
| occipital8 | 8 | PO7, PO3, POz, PO4, PO8, O1, Oz, O2 |

The sets are fixed before looking at test results. No data-driven channel search
is performed on the test set.

## Fixed protocol

- Same data release, subjects, split seed, 1,454/200 concept split, and test set.
- Same ATM-S architecture, optimizer, learning rate, batch size, alpha, dropout,
  max epochs, patience, and gradient clipping.
- Same selection/final protocol and one final test evaluation.
- The only change is the channel subset and the corresponding first convolution
  width in `PatchEmbedding`.

## Outputs

Each configuration is a separate run:

```text
exp-channels-posterior24-<timestamp>
exp-channels-visual17-<timestamp>
exp-channels-occipital8-<timestamp>
```

`scripts/run_channel_sweep.sh` runs the three configurations serially in one ACP
job. If a spot job is preempted, rerun the same script; completed configurations
and completed subjects are skipped.

## Controls and decision

- Baseline: B0, full 63 channels.
- Pairing shuffle for each final configuration.
- Per-subject Top-1/Top-5 and mean +/- standard deviation.
- Report the full comparison even if all reduced sets lose.
- Do not promote a subset merely because one subject improves; require a
  cohort-level result and a stated deployment trade-off.
