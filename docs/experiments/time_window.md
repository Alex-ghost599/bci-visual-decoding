# Time-Window Masking Experiment Plan

**Status:** E4 in the registry. This is a controlled masking ablation; the model
input length remains 250 samples.

## Question

Does restricting the usable EEG samples to a predefined stimulus-relative window
improve or preserve 200-way retrieval relative to the full 0-1 s input?

## Method

The EEG tensor is 250 samples. For a chosen window, samples outside the window
are set to zero; the architecture and tensor length are unchanged. This keeps the
comparison with the baseline exact and avoids changing the token count.

| Name | Window (s) |
| --- | --- |
| early | 0.0-0.4 |
| mid | 0.1-0.5 |
| late | 0.4-0.8 |

## Fixed protocol

- Same data release, subjects, split seed, selection/final protocol, model,
  optimizer, learning rate, batch size, alpha, dropout, max epochs, patience, and
  gradient clipping.
- The only change is `time_window` in the config.
- Same test gallery, labels, test repetitions, and one final test evaluation.

## Controls and expected outcome

- Baseline: full 250-sample input.
- Pairing shuffle for each final configuration.
- Per-subject Top-1/Top-5 and mean +/- standard deviation.
- The reference paper reports that longer windows become stable after about
  500 ms; a shorter window may therefore lose accuracy. A negative result is
  acceptable and should be reported.
- Masking is not identical to true cropping; the report must say so.

## Outputs

`runs/exp-time-<name>-<timestamp>/`. The sweep is launched by
`scripts/run_time_sweep.sh`; a spot preemption can rerun the same script, skipping
completed configurations and subjects.
