# Channel and Time-Window Ablation Results

Both experiments use the same course-compliant protocol as the baseline. Only
the channel set or the time mask changes.

## E3: predefined channel subsets

| Configuration | Channels | Top-1 | Top-5 |
| --- | ---: | ---: | ---: |
| full baseline | 63 | 25.15% | 56.45% |
| posterior24 | 24 | 24.75% | 53.60% |
| visual17 | 17 | 24.50% | 54.20% |
| occipital8 | 8 | 20.00% | 49.60% |

All three reduced sets are below the full-channel baseline. The posterior sets
lose about 0.4-0.7 Top-1 and 2-3 Top-5 points; the occipital-only set loses much
more. This is a clear deployment-cost trade-off, not an improvement.

## E4: time-window masking

| Window | Top-1 | Top-5 |
| --- | ---: | ---: |
| full baseline | 25.15% | 56.45% |
| early 0.0-0.4 s | 23.00% | 52.80% |
| mid 0.1-0.5 s | 22.40% | 53.40% |
| late 0.4-0.8 s | 2.20% | 8.50% |

The early and mid windows lose 2-3 Top-1 points. The late-only window is near
chance and is not usable for this encoder/protocol; it should be reported as a
negative result, not as evidence that late visual information is absent in
general.

## Decision

E3 and E4 are **rejected** as improvements. They are retained as negative
ablation evidence:

- No reduced channel set preserves the baseline Top-5.
- No shorter masked window improves the baseline.
- The selected contribution remains E5 CSLS calibration, which was validated on
  held-out concepts and improved all ten subjects.
