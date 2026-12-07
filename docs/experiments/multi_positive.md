# Multi-Positive Image Contrastive Training Plan

**Status:** E6 in the registry. Training-side method.

## Question

The baseline treats every EEG trial as a separate class. Four repetitions of the
same image therefore become negatives when they co-occur in a batch. Does a
multi-positive image loss, which treats repetitions of the same image as
positives, improve 200-way retrieval?

## Single change

`configs/experiments/multi_positive.json` sets:

```json
"train": {"multi_positive": true}
```

The dataset now returns the exact image index. The image branch of the loss uses
all same-image entries as positives; the text branch remains the standard
concept-level contrastive loss. Model, data, split, optimizer, learning rate,
batch size, alpha, dropout, epochs, patience, and gradient clipping are
unchanged.

## Fixed protocol

- Same 1,454/200 concept-disjoint selection split and final all-concept training.
- Same test gallery, labels, 80 test repetitions, and one final test evaluation.
- Compare raw E6 and E6 followed by the validation-selected E5 CSLS calibration
  against B0 and E5.

## Controls and promotion

- Pairing shuffle at the final test.
- Per-subject Top-1/Top-5 and mean +/- standard deviation.
- Promote only if validation improves and the test comparison is supported by
  per-subject results and the shuffle control.

If E6 improves, confirm it on a second split before treating it as the final
course contribution.
