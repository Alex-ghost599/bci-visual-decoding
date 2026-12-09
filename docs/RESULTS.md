# Results and Reproduction Notes

All retrieval numbers are means across the ten THINGS-EEG2 subjects. Each query
is a 200-way exact-image retrieval over the official test gallery.

## Frozen protocol

- Training material: 16,540 images from 1,654 concepts, four repetitions each.
- Test material: 200 unseen images, one per concept, 80 repetitions, averaged
  before retrieval.
- Selection: 200 held-out concepts, ten exact-image validation folds.
- Final training: all 1,654 concepts, trained from scratch for the selected
  epoch, then one official test evaluation.
- The shared-split recipe uses the same 1,454/200 concept split for every
  subject. The second split changes only the split seed.

## Main comparison

| Model | Raw | Inductive Calibrated | Transductive [batch test-time] |
| --- | ---: | ---: | ---: |
| ATM-S baseline | 25.15 / 56.50 | 37.25 / 69.75 | 47.20 / 75.30 |
| Improved contrastive recipe | 38.60 / 71.65 | 47.80 / 79.55 | 58.95 / 85.10 |
| Shared-split joint training | 42.50 / 74.85 | 50.80 / 82.40 | 63.50 / 87.30 |
| **CLIP block -4 teacher** | **48.95 / 81.85** | **60.70 / 89.00** | **75.30 / 94.10** |

## Second split

The selected CLIP block -4 route was retrained from scratch with the second
shared split:

| Metric | Split 1 | Split 2 |
| --- | ---: | ---: |
| Raw | 48.95 / 81.85 | 47.45 / 82.35 |
| Inductive Calibrated | **60.70 / 89.00** | **61.25 / 88.50** |
| Transductive | 75.30 / 94.10 | 74.70 / 93.80 |

The baseline on split 2 is 25.90 / 56.70 raw and 38.50 / 71.35 inductive. The
split-2 baseline uses its original per-subject concept split and is a
difficulty reference, not an exact shared-split control.

## Visual-teacher ablation

| Target | Feature | Raw |
| --- | --- | ---: |
| Official CLIP ViT-H-14 | CLIP image | 42.50 / 74.85 |
| DINOv2 ViT-B/14 | CLS, 768-d | 31.15 / 60.15 |
| Clear+blur CLIP | three blur levels | 39.80 / 74.05 |
| CLIP block -4 | mean patch token, 1280-d | **48.95 / 81.85** |

The CLIP block -4 target is the selected visual teacher. All teacher runs use
the shared-split training schedule; no test images are used for target
selection.

## Commands

```bash
export BCI_ROOT="$HOME/bci"
export BCI_PYTHON="$BCI_ROOT/envs/atm/bin/python"
bash scripts/run_baseline.sh
```

Configuration files are under `configs/experiments/`. Training writes run
metadata and metrics under `$BCI_ROOT/runs/<run-id>/`; those artifacts are not
tracked by Git.

## Calibration and controls

- Inductive calibration is fitted without other test queries.
- Transductive scores are marked as batch test-time upper bounds.
- Pairing-shuffle controls are run after the query rows are shuffled but before
  calibration.
- The shared split is checked for identical validation concepts across subjects
  and zero overlap with training concepts.

## Tests

```bash
python -m unittest discover -s tests -q
```

Tests use synthetic tensors and do not require participant data.
