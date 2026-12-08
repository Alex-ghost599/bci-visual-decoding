# Prompt 2 Status: Visual Teachers and Dual-Split Confirmation

## Completed

- Offline visual stack installed under AFS vendor path; CLIP ViT-H-14 and
  DINOv2 ViT-B/14 weights cached on AFS; ACP workers run with
  `HF_HUB_OFFLINE=1`.
- `images_set.tar.gz` extracted with `--no-same-owner`; 16,540 training and 200
  test JPGs present. The loader follows `image_metadata.npy`; a 64-image CLIP
  audit had 64/64 correct nearest official indices.
- DINOv2 features: `(16540, 768)` and `(200, 768)`.
- Blurred CLIP features: `(16540, 3, 1024)` for Gaussian radii 1.5, 4.0, 8.0.
- Image-only DINOv2 and blurred-CLIP sub-08 screens completed.
- J1 split 2 (`seed=20261207`, shared split) trained and evaluated; B0 split 2
  trained and evaluated.
- J1 failure analysis on 2,000 subject-image pairs.

## Hard limitation: CLIP cosine audit

The CLIP re-extraction reached **0.9813** mean cosine against the official
features on 64 training images, with **64/64 correct nearest indices**. The
requested **> 0.99 threshold was not met**. The upstream release does not publish
the random crop state used by `preprocess_train`; validation preprocessing gives
0.9813 and training preprocessing 0.9778. Teacher A therefore uses the released
official features directly. No re-extraction equivalence is claimed.

## Exp-V1 screen (sub-08)

| Teacher | Val | Test | Status |
| --- | ---: | ---: | --- |
| A: J1 official CLIP | 31.65 / 64.15 | 51.50 / 79.00 | reference |
| B: DINOv2 | 20.20 / 47.55 | 27.50 / 54.50 | negative |
| C: blurred CLIP | 31.05 / 65.25 | 47.50 / 78.00 | negative vs A |

Full-10 teacher runs and CORTIVA candidate-score fusion were **not executed**
because neither B nor C passed the pre-set sub-08 validation screen. No fusion
result is claimed. This is an incomplete part of Prompt 2.

## Dual-split final result

| Run | Raw | Inductive | Transductive |
| --- | ---: | ---: | ---: |
| J1 split 20261205 | 42.50 / 74.85 | 50.80 / 82.40 | 63.50 / 87.30 |
| J1 split 20261207 | 40.15 / 72.90 | 50.85 / 81.40 | 61.20 / 86.70 |
| B0 split 20261205 | 25.15 / 56.50 | 37.25 / 69.75 | 47.20 / 75.30 |
| B0 split 20261207 | 25.90 / 56.70 | 38.50 / 71.35 | 48.50 / 77.80 |

The calibrated J1 result is stable across splits (50.80 vs 50.85 Top-1). The
B0 split-2 run uses its original per-subject concept split and is a
split-difficulty reference, not an exact shared-split control.

## Remaining work

1. Resolve the CLIP > 0.99 audit (obtain the exact upstream preprocessing/random
   state, or redefine the audit around nearest-index alignment).
2. Run full-10 teacher models for any teacher that passes a proper screen.
3. Implement and validate CORTIVA fusion with weights selected only on the
   shared 200-concept validation set.
4. Final course report/figures and submission package.

Artifacts: `runs/v1-dinov2-sub08/`, `runs/v1-blur-sub08/`,
`runs/j1-split2-20261207/`, `runs/j1-split2-cal/`,
`runs/b0-split2-20261207/`, `runs/b0-split2-cal/`,
`runs/j1-full-cal/failure_analysis.json`.
