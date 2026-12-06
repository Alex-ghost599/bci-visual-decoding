# Similarity-Calibration Experiment Plan

**Status:** E5 in the registry. Inference-only; no training.

## Question

Can validation-selected similarity calibration improve retrieval over the raw
dot-product ranking?

The retrieval task is a 200-way nearest-neighbour problem. Hubness and scale
mismatch can distort the ranking even when the encoder is unchanged. Candidate
calibrations are:

- L2-normalize EEG embeddings and gallery features before dot product.
- CSLS-style correction on cosine similarity: subtract each query's mean
  top-k similarity and each gallery item's mean top-k similarity.
- The same correction on raw dot-product logits.

`k` is chosen from {1, 5, 10, 20, 50} using the 200 held-out selection concepts.
The final test result is computed once with the selected calibration.

## Fixed material

- Selection-stage checkpoints for validation; final checkpoints for test.
- The same 200-image gallery, labels, preprocessing, and 80 test repetitions.
- No training, fine-tuning, or test-based calibration selection.
- Pairing shuffle for the selected method.

## Outputs

`runs/exp-calibration-<timestamp>/` with validation table, selected method, test
table, per-subject CSV, and a pairing-shuffle control. Code:
`src/bci/evaluate_calibration.py`.

## Decision rule

Promote only if the validation-selected calibration improves validation Top-1
and the final test comparison is supported by per-subject results and the
pairing control. If it only changes Top-5, report that as a mixed result.
