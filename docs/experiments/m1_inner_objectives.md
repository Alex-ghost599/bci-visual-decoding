# M1: label-free inner objectives on a new subject (LOSO, 10 folds)

Frozen D1 stage-A encoders (trained on the other nine subjects); only the
zero-initialised 63x63 spatial adapter of the held-out subject is updated, SGD,
64 steps of 256 trials. Code: `src/bci/adapt/m1_inner_diag.py`; config
`configs/experiments/m1_inner_diag.json`; raw per-fold JSON in
`/workspace/data/bci/runs/m1-inner-diag/`. Summary: `python3 scripts/summarise_m1.py <run dir>`.

"val single" is the deployment headline: Top-1 for **one viewing** of each of
200 validation concepts (10 image folds), never used for adaptation. "val avg"
averages the 4 viewings (D1 protocol). CSLS hubness comes from the held-out
subject's unlabelled training-concept trials. rho0 = cosine between the
objective's and the retrieval loss's adapter gradients at step 0; beta = transfer
slope along the trajectory. Test columns are descriptive only. Chance = 0.5.

| condition | lr | rho0 | beta | val single | single+CSLS | val avg (4) | wins single | test single | test avg (80) |
|---|---|---|---|---|---|---|---|---|---|
| none | - | - | - | 4.30 | 4.64 | 7.80 | - | 3.31 | 10.90 |
| align | 0.0 | nan | nan | 4.17 | 4.46 | 7.80 | 2/10 | 3.25 | 10.95 |
| recon | 0.01 | -0.00 | -0.04 | 4.28 | 4.65 | 7.84 | 3/10 | 3.34 | 10.95 |
| consistency | 0.01 | 0.05 | 3.11 | 4.37 | 4.66 | 7.76 | 7/10 | 3.31 | 10.60 |
| consistency | 0.1 | 0.05 | -2.52 | 3.32 | 3.81 | 5.74 | 2/10 | 2.83 | 5.90 |
| consistency | 1.0 | 0.05 | -8.12 | 2.04 | 2.38 | 2.44 | 1/10 | 1.78 | 2.10 |
| equivalence | 0.01 | 0.27 | 0.47 | 4.37 | 4.72 | 8.40 | 5/10 | 3.62 | 11.65 |
| equivalence | 0.1 | 0.27 | 0.54 | 4.84 | 5.03 | 8.73 | 7/10 | 3.85 | 12.20 |
| equivalence | 1.0 | 0.27 | 0.45 | 4.30 | 4.55 | 7.30 | 5/10 | 3.40 | 8.85 |
| align+equivalence | 0.1 | 0.28 | 0.54 | 4.80 | 5.03 | 8.85 | 7/10 | 3.81 | 12.40 |
| oracle | 0.1 | 0.84 | 0.85 | 5.71 | 6.16 | 11.91 | 10/10 | 4.60 | 18.10 |

## Findings

1. **Latent masking with an identity predictor (`consistency`) does not align
   with retrieval** (rho0 = 0.05) and collapses the representation at larger
   steps. A JEPA-style objective needs a predictor trained jointly in stage A;
   bolted on at test time it is noise.
2. **Repeated-viewing agreement (`equivalence`) aligns** (rho0 = 0.27,
   beta = 0.54, single-trial +0.54, 7/10 folds), about 40% of the labelled
   oracle's gain (+1.41). But it needs stimulus identity, and a calibration
   session that knows which image was shown also knows the image, so in EEG
   retrieval it is weaker than simply using the labels. It matters for the
   cross-field story (paired views without the target modality), not for the
   EEG headline.
3. **Euclidean alignment toward a frozen encoder does nothing** (-0.13), and
   adds nothing on top of `equivalence`. Inductive CSLS is a free +0.3.
4. **The ceiling is the encoder, not the adapter.** Even with labels the
   63x63 adapter only moves single-trial Top-1 from 4.3 to 5.7. A new user's
   single-trial accuracy is limited by how subject-invariant and noise-robust
   the shared representation is. Test-time adaptation of an input adapter on
   this encoder cannot be the main lever; the training recipe (what the
   encoder learns from many subjects) has to be.

## Consequence

The next stage optimises the **training recipe** for the deployment headline
(new subject, single trial, zero or one minute of labels) on fixed dev
subjects, with the full LOSO + test set held back for confirmation.
