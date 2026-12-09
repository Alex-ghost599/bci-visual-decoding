# Plan v2: noise-limited new-user EEG decoding

Status: current plan, 2026-12-09. Supersedes `plan_minimal.md` (Plan A) and `plan_scale.md` (Plan B),
which are kept for their data inventory and literature context. Shared copy (with the trial-count chart
and the gate diagram): https://claude.ai/artifact/Ce6Wu4vMH85LPCu8BWs35R

## Status (2026-12-09)

- S0.1 trial-count law: acc = 2.71 + 0.61 [0.52, 0.70] log2(trials) + 0.06 [-0.08, 0.19] log2(users), 28 runs.
- S0.4 overlap pilot: dropped. Image-specific signal is 0.37% of single-trial variance, so neighbours' image-specific
  responses add at most 0.74%; G2's neighbour arm fails, only the rest-context arm remains.
- S0.2 source bottleneck: r = 8 collapsed, r = 16 and 32 score 5.47 (best 5.79); r = 63 pending.
- S0.5 model size: 4 encoder layers score 6.29 (+0.46); replicate running.
- S1 Alljoined: all 20 users converted (25 GB); image mapping verified by an encoding-model test; sub-08's release
  file was unwhitened volts and is whitened by us. Runs queued.
- New candidate from the SNR result: per-user temporal (spatio-temporal) whitening (TW-*), queued.

## Cost ledger

Forecasts use the trial-count law (+0.61 dev-metric points per doubling of training trials) and assume new
trials count fully; the gates test that. Record the realised gain next to each forecast.

| Expansion | Cost | Forecast | Gate | Status | Realised |
|---|---|---|---|---|---|
| Alljoined-1.6M, preprocessed release (HF, via hf-mirror) | 107 GB raw (temporary) + 25 GB compact | ~3.8x trials: up to +1.2 | G1 | converted | |
| Alljoined-1.6M raw EDF (NEMAR nm000134), causal MNE processing | 7.7 GB | deployment-realistic variant; same montage as the NeurIPS 2026 Track 1 sealed cohort | after G1 | planned | |
| Raw THINGS-EEG2, 9 more users (OSF) | 132 GB raw + ~30 GB per processed variant, ~1 day CPU | causal processing, rest context | G2 (rest arm) | waits for a rest pilot | |
| Scaling runs, EEG2 + EEG1 + Alljoined | 50-150 GPU-h on GPUs 0-1 | ~6x trials: up to +1.6 | G1 | after S1 | |
| More GPUs | request | only if the model-size frontier binds | S0.5 / S3 | SIZE-L4 suggests it may | |
| Full public pool (~215 users) | ~1-1.5 TB peak | extrapolated from the fitted law | G3 (>= +1.5 more) | later | |

Licence note: the Alljoined HF card says CC-BY-NC-SA-4.0, NEMAR lists CC-BY-NC-ND-4.0. Either way, research
use only, and no redistribution of derived data.

## Context

**Why rewrite.** Three findings since the first plan change its thesis.

1. **The meta-learned piece that pays off is amortised calibration.** In 10-fold LOSO with one minute of calibration (300 trials), single-trial 200-way Top-1 goes from 4.58% to 5.82%, better in 10/10 folds. Of that:
   - +0.76 comes from the context hypernetwork;
   - +0.48 from per-user settings: CSLS hubness correction and a gentler calibration step.

   With no labels at all, the gain is only +0.35, all of it CSLS. Test-time training on reconstruction or latent masking does not line up with retrieval (M1).
2. **New-user accuracy follows the trial count, not user or image diversity.** This holds within one lab and one cap.
   - Fixed at one user's worth of trials, spread over 1, 2, 4 or 7 users: 2.34, 2.62, 2.52, 2.30/2.47.
   - 7 users all on the same 1/7 of the images: 2.57.
   - 1/7 of one user: 1.35. 7 users' worth: 5.00.
   - Doubling steps adds +0.05, so compute is not binding; the trials themselves are the lever.
3. **Naive cross-dataset pooling does not help.** Adding THINGS-EEG1's 49 users at a 10 Hz presentation rate:
   - hurts at half the training instances (−0.5);
   - is neutral when in-domain exposure is matched (5.78 vs 5.81);
   - is neutral with a per-dataset input stem.

**User's structural priors, with additions.** Each is to be turned into a model component and tested.

| # | Prior | Component to test |
|---|---|---|
| P1 | High noise, low-rank sources (PCA/ICA). More sensors do not change the structure | Shared r-dimensional source space |
| P2 | Signals are sparse sums of Fourier components. **Refinement:** those are mostly the *nuisance* (alpha, presentation-rate rhythm); the decodable signal is a time-locked broadband transient at ~100–400 ms | Oscillation-nuisance stem |
| P3 | User variability comes from latent factors. **Refinement:** largely a linear mixing (head and cap geometry), x = A_u s + n, which can be estimated without labels from covariance | Hypernetwork estimates the per-user/device unmixing |
| P4 (added) | Noise is structured (spatially correlated, 1/f, drifting), and its statistics are free | Context read from task data **or rest** |
| P5 (added) | Responses overlap: at 5 Hz each 1-s epoch holds ~5 stimulus responses (a convolution of the stimulus train). Presentation order is recorded | Model the neighbours' contribution |
| P6 (added) | Learning is noise-limited, so repeated viewings are free denoising targets | Noise2Noise-style objectives |

**User's direction.** Rewrite the plan with all of this, then scale. More storage, data and runs are affordable when the benefit is shown explicitly, so every expansion below is gated by a measured or extrapolated gain per unit cost.

## Thesis (replaces Plan A/B)
Single-trial visual EEG decoding for a new person is noise-limited. A model that:
- separates a shared low-rank source space from a per-person (and per-device) linear mixing, the mixing inferred label-free;
- removes structured nuisance (oscillations, overlapping responses);

should:
1. make every recorded trial count, from any user, lab or headset, so the trial-count scaling law extends across datasets where naive pooling fails;
2. adapt to a new person or headset in seconds.

The general, field-agnostic form is a shared latent space, per-instance mixing inferred from unlabelled statistics, and nuisance modelled from known structure.

## Cost-justification rule (applies to every expansion)
Every request for more data, disk or GPU time goes into a **ledger** in the plan doc and `docs/research/plan.md` with:
- the predicted gain, from a pilot or a fitted law, with its interval;
- the cost (GB, GPU-h, wall time);
- the gain per cost;
- the gate rule.

Gains are always in dev-metric points, confirmed by LOSO. The trial-count law (S0.1) is the main forecasting tool: Δaccuracy ≈ slope × log2(trials added).

## Phase S0: structural priors on the data we already have (~1–2 days, GPUs 0–1, no new cost)
All runs go through the existing harness (`scripts/benchmark.py`, `ar_run.sh`, `ar_queue.sh`), one change per worktree, with the existing keep rule.

1. **Trial-count law, made solid.**
   - Grid: users {1, 3, 7} × total volume {1/7, 1/2, 1, 2, 4, 7} user-worths, where feasible; 2 seeds for points at 1 user-worth or less.
   - Fit acc = a + b·log2(trials) with a user-count term, and test whether that term is zero.
   - Reuse the `V-*` partition patch (`part[subj, rows]` in `method.train`).
2. **P1/P3, source bottleneck.**
   - The hypernetwork emits a per-user unmixing W_u: C → r, with r ∈ {8, 16, 32, 63}. A shared encoder runs on the r sources; the encoder's channel dimension becomes r.
   - Extends `HyperAdapter` in `src/bci/research/method.py`; calibration fine-tunes W_u.
3. **P2, oscillation-nuisance stem.**
   - A learned per-dataset band-stop (depthwise FIR, initialised as identity) plus subtracting the user's non-phase-locked spectrum estimated from context.
   - Reuses `StemATMS` from `ar/E6-dsstem`.
   - Second try at making THINGS-EEG1 help.
4. **P5, neighbour model (pilot).**
   - Within-subject on sub-01, using `processed/causal/sub-01/trials.npz` (sequence and position are already recorded by `src/bci/raw/preprocess.py`).
   - Add the CLIP embeddings of the previous and next images as known regressors, i.e. predict the epoch's response minus the neighbours' linear contribution, against a matched control.
   - THINGS-EEG1 and Alljoined also record order, so the same pilot can be repeated on them.
5. **Model size.** Encoder width ×{0.5, 1, 2, 4} at current data, to see whether capacity binds once the trials are used better.

## Phase S1: Alljoined-1.6M, a consumer headset (download running, 107 GB)
1. **Fetch** is running: `scripts/fetch_alljoined.sh`, via hf-mirror, sha256-verified, in the relaunch script.
2. **Conversion: `src/bci/raw/alljoined.py`.**
   - The `.npy` files are **pickled**. Inspect them with `pickletools` (no execution), then load them with a restricted `Unpickler` that allows only numpy/builtin classes. No `allow_pickle=True` on raw files.
   - Map `category_name` + `category_img_num` to the EEG2 image names. Verify with pixel hashes from `stimuli.zip` against our EEG2 images.
   - Resample or crop to 0–1 s at 250 Hz; per-user whitening with the existing `_mvnn` helper from `src/bci/raw/things_eeg1.py`.
   - Store float16 in the same `compact/sub-XX` layout (via `meta.json`), so `--extra-root` loads it.
   - Montage: Emotiv 32 positions mapped into `src/bci/plugins/montage.py`.
   - **Leakage:** Alljoined's `stim_test` images are EEG2's 200 test images; they are excluded from training.
3. **Experiments.**
   - Alljoined as extra training trials for EEG2 new users, with the S0.2 source model (different channel count) vs naive.
   - Alljoined new-user evaluation: LOSO over 20 users, consumer-headset deployment curve.
   - **Gate G1:** if cross-device trials follow the S0.1 trial-count law (gain ≥ 50% of the law's prediction), cross-dataset scaling is justified. Otherwise S0.2 and S0.3 are revised before more data is added.
4. **Disk.** About 107 GB raw plus ~40 GB compact. Raw is deleted after conversion is verified, unless P5 needs a re-epoch.

## Phase S2: raw THINGS-EEG2 for the remaining 9 users (~132 GB, OSF), gated
- **Justifies:**
  - P5 overlap modelling on the main benchmark, which needs presentation order;
  - causal, deployment-realistic preprocessing for all users;
  - resting recordings, to test context from rest (P4).
- **Gate G2:** the S0.4 neighbour pilot gains ≥ 0.5 points on sub-01, *or* the rest-context pilot on sub-01 matches task-context within 50%.
- Existing pipeline: `scripts/fetch_things_eeg2_raw.sh` / OSF manifest (`things-eeg2-raw/manifest.txt`, 147 GB in total, sub-01 done), then `src/bci/raw/preprocess.py` with a resumable pool sized from the cgroup CPU quota. Runs with `RAW=1` in `relaunch_local.sh`.

## Phase S3: scaling runs (gated on G1)
- **Pool:** EEG2 (10), EEG1 (49), Alljoined (20). About 79 users and ~2.6M trials, against today's 7 users and ~0.46M.
- **Forecast:** the S0.1 law predicts the gain from 5.7× more trials. That prediction is the justification for the run.
- **Runs:**
  - trials {1, 2, 4, 5.7}× × model size {1, 4, 16}×;
  - a fitted compute-optimal frontier;
  - LOSO confirmation on EEG2 and Alljoined;
  - a calibration curve (0 / 30 / 100 / 300 / 1,000 trials) for each.
- **Compute:**
  - estimated at about 50–150 GPU-h on the GPUs we have; a request for GPUs 2–3, or dedicated hardware, goes in the ledger only if the frontier says size binds;
  - checkpoints: rolling, one per job, resumable.
- **Gate G3:** if the law holds across datasets and the forecast to the full public pool (`docs/research/dataset_inventory.md`, ~215 users) promises ≥ +1.5 points, propose Plan-B-scale data (NOD-EEG, MSS, …), with costs taken from the inventory.

## Documentation (first, after approval)
1. **Claude Doc** (https://claude.ai/artifact/Ce6Wu4vMH85LPCu8BWs35R): a direct rewrite, since it is our doc and the user asked for one.
   - Sections: title, lead (the thesis), results (LOSO table, trial-count chart, negative results), structural priors table, phases with gates, cost ledger table, decision checklist.
   - The old Plan A/B content stays in git and in the version history.
2. **Repo:**
   - new `docs/research/plan.md`, the same content;
   - a superseded note at the top of `plan_minimal.md` and `plan_scale.md`;
   - update `docs/research/dataset_inventory.md` (Alljoined is not gated, its format, hf-mirror);
   - commit on `research/new-brain-adaptation`. No push.

## Critical files
- **Edit:**
  - `src/bci/research/method.py` (the source bottleneck, in worktrees);
  - `scripts/relaunch_local.sh`;
  - `docs/research/*.md`;
  - `docs/experiments/autoresearch_log.md`.
- **New:**
  - `src/bci/raw/alljoined.py`, plus `tests/test_alljoined.py` (restricted unpickler, image-mapping check);
  - `docs/research/plan.md`.
- **Reuse:**
  - `src/bci/raw/things_eeg1.py` (`_mvnn`, compact writer);
  - `src/bci/raw/preprocess.py` (trial order);
  - `src/bci/plugins/montage.py`;
  - `scripts/{benchmark,ar_eval_sweep,loso_confirm,summarise_loso}.py`;
  - `StemATMS` (`ar/E6-dsstem`);
  - the `V-*` partition patch.

## Verification
- **Regression gate:** `PYTHONPATH=src pytest -q tests` must keep passing (21 passed, 1 skipped, plus the new tests).
- **Alljoined conversion:**
  - the restricted unpickler refuses non-numpy globals (unit test);
  - every training image maps to exactly one EEG2 image, verified by pixel hash;
  - trial counts match `stim_order.parquet` (dropped trials excluded);
  - the per-user averaged response correlates with the EEG2 grand-average ERP at posterior channels.
- **Claims:**
  - every keep uses the dev metric and the replicate rule; every headline is 10-fold LOSO with per-fold wins and test numbers descriptive only;
  - the law fits are reported with bootstrap intervals over users;
  - each ledger entry records its predicted vs realised gain.
