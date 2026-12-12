# Autoresearch log: new-user single-trial retrieval

Harness: `scripts/benchmark.py` (read-only during the loop; protocol in its docstring).
Editable method: `src/bci/research/method.py`. Metric = mean over dev users sub-08..10 of
0.5 x (zero-label Top-1 + one-minute-calibration Top-1), single trials, 200-way, %.
Fixed budget of 9,000 optimiser steps (about 10 min uncontended). Chance = 0.5. Full LOSO + test set reserved for confirmation.
Regression gate: `PYTHONPATH=src pytest -q tests` (baseline 19 passed, 1 skipped).

| # | commit | metric | zero | cal300 | status | description |
|---|---|---|---|---|---|---|
| 0 | 51f8048 | 4.98 / 5.09 (seeds 0/1) | 4.52 / 4.82 | 5.45 / 5.37 | baseline | D1 stage-A recipe; calibration = 50 SGD steps on the 63x63 adapter. Keep threshold: +0.3 over best (3x seed spread) |
| 1 | a8bfc90 | 4.97 | 4.65 | 5.28 | discard | A: per-trial spatial mixing + channel-gain augmentation (simulated users) |
| 2 | efe9549 | 5.01 | 4.57 | 5.45 | discard | B: cross-subject viewing averages ("virtual subjects") |
| 3 | ce4f572 | 5.18 | 5.00 | 5.37 | near-miss | C: inductive CSLS from the user's unlabelled trials (zero-label +0.33, as in M1; below +0.3 metric bar) |
| 4 | 0175774 | **5.43** | 4.87 | 6.00 | **keep** | K: context hypernetwork (unlabelled-trial covariance -> low-rank spatial adapter), trained episodically over real + synthetic (randomly mixed) instances; calibration starts from its adapter |
| 5 | 03b0461 | 5.18 | 4.82 | 5.53 | near-miss (simpler) | J: drop masked-reconstruction loss; re-tested on K as J2 |
| 6 | d69a26b | 5.04 | 4.87 | 5.22 | discard | L: cross-subject equivalence InfoNCE (two subjects' views of an image) during training |
| - | 51f8048 | 4.94 | 4.55 | 5.33 | baseline seed 2 | baseline = 5.00 +- 0.08 over 3 runs; K is +0.43 (~5 sd) |
| 7 | e480ad7 | 4.60 | 4.10 | 5.10 | discard | N: shared residual image-side head on ViT-H features (overfits training subjects) |
| 8 | 88a78bf | 4.18 | 4.05 | 4.30 | discard | O: metaalign sensor-token axial encoder (coords-embedded, sensor-attention pooling) instead of ATM-S |
| 9 | e3204d2 | 4.81 | 4.53 | 5.08 | discard | D: half of training samples single viewings (deployment distribution) |
| 4r | 2b0f5ad | 5.21 | 4.68 | 5.73 | replicate | K rerun (same seed; GPU nondeterminism): K = 5.32 mean of 2, +0.3 over baseline, all from the calibration track (+0.45); zero-label +0.1 is noise. Rule from here: >+0.25 single run triggers a replicate; keep if 2-run mean > best mean + 0.2 |
| 10 | 33de361 | 4.67 | 4.68 | 4.65 | discard | P2 (eval-only on K model): calibration with full-batch Adam 150 steps + L2 (worse than 50 SGD steps) |
| 11 | c089290 | 4.53 | 4.05 | 5.02 | discard | Q2 (eval-only on K model): test-time time-shift augmentation (destroys latency information) |
| 12 | fe48898 | **5.40** (vs 5.21 same model) | 4.80 | 6.00 | **keep** | C2 (eval-only on K model): inductive CSLS from the user's unlabelled trials; paired comparison (no training noise), consistent with M1 (10/10-fold mean +0.3) |

## Diagnostic: new-user accuracy vs number of training subjects (baseline recipe, 9,000 steps)

| training subjects | 1 | 2 | 4 | 7 |
|---|---|---|---|---|
| metric | 2.34 | 3.59 | 4.40 | 5.00 (3 runs) |
| zero-label | 1.95 | 3.28 | 4.00 | 4.63 |
| one-minute calibration | 2.73 | 3.90 | 4.80 | 5.38 |

Roughly log-linear, about +0.85 per doubling of training users and not yet flattening: the
number of users seen in training is the strongest lever found so far (cf. Meta's sEMG
generalisation result). Next lever: more users (Alljoined-1.6M: 20 consumer-headset users on the
same images; THINGS-EEG1: 50 users, different images).

| 13 | 234b127 | 4.55 | 4.37 | 4.73 | discard | J2: K without masked reconstruction (reconstruction seems to stabilise episodic training) |
| 14 | bae8c5c | 4.94 | 4.32 | 5.57 | discard | T: lr 1e-3 (on K) |
| 15 | 94357de | 5.37 | 4.98 | 5.75 | near-miss | U: EMA (0.999) weights (on K); +0.05 vs K mean, best zero-label without CSLS |
| 16 | 7b00fae | 2.83 | 2.70 | 2.97 | discard | F: pretrained LaBraM-Base (fine-tuned at 5e-5) + hypernetwork; 1-s epochs give one 200-sample patch per channel, pretraining does not transfer to this fast visual response at this setting |
| 17 | 2b6c666 | **5.58** | 5.12 | 6.05 | **keep (simpler)** | Z: hypernetwork trained on real subjects only (no synthetic spatial-mix instances); >= K+CSLS (~5.5); synthetic users add nothing |
| 18 | b7c318f | 5.19 | 4.78 | 5.60 | discard | R: MAML meta-learned calibration (one differentiable inner step, learned lr) on K; no gain over hypernet init + SGD, 3x compute |
| - | 1ae3c3d | 5.56 | 5.17 | 5.95 | diagnostic | W: K + CSLS with 2x steps (18,000): ~+0.05, the budget is not binding; data (users), not compute, limits |
| 19 | ae79e3a | 5.38 | 4.90 | 5.85 | discard | X: 1,024 context trials per training instance |
| 20 | 1c2b8c7 | 5.38 | 5.20 | 5.55 | discard | V: hypernetwork also emits per-user FiLM on encoder tokens (best zero-label 5.20, worse calibration) |
| 17r | c16158c | 5.61 | 5.05 | 6.17 | replicate | Z + CSLS replicate: best = **5.60** mean of 2 (baseline 5.00) |
| 21 | (this) | **5.79** (vs 5.61 same model) | 5.18 | 6.40 | **keep** | Eval-only sweep on the best model (`scripts/ar_eval_sweep.py`): CSLS k 10->50 (+0.13 zero), calibration lr 0.1->0.05 x 50 SGD steps (300 trials overfit fast: 150 steps or lr 0.3 are worse). Grid: k {5,10,20,50}; steps {20,50,150} x lr {0.02,0.05,0.1,0.3} |
| 22 | 750c0fb | 5.79 | 5.30 | 6.28 | near-miss (replicate pending) | ZU: EMA weights on Z + CSLS (old eval settings); EMA +0.05 on K, +0.19 here |
| 23 | af7c3a1 | 4.98 | 4.67 | 5.28 | discard | Zr: hypernetwork rank 32 |

## LOSO confirmation (10 folds, 9 training users, step budget 9,000): baseline vs best (acc6e89)

| track | metric | base | best | diff | folds best > base |
|---|---|---|---|---|---|
| zero | val single Top-1 | 4.18 | 4.53 | +0.35 +- 0.25 | 6/10 |
| zero | val single Top-5 | 14.75 | 15.24 | +0.49 +- 0.42 | 8/10 |
| zero | test single Top-1 (descr.) | 3.37 | 3.47 | +0.10 +- 0.16 | 6/10 |
| zero | test 80-avg Top-1 (descr.) | 10.20 | 11.45 | +1.25 +- 1.00 | 7/10 |
| cal300 | val single Top-1 | 4.58 | 5.82 | +1.24 +- 0.18 | 10/10 |
| cal300 | val single Top-5 | 15.60 | 18.13 | +2.53 +- 0.36 | 10/10 |
| cal300 | test single Top-1 (descr.) | 3.66 | 4.30 | +0.64 +- 0.14 | 10/10 |
| cal300 | test 80-avg Top-1 (descr.) | 15.25 | 18.90 | +3.65 +- 1.00 | 9/10 |

Per fold (val single Top-1, zero / cal300):
```
per fold (val single Top-1, zero / cal300):
  sub-01: base 4.20 / 4.70   best 4.15 / 5.55
  sub-02: base 4.45 / 4.10   best 5.40 / 5.10
  sub-03: base 4.50 / 4.15   best 3.75 / 5.75
  sub-04: base 4.40 / 4.60   best 4.10 / 5.85
  sub-05: base 2.40 / 3.20   best 2.50 / 3.85
  sub-06: base 4.05 / 4.75   best 4.85 / 5.25
  sub-07: base 3.85 / 4.20   best 4.40 / 5.55
  sub-08: base 4.75 / 5.35   best 5.10 / 7.45
  sub-09: base 3.65 / 3.70   best 3.50 / 4.70
  sub-10: base 5.60 / 7.10   best 7.60 / 9.20
```

Folds sub-01..07 were never used for selection: calibration 4.24 -> 5.27, 7/7. Zero-label is not
significantly improved (+0.35 +- 0.25). Attribution on dev users (same saved models, eval only): the
per-user settings alone (CSLS k=50, calibration lr 0.05) take the baseline model 4.94 -> 5.44; the
hypernetwork recipe adds +0.35 (5.79), mostly through calibration. LOSO baseline with the same
per-user settings (`loso-baseeval`) is queued for a clean hypernetwork attribution.
| - | f074cf6 | 5.44 | 5.10 | 5.78 | attribution | baseline model + best per-user settings (CSLS k=50, cal lr 0.05), no hypernetwork |
| 24 | - | 5.80 | 5.18 | 6.42 | discard | eval-only: also calibrate the output LayerNorm (BitFit-style), lr {0.01,0.05,0.2}: +0.01 at best |
| 25 | a89a043 | 5.84 / 5.85 | 5.23 / 5.18 | 6.45 / 6.52 | discard | ZU2: EMA on the current best (2 runs) vs matched best rerun 5.83: +0.03 |
| 21r | acc6e89 | 5.83 | 5.30 | 6.35 | replicate | current best rerun (best = ~5.81) |
| 26 | ef264da | 5.33 | 4.88 | 5.77 | discard | E1: half of the training instances are 49 THINGS-EEG1 users (single viewings; 10 Hz RSVP, other lab) - naive pooling hurts (-0.5) |

## Attribution on LOSO: baseline recipe with the best per-user settings (f074cf6) vs best (acc6e89)

| track | metric | baseeval | best | diff | folds best > baseeval |
|---|---|---|---|---|---|
| zero | val single Top-1 | 4.58 | 4.53 | -0.05 +- 0.22 | 5/10 |
| zero | val single Top-5 | 15.51 | 15.24 | -0.27 +- 0.43 | 6/10 |
| zero | test single Top-1 (descr.) | 3.50 | 3.47 | -0.03 +- 0.15 | 4/10 |
| zero | test 80-avg Top-1 (descr.) | 12.55 | 11.45 | -1.10 +- 0.63 | 3/10 |
| cal300 | val single Top-1 | 5.06 | 5.82 | +0.76 +- 0.18 | 9/10 |
| cal300 | val single Top-5 | 16.74 | 18.13 | +1.39 +- 0.33 | 9/10 |
| cal300 | test single Top-1 (descr.) | 4.00 | 4.30 | +0.30 +- 0.11 | 8/10 |
| cal300 | test 80-avg Top-1 (descr.) | 17.35 | 18.90 | +1.55 +- 0.83 | 7/10 |

Decomposition of the LOSO gain over the original baseline (single-trial val Top-1):
- zero-label 4.18 -> 4.53: entirely label-free CSLS (baseline + per-user settings: 4.58; hypernetwork adds -0.05).
- one-minute calibration 4.58 -> 5.82: per-user settings (CSLS, calibration lr 0.05) +0.48, then the
  context hypernetwork +0.76 +- 0.18 (9/10 folds): an adapter estimated from the user's unlabelled
  EEG is a better starting point for calibration. It does not improve zero-label generalisation.
| 27 | 04f97c8 | 5.78 | 5.35 | 6.22 | neutral | E2: a quarter of training instances from THINGS-EEG1 (best zero-label so far, weaker calibration) |
| 28 | ef264da | 5.78 | 5.17 | 6.40 | neutral | E5: half from THINGS-EEG1 at 18,000 steps (in-domain exposure matched): 49 cross-lab, 10 Hz users neither help nor hurt |
| 29 | f634c91 | 5.78 | 5.05 | 6.50 | neutral | E6: per-dataset input stem (spatial mix + depthwise FIR, identity init) + half THINGS-EEG1 instances; fixes E1's harm (+0.45) but no net gain; E7 (2x steps) queued |
| 30 | (this) | 5.79 (unchanged) | 5.18 | 6.40 | **keep** | calibration step scaled by min(1, sqrt(n/300)): removes the small-set dip (30 trials 4.58 -> 5.13, 100 trials 4.95 -> 5.35), 300+ unchanged |

## Calibration curves (dev users, single-trial Top-1 %, eval-only on saved models)

| labelled trials | 0 | 30 | 100 | 300 | 1,000 | 3,000 |
|---|---|---|---|---|---|---|
| baseline model, best per-user settings | 5.02 | 4.07 | 4.70 | 5.97 | 6.28 | 6.60 |
| best model, fixed step | 5.20 | 4.58 | 4.95 | 6.40 | 7.20 | 7.32 |
| best model, step scaled by sqrt(n/300) | 5.20 | 5.13 | 5.35 | 6.40 | 7.20 | 7.32 |

The hypernetwork model is ahead at every calibration size (+0.3 to +0.9). With a fixed step, fewer
than ~300 labelled trials were worse than no calibration; the scaled step fixes it.

## Volume vs diversity (dev metric, baseline recipe 51f8048, single runs)

"1 user's worth" = 16,540 images x 4 viewings. Disjoint: user s contributes only its own 1/k of the images.

| run | users | images | trials | metric |
|---|---|---|---|---|
| V-k1-frac7 | 1 | 1/7 | 1/7 user's worth | 1.35 |
| S-k1 | 1 | all | 1 user's worth | 2.34 |
| V-eq-k2 | 2 | disjoint halves | 1 user's worth | 2.62 |
| V-eq-k4 | 4 | disjoint quarters | 1 user's worth | 2.52 |
| V-eq-k7 / -s1 | 7 | disjoint sevenths (2 partitions) | 1 user's worth | 2.30 / 2.47 |
| V-img-k7 | 7 | the same 1/7 for all | 1 user's worth | 2.57 |
| S-k7 (baseline) | 7 | all | 7 users' worth | 5.00 |

At a fixed number of trials, neither more users nor more distinct images helps: new-user accuracy follows
the trial count. Single-trial learning here is noise-limited.

## P5 overlap pilot (sub-01 raw THINGS-EEG2, causal, within-subject; `scripts/pilot_neighbours.py`)

| condition (linear ridge decoder, 200-way single-trial val Top-1 %) | Top-1 |
|---|---|
| raw trials | 1.18 |
| subtract overlap predicted from the true neighbour images (ceiling) | 1.19 |
| subtract overlap predicted from decoded neighbours (two-pass) | 1.18 |

Bound: after removing the generic evoked response, the image-specific part of a single trial is 0.37% of
its variance (covariance between viewings of the same image), i.e. single-trial SNR about 1/270. The
neighbours' image-specific responses can add at most 2 x 0.37% = 0.74% of the variance, so perfect removal
cannot change single-trial decoding materially. **P5 dropped; gate G2's neighbour arm fails.** The other
99.6% is background activity, structured in space and time: spatio-temporal whitening (TW-*) is queued.

## Trial-count law (S0.1; `scripts/fit_volume_law.py`, `docs/experiments/volume_law.json`)

28 runs of the baseline recipe: users {1, 2, 3, 4, 7} x total trials {1/7 ... 7} user-worths, seeds where
cheap. Fit: acc = 2.71 + 0.61 [0.52, 0.70] log2(trials) + 0.06 [-0.08, 0.19] log2(users), rmse 0.30;
quadratic term in log2(trials) +0.09 (slightly accelerating). At a fixed trial count the number of users
does not matter; neither does image diversity (V-img-k7).

## S0 structural and size candidates (on the current best, dev metric; best = 5.79 / 5.83)

| tag | change | metric | zero | cal300 | status |
|---|---|---|---|---|---|
| SRC-r8 | shared 8-source space after the per-user adapter | 0.52 | 0.53 | 0.50 | crash (training collapsed to chance) |
| SRC-r16 | shared 16-source space | 5.47 | 5.15 | 5.80 | discard |
| SIZE-L4 | encoder depth 1 -> 4 layers | **6.29** | 5.78 | 6.80 | above +0.25: replicate queued (SIZE-L4-rep1) |
| SRC-r32 | shared 32-source space | 5.47 | 4.93 | 6.00 | discard |
| SRC-r63 | 63 sources (rotation only; control) | 5.84 | 5.22 | 6.47 | neutral: the bottleneck, not the rotation, costs accuracy; P1 in this form rejected |
| SIZE-ff1024 | feed-forward width 256 -> 1024 | 5.61 | 4.87 | 6.35 | discard |
| SIZE-L2 | encoder depth 2 | 6.44 | 5.85 | 7.03 | replicate queued |
| SIZE-L4-rep1 | depth 4, seed 1 | 6.44 | 5.72 | 7.17 | **keep** depth 4: mean 6.37 vs 5.81 (+0.55); capacity binds |
| TW-a10 | per-user temporal whitening (Kronecker, 10% shrinkage), depth 1 | 5.27 | 4.62 | 5.92 | discard |
| TW-a50 | same, 50% shrinkage | 5.65 | 4.83 | 6.47 | discard: weaker whitening is less bad; P2/P4 as temporal whitening rejected |
| SIZE-L2-rep1 | depth 2, seed 1 | 5.90 | 5.23 | 6.57 | depth 2 mean 6.17 < depth 4 mean 6.37: depth 4 stays |
| SIZE-L4ff1024 | depth 4 + feed-forward 1024 | 6.31 | 5.88 | 6.73 | neutral vs depth 4 (6.37); not kept |
| SIZE-L8 | depth 8 | 6.45 | 5.77 | 7.13 | neutral vs depth 4 (6.37): depth saturates at about 4 |
| L4-2x | depth 4, 18000 steps | 5.89 | 5.23 | 6.55 | discard (-0.48): longer training overfits the 7 users at depth 4 |
| AJ1-extra | depth 4 + Alljoined users as half the instances (zero-filled to 63 slots) | 5.49 | 5.10 | 5.88 | discard (-0.88); rerun with input clipping queued (AJ1-clip) |
| AJ1-extra-2x | same, 18000 steps (in-domain exposure matched to 9000) | 6.41 | 5.82 | 7.00 | +0.52 vs L4-2x at the same steps, +0.04 vs the 9000-step best: neutral so far |
| EEG1x-L4 | depth 4 + THINGS-EEG1 as extra users | 4.67 | 4.40 | 4.93 | discard (-1.70) |
| L4-clip | depth 4 + 8-SD input clipping (EEG2 only) | 6.20 | 5.67 | 6.73 | neutral: clipping is only needed for Alljoined |
| AJ1-clip-2x | Alljoined extra users, clipped, 18000 steps | 6.20 | 5.58 | 6.82 | neutral vs best (6.37) and vs unclipped (6.41) |
| P6-n2n | P6: reconstruction target = mean of the other repeats (Noise2Noise), depth 4 | 6.48 | 6.08 | 6.87 | +0.11 (below +0.25) but zero-label +0.33 over the depth-4 mean: replicate queued as a near-miss |
| P6-n2n-rep1 | Noise2Noise, seed 1 | 6.37 | 5.67 | 7.07 | mean 6.43 vs 6.37: discard; the zero-label gain did not replicate |

**Gate G1 (cross-device trials follow the trial-count law): fails.** Alljoined adds ~3.8x trials (forecast up to
+1.2); realised gain at matched in-domain exposure is +0.04 / -0.17. Same pattern as THINGS-EEG1. Within one
recording setup trials count; across setups they do not (yet). Caveat: Alljoined carries 2-4x less
image-specific signal per trial (encoding r), so an SNR-weighted forecast is only about +0.3, close to noise.

## Alljoined-1.6M track (`--dataset alljoined`: train sub-01..17, dev sub-18..20, 32 channels)

| tag | change | metric | zero | cal300 | note |
|---|---|---|---|---|---|
| AJ-base | current best (depth 4) | 0.54 | 0.53 | 0.55 | chance: training collapsed |
| AJ-clip | + clip inputs at 8 SD per user | 1.39 | 1.33 | 1.45 | collapse fixed: heavy-tailed artefacts (p99.9 = 18 SD vs 8 in EEG2) were corrupting BatchNorm statistics |
| AJ-clip-2x | same, 18000 steps | 1.45 | 1.45 | 1.45 | 17 consumer-headset users reach what 1/7 of one lab user reaches on EEG2 |

Signal check (CLIP -> EEG ridge encoding r, 4-viewing averages, 0-0.5 s): THINGS-EEG2 0.07-0.11 (0.10 on the same
32 channels), Alljoined 0.02-0.07. The consumer recordings carry 2-4x less image-specific signal per trial.

## Generative decoder (ENC-lin, branch `ar/ENC-lin`; trains in 5 s)

Ridge encoding model CLIP -> grand-average evoked response (7 users, held-out r 0.056), single trials scored by a
matched filter in the new user's noise-whitened space (Kronecker space x time covariance of the 4000 unlabelled
trials, no labels). Calibration: per-user ridge update shrunk to the shared weights, strength by 3-fold retrieval.

| variant | zero | cal300 |
|---|---|---|
| no whitening | 1.12 | 1.05 |
| spatial only | 1.13 | 0.97 |
| temporal only | 2.50 | 2.48 |
| space x time (default) | 2.40 | 2.30 |
| default, 50-500 ms | 2.38 | 2.70 |
| default, 40 ms bins | 2.47 | 2.38 |
| default, shrinkage 0.5 | 2.57 | 2.47 |

Reading: label-free temporal noise whitening doubles a likelihood decoder (P4 holds for generative scoring), but
a linear encoding model caps near 2.5%, far below the contrastive network (6.1 zero-label). Side branch; not pursued.

## LOSO confirmation of depth 4 (`docs/experiments/loso_L4_vs_best.md`)

10 folds, 9 training users each, paired against the previous best (depth 1):

| track | val Top-1 | val Top-5 | test single Top-1 (descr.) |
|---|---|---|---|
| zero | +0.10 +- 0.15 (7/10) | +0.68 +- 0.21 (8/10) | +0.13 +- 0.11 (7/10) |
| cal300 | -0.03 +- 0.13 (6/10) | +0.69 +- 0.27 (8/10) | +0.22 +- 0.10 (7/10) |

The dev metric said +0.55; LOSO says about +0.1 Top-1 and +0.7 Top-5. Depth 4 stays (no track is worse, Top-5
is robustly better), but the dev metric overstates gains: its error includes which 3 users are dev users, not
just the seed (+-0.15). **Protocol change:** from now on, a keep needs the replicate rule on the dev metric *and*
a 4-fold LOSO-lite check (held-out sub-01, -03, -05, -07; paired with the current best) before it is final.

## Alljoined response latency

Per-time encoding r (CLIP -> 4-viewing average, ridge, 8 ms bins; EEG2 restricted to the 32 Alljoined electrodes):
EEG2 half-max onset 72 ms, Alljoined 128 ms; best shift 56 ms (grand curves, shape correlation 0.96 after the
shift; per user 40-64 ms over 6 users). Peak widths 320 vs 336 ms: a constant delay, not extra jitter, so the
lower Alljoined SNR is not a timing-jitter effect. Both releases are epoched from stimulus onset, so the delay is
in the recording chain (consistent with Emotiv timestamp latency). Latency-aligned reruns (lag 14 samples):
AJ1-shift-2x, X3-shift-aj-2x, AJ2-shift-2x, AJ2-labonly-shift.

## Exchange-rate test: 3 lab users (+ all Alljoined users), depth 4, clipping

| tag | training data | steps | metric | zero | cal300 |
|---|---|---|---|---|---|
| X3-base | 3 EEG2 users | 9000 | 4.75 | 4.35 | 5.15 |
| X3-base-2x | 3 EEG2 users | 18000 | 4.21 | 4.10 | 4.32 |
| X3-aj-2x | 3 EEG2 + 20 Alljoined (half the instances), unaligned | 18000 | 4.09 | 3.62 | 4.57 |
| X3-shift-aj-2x | same, Alljoined shifted 56 ms earlier | 18000 | 4.47 | 4.02 | 4.92 |

Alignment is worth +0.38; aligned consumer data is +0.26 over lab-only at the same steps but -0.28 below lab-only
at its best step count. Overtraining confounds matched-exposure comparisons; consumer trials still do not add
measurable lab-equivalent trials.

## Noise ceiling (`scripts/noise_ceiling.py`, test set, descriptive)

200-way single-trial template matching with leave-one-out 79-repeat templates in the subject's whitened space:
sub-01..10 = 14.9, 11.3, 21.8, 22.0, 12.5, 20.2, 21.2, 36.8, 7.4, 32.5 (mean 20.1). On the 32 Alljoined
electrodes: sub-01 19.8, sub-08 47.7 (higher than 63 channels: the 3150-dim whitening is under-estimated, so these
are lower bounds). Our model's test single-trial Top-1 is 3.6 (zero) / 4.5 (cal300): single trials carry 4-5x more
image information than we extract. With CLIP-predicted templates a linear decoder gets 2.5: the bottleneck is
predicting each image's evoked response, not single-trial noise.

## Target space: low-level image features (`scripts/lowlevel_features.py`)

454 hand-crafted features per image (opponent-colour 8x8 thumbnail, Gabor energy 4 scales x 4 orientations x 4x4
grid, global luminance/contrast/colourfulness). Ridge encoding of the 7-user grand average, held-out r:
CLIP 0.053, low-level 0.039, both 0.058. Low-level features win at 40-120 ms (r 0.158 vs 0.111 at 80-120 ms),
CLIP after 160 ms. Generative decoder (ENC-lin): CLIP 2.42/2.38 -> CLIP+LL 2.53/2.73; with temporal whitening
2.70/2.70 -> 2.88/2.92. Network versions queued: LL-head (second contrastive head, scores summed), LL-aux (auxiliary
loss only).

| tag | change (on depth 4) | metric | zero | cal300 | Top-5 zero / cal | status |
|---|---|---|---|---|---|---|
| LL-aux | low-level head as auxiliary loss only | 6.66 | 6.25 | 7.07 | 18.4 / 20.8 | +0.29 (below +0.25 after rounding the best) |
| **LL-head** | second contrastive head on low-level features; retrieval score = CLIP score + low-level score (each CSLS-corrected) | **8.16** | 7.12 | 9.20 | 22.8 / 26.5 | **+1.79**: replicate + LOSO-lite (sub-01/03/05/07) queued |

Leakage check: the head trains on training concepts only; low-level features are computed from images alone
(per-dimension z-scoring over all 16540 images, no EEG); gallery features come from the gallery images, which a
deployed system has. Most of the gain is from scoring against the gallery's low-level features (aux-only +0.29).
Queued: ResNet-50 stage heads (MH-r3, MH-ll-r3, MH-ll-r23, MH-ll-r1234).

AJ1-shift-2x (7 EEG2 users + latency-aligned Alljoined, 18000 steps): 6.41 / 5.73 / 7.08, identical to unaligned.
| LL-head-rep1 | seed 1 | 8.34 | 7.45 | 9.23 | 22.4 / 26.8 | **keep**: mean 8.25 vs 6.37 (+1.88); LOSO-lite running |
| **MH-ll-r3** | heads: low-level + ResNet-50 stage 3 (512 PCA dims) | **10.11** | 9.15 | 11.07 | 26.1 / 30.3 | +3.74 over depth 4; replicate queued |

Bug found and fixed (LL-head 75e81bc, MH-* fix commits): the gallery lookup table held training images only, so
LOSO *test* galleries got the low-level features of the nearest training image. Dev-metric numbers were unaffected
(the dev gallery is training-set images); the first two LOSO folds were discarded (`autoresearch/invalid/`) and rerun.
Fixed fold sub-01 (test set, descriptive): single-trial Top-1 zero 3.00 -> 5.60, cal300 3.55 -> 6.30; 80-trial
average Top-1 12.5 -> 28.5 / 21.0 -> 34.0.

AJ2-lab-2x (Alljoined main + unaligned lab users, 18000 steps): 1.29 / 1.20 / 1.38 (aligned: 1.45).
AJ2-shift-2x (aligned): 1.45 / 1.30 / 1.60. AJ2-labonly-shift (lab only, zero-shot to the consumer headset): 0.92.

LOSO-lite, LL-head vs depth 4 (4 folds: sub-01/03/05/07; `docs/experiments/loso_LL_vs_L4.md`): every fold better on
every Top-1 row. LL-head is confirmed; superseded below before merging.

| tag | heads | metric | zero | cal300 | Top-5 zero / cal | status |
|---|---|---|---|---|---|---|
| MH-ll-r3-rep1 | low-level + ResNet-50 stage 3, seed 1 | 9.82 | 8.75 | 10.90 | 25.8 / 30.3 | mean 9.97 |
| **MH-r3** | ResNet-50 stage 3 only | **10.14** | 9.23 | 11.05 | 25.7 / 29.9 | equal to two heads, simpler: replicate + LOSO-lite queued |

Feature screen (`scripts/screen_features.py`; held-out encoding r of the grand average): best single layers are
ResNet-50 stage 3 (0.056), ViT-B/16 blocks 9/12 (0.055), CLIP ViT-H final (0.053), ConvNeXt-T stage 3 (0.053);
early layers win at 80-160 ms (0.16-0.17 vs CLIP 0.11), late layers match CLIP at 200-400 ms.
| MH-ll-r23 | low-level + ResNet stages 2, 3 | 9.89 | 8.78 | 11.00 | 26.5 / 30.6 | neutral vs MH-r3 |
| MH-ll-r1234 | low-level + ResNet stages 1-4 | 9.83 | 8.97 | 10.68 | 26.3 / 30.0 | neutral: more heads do not add |
| MH-r3-rep1 | ResNet stage 3 only, seed 1 | 9.95 | 9.10 | 10.80 | 26.3 / 29.7 | **keep**: mean 10.05 vs 6.37 (+3.68); LOSO-lite running |
| AJ-LL | Alljoined track: clipping + low-level head | 1.68 | 1.65 | 1.72 | | +0.29 over AJ-clip (1.39) |
| MH-vit9 | ViT-B/16 block 9 head | 10.12 | 8.95 | 11.30 | | equal to ResNet stage 3: the gain is "mid-level layer", not one architecture |

**New best: MH-r3 (ResNet-50 stage-3 target head), merged.** LOSO-lite vs depth 4 (`docs/experiments/loso_R3_vs_L4.md`),
4/4 folds better on every row: val single Top-1 +2.34 / +3.52, test single Top-1 +2.91 / +3.33, test 80-average
Top-1 8.5 -> 21.0 (zero) / 15.4 -> 32.8 (cal300).

## Literature check (2026-12-09): the target-space result is known

Intermediate-layer and multi-level alignment are published (Deep Models, Shallow Alignment, arXiv 2601.21948;
optimal-layer, 2609.02582; ViEEG, 2505.12408; hierarchical alignment, 2612.12339). Strongest LOSO results on
THINGS-EEG2 (test 80-repetition averages, no target-subject data): SVTL 35.3% (2609.36971), SESAME 54.0%
(2612.12179; its ATM baseline 11.9%). Ours: 21.0% zero-label. Decision (user, 2026-12-09): stop exploring head
variants; reproduce SESAME and evaluate it under our deployment protocol (single trial, zero-label + 300-trial
calibration, no held-out checkpoint selection). Note SESAME's own appendix: its synthetic-subject gain is +14.9 at
80 averaged repetitions but +1.2 at 5, and single trials are not reported.

## SESAME reproduction (branch `ar/SES`, `src/bci/research/sesame.py`)

Reimplemented from the paper (no code released): ATM trunk with shared subject token, 4-repetition training
averages, stage 1 (50 epochs, SubjectMix, 113 images x 9 subjects), stage 2 (30 epochs, + 6 synthetic subjects per
batch from matrix-normal mean ERPs + cohort residuals, cosine lr), five intermediate-layer heads, residual centring.
v1 omits the concept-level loss and scalp rotations (together ~4 points in the paper's ablation). Our split holds out
200 validation concepts (1454 training concepts vs the paper's 1489). Evaluated with `loso_confirm.py`: the
80-repetition test column is the paper's metric; single-trial and zero/cal300 columns are ours.

Target features (`scripts/vit_features.py`, mean-pooled patch tokens, no PCA): ViT-H-14 L10 done; ViT-bigG-14 L27
and DINOv2-g L16 pending download. InternViT-6B (the paper's main target, L20/28/31) is downloaded but not run: its
loader executes the repository's model code (`trust_remote_code`), which needs the user's go-ahead.
Running now: SES-avail (main head ViT-H L10, + ResNet-50 stage 3, low-level), LOSO-lite.

**SES-avail vs our best (ResNet stage-3 head), LOSO-lite** (`docs/experiments/loso_SESavail_vs_R3.md`): the ranking
flips with the query regime. 80-repetition test averages (the paper's metric): SESAME recipe 34.1 vs ours 21.0
(4/4 folds). Single trials: ours wins on every row and fold, test single Top-1 5.85 vs 4.69 (zero) and 7.43 vs 4.69
(cal300; SESAME uses no calibration). SESAME trains on 4-repetition averages, we train on random 1-4 averages.
Benchmark (averaged-query) rankings do not transfer to the deployment (single-trial) regime; evaluate every method
on the full ladder (1 / 5 / 20 / 80 repetitions x 0 / 30 / 300 calibration trials).

**SES (faithful heads) and SES-noIV, LOSO-lite:** 80-rep test Top-1 20.4 (SES) and 14.6 (SES-noIV), below SES-avail
(34.1) and far below the paper. Diagnosis: the raw mean-pooled targets are nearly collinear under cosine (mean
pairwise cosine InternViT L28 0.985, bigG L27 0.58, DINOv2 L16 0.50, ViT-H L10 0.50; z-scored ResNet 0.001), so the
contrastive targets barely separate images. Rerun with per-dimension z-scored targets: SES-z (queued 15:55).

| run | metric | zero | cal300 | verdict |
|---|---|---|---|---|
| MERP: subtract the user's label-free mean ERP (train and test) | 9.99 | 9.18 | 10.80 | discard (best 10.14 / 9.95) |
| MERP-hyp: + hypernetwork conditions on the mean ERP | 9.32 | 8.23 | 10.40 | discard |

**SES-z (faithful heads, z-scored targets), LOSO-lite:** 80-rep test Top-1 31.1 (raw targets 20.4; SES-avail 34.1;
ours 21.0 zero / 32.8 cal300; paper on the same 4 users 56.8). Single trial: val 5.79 vs ours 6.11 (zero) / 8.65
(cal300), 0/4 folds at cal300. Z-scoring fixed most of the collapse; the remaining gap to the paper (~26 points) is
unexplained (missing concept loss + rotations account for ~4 in their ablation; split and preprocessing differ).
Conclusion unchanged: the SESAME recipe wins on 80-repetition averages, ours wins at single trial and with calibration.

Next (2026-12-10): KRON (hypernetwork emits a Kronecker spatial x temporal adapter), SRC16 / SRC32 (per-user source
unmixing, Ossadtchi-style: encoder sees r sources from a shared + hypernetwork-corrected unmixing).

| run | metric | zero | cal300 | verdict |
|---|---|---|---|---|
| KRON: hypernetwork emits spatial x temporal (Kronecker, rank 8) adapter, both calibrated | 8.32 | 8.00 | 8.65 | discard |
| SRC16: per-user unmixing to 16 sources (shared + hypernetwork correction) | 8.25 | 7.98 | 8.52 | discard |
| SRC32: same, 32 sources | 8.60 | 8.12 | 9.08 | discard |

All three lose 1.5-1.9 points vs best (10.14 / 9.95), mostly in calibration. First runs after the 2026-12-10
container restart: control rerun of the best (MH-r3-rep2) queued to rule out environment drift.

**Is the SESAME gap in our pipeline or our SESAME code?** Our existing near-ATM baseline (`loso-base`: subject-agnostic
ATM-S + masked reconstruction, 10-fold LOSO, zero-label) scores 10.2 on 80-repetition test averages vs the paper's ATM
baseline 11.9 (per-user 5.0-14.0). Pipeline and evaluation are roughly consistent with the paper, so the ~26-point gap
is most likely in our SESAME reimplementation. Diagnostic queued: SES-z stage 1 only (no synthetic subjects), against
the paper's base pipeline (35.3).

Control after the restart: MH-r3-rep2 10.04 (9.23 / 10.85), matching 10.14 / 9.95. No environment drift: KRON, SRC16
and SRC32 are genuine negatives.

**SES-z stage 1 only** (no synthetic subjects), LOSO-lite: 80-rep test Top-1 21.6 (per user 23.0 / 14.5 / 29.0 /
20.0) vs the paper's base pipeline 35.3. Stage 2 adds +9.5 here (paper: +18.7). The gap starts in the basic
training (trunk, heads, targets, loss, batching), not only in the synthetic-subject stage. A paper-vs-code diff is
under way.

**Correction (paper-vs-code diff, 2026-12-10):** the paper's ATM 11.9 is the published ATM recipe quoted from the
literature; with SESAME's own recipe a single-head ATM reaches 34.8 / 33.4 on new users (paper Sect. 3 and 5.3).
Our 10.2 therefore only shows the EEG data are fine; the gap is in the training recipe. Main suspect: the paper's
heads output 128-d embeddings matched to a learned linear projection of the image features (Shallow Alignment),
whereas we regressed onto the full 3200-d targets. Short test: unnormalised EEG embeddings with tau 0.07 (GALA App. B)
collapse to chance here; with both sides normalised, 2 epochs give 15.5 at 80 viewings. Queued: SA1 (single-head,
128-d, learned image projection, centred InternViT L28 targets), 4 folds.
Also in the paper (App. C): recentring a new user's embeddings with their own unlabelled test trials lifts the
three-head model from 35.3 to 53.3 (single-head ATM 33.4 -> 48.9). Label-free per-user alignment is a large lever in
their pipeline; our protocol allows it.

GAIN (queued): adaptive gain whitening (Duong, Simoncelli, Chklovskii, Lipshutz, NeurIPS 2023; Duong et al.
ICML 2023): per-user F_u = I + W diag(g_u) W^T, W shared and learned through the decoding loss, gains solved
label-free from the user's spatial covariance (least-squares fit to C_u^{-1/2}), applied before the hypernetwork
adapter.

| run | metric | zero | cal300 | verdict |
|---|---|---|---|---|
| GAIN: adaptive gain whitening before the hypernetwork adapter | 10.37 | 9.25 | 11.48 | near-miss (+0.23 vs 10.14; +0.33 vs the 3-run mean 10.04); replicate queued |

**SA1 (SESAME single-head ATM, 128-d + learned image projection), LOSO-lite:** 80-rep test Top-1 31.1 (per user
38.5 / 23.0 / 38.0 / 25.0) vs the paper's single-head 33.4-34.8 (10 folds): the base recipe is now reproduced within
noise (raw-target version: 21.6). Against our best (R3): zero-label single trial val 6.60 vs 6.11 (3/4 folds),
80-rep 31.1 vs 21.0 (4/4); with calibration ours stays ahead (8.65 vs 6.60, 4/4). The 128-d InternViT target space is
better than ours without labels; our calibration machinery is better with labels. Natural next step: combine them.
Queued: SA1-rc (label-free recentring from the user's unlabelled trials), SES2 (full SESAME with the fix).

| GAIN-rep1 | 10.04 | 8.83 | 11.25 | GAIN discard: two-run mean 10.21 vs best 10.14 (+0.07 < 0.2); calibrated side up ~+0.4, zero-label down ~-0.3 |

**SA1-rc (label-free recentring from the new user's 4000 unlabelled trials), LOSO-lite vs SA1:** zero-label single
trial val 7.35 vs 6.60 (+0.75, 4/4 folds), test single 6.32 vs 5.56, 80-rep 36.9 vs 31.1 (+5.8, 4/4). Against our
best R3 without labels: 7.35 vs 6.11 single trial: the best zero-label single-trial number so far. Paper App. C reports
+15.5 at 80 repetitions; our centre comes from single-trial embeddings, which may explain the smaller lift there.
Queued: SA1-rc-cal (+ per-user spatial adapter fitted on the 300 labelled trials).

## Plan v3 under way (2026-12-10; `docs/research/plan.md`)

| run (LOSO-lite) | zero single | cal300 single | zero 80-rep | note |
|---|---|---|---|---|
| R3 (old best) | 6.11 | **8.65** | 21.0 | input-space calibration + hypernetwork init + CSLS |
| SA1-rc | **7.35** | 7.35 | 36.9 | single head, label-free recentring |
| SA1-rc-cal (E1) | 7.16 | 7.82 | 36.1 | + per-user input adapter fitted on 300 labels: +0.5 single (3/4), still below R3 (1/4); E1 gate not met |
| SES2 (E1b) | 6.84 | 6.84 | **44.4** | full SESAME with the 128-d fix; paper on these users 56.8 (gap 26 -> 12) |

Harness: `loso_confirm.py --ladder` (unlabelled n x labelled m x query repetitions k). Short tests on 2-epoch models:
30-100 labelled trials make the plain SGD calibration *worse* than none, the regime an amortised proposal targets.
E5 (proposal) development: a 4M-parameter proposal reading the full embedding covariance overfits the 9 training
users (cross-fitted episodes) and lands below the closed form; first version therefore learns only the GALA prior
(n0, shrinkage) and the inner step sizes (E5P). eigh's backward is unstable on shrunk covariances: Newton-Schulz
inverse square root instead. Queued: E4W, STACK (E2), E5P, then R3L and S-target.

**Course-brief controls** (`loso_confirm.py --controls`, `--shuffle-train`; harness ef0c901): pairing shuffle and
no-EEG noise inputs at evaluation; training on consistently mismatched pairs. Smoke test (SA1-rc-cal, 2 epochs, sub-01):
shuffled training gives exactly chance (0.5 / 2.4) with and without calibration, so recentring and calibration do not
create signal from image-side structure. Evaluation-level controls at chance within noise. Queued: 4-fold
shuffled-training control on SA1-rc-cal; `--controls` on all later LOSO runs. `topk` now counts ties pessimistically.

| run (LOSO-lite) | zero single | cal300 single | zero 80-rep | verdict |
|---|---|---|---|---|
| E4W (GALA-style whitening instead of recentring) | 6.97 | 7.95 | 34.6 | neutral vs SA1-rc-cal (-0.19 / +0.12): discard |
| **STACK** (full SESAME backbone + label-free recentring + calibration) | **8.19** | 7.44 | **47.4** | **new best without labels**: vs R3 +2.07 single (4/4), +26 at 80-rep (4/4) |

STACK ladder (val single Top-1, mean of 4 users): without labels 7.9 already from 50 unlabelled trials (n = 50 / 200 /
1000 / 4000: 7.9 / 8.1 / 7.9 / 7.1); 5-repetition queries 22%, 80-repetition 45-47%. **Calibration hurts until 1000
labels** (at n = 200: m = 30 / 100 / 300 / 1000 -> 5.7 / 5.4 / 6.8 / 8.9, vs 8.1 with none). Our labelled-calibration
step does not transfer to the stronger backbone. This is the regime the learned proposal (E5) must fix: calibration
that never hurts and helps early.

**E5P (learned prior + learned step sizes, embedding-space state, cross-fitted), LOSO-lite:** zero 7.11 vs 7.16
(SA1-rc-cal), cal300 7.22 vs 7.82 (2/4). Learned prior n0/d 2.0 -> 0.39 (trust the user's statistics sooner), rho
0.3 -> 0.48; inner step sizes for the low-rank map hit the 0.2 cap. Ladder: the embedding-space state never hurts much
at small m (m = 30: 6.3-6.5 vs 5.4-5.8 for STACK's input-adapter calibration) but cannot use many labels (m = 1000:
~6.9 vs 8.6-9.2). Verdict: neutral; the embedding-space state is too weak for labelled calibration. Kept as the
cross-fitting / meta-training infrastructure.

Why calibration hurts STACK: its calibration loss is summed over 5 heads, a 5x larger effective step than the
single-head model where calibration helped. Queued: STACKc1 (loss averaged over heads), STACKc2 (+ lr 0.02).

**STACK calibration fix confirmed (LOSO-lite):** averaging the calibration loss over the 5 heads (STACKc1) restores
calibration: cal300 7.44 -> 8.87 (4/4). Also lowering the step size to 0.02 (STACKc2) gives cal300 9.04 (4/4 vs STACK),
zero 8.15 (unchanged). **STACKc2 is the new overall best**: vs R3 zero +2.04 (4/4), cal300 +0.39 (3/4; single-trial
gain with labels within noise), 80-rep 47.3 / 52.8 (zero / cal300). Ladder (n = 200, val single Top-1, m = 0 / 30 /
100 / 300 / 1000): 8.1 / 7.5 / 7.4 / 8.5 / 9.3. Calibration still dips at 30-100 labels (-0.6 to -0.7), so a guard is
needed (e.g. hold out part of the calibration set and keep the adapter only if it helps). Controls at chance: pairing
shuffle 0.56-0.57, no-EEG 0.39-0.45 (chance 0.5).

**STACKg (calibration guard: fit on 80%, keep only if the held-out 20% loss improves), LOSO-lite:** cal300 val
9.49 vs 9.04 (4/4), but not confirmed elsewhere: test single 7.79 vs 7.84 (1/4) and ladder m = 300 averaged over n
8.41 vs 8.75. It softens the dip at m = 30 (n = 200: 7.87 vs 7.46) without removing it (no labels: 8.29). The
zero-label track differs by 0.11 although the zero-label path is unchanged: this is the backbone retraining noise
floor. Verdict: neutral, not kept.

**R3L (old best R3 on the ladder) — calibration with the hypernetwork initialisation is monotone:** val single
Top-1 at n = 200, m = 0 / 30 / 100 / 300 / 1000: 6.35 / 6.39 / 7.40 / 8.26 / 9.16 (n = 1000: up to 9.97). It never
dips, and at m = 1000 it matches or beats STACKc2 (9.2-10.0 vs 9.1-9.5), although STACKc2 is +1.7 better without
labels and 3x better at 5-repetition queries (22.6 vs 12.6). R3's calibration starts from a hypernetwork-proposed
input adapter, STACK's from zero. Next: STACK backbone + R3's hypernetwork-initialised calibration (STACK-H).
Controls at chance on all three runs (0.39-0.59).

**STACK-H (STACKc2 + R3's context hypernetwork trained jointly with the SESAME trunk), LOSO-lite: clear negative.**
Zero 5.99 vs 8.15 (0/4), cal300 6.21 vs 9.04 (0/4), 80-rep 31 vs 47. Calibration from the proposal is flat (ladder
5.6-6.5 for every m). Likely cause: with 9 training users the jointly trained hypernetwork and trunk co-adapt to
the training users' proposals (a user-identity shortcut), so a new user's proposal is off-distribution and
calibration cannot leave it at lr 0.02. R3's monotone calibration therefore does not come from the hypernetwork
alone; R3 also has a 4-layer trunk, CLIP targets and random repetition averaging. Not pursued further in input space.
Next: full 10-user LOSO for STACKc2 and R3 (headline table), then the S-users scaling study.

## Headline: full 10-user LOSO, STACKc2 vs R3 (2026-12-10)
Mean +- std over the 10 held-out users (statistical unit = user), single trial, 200-way, val = held-out user's
training-image trials (sub-08..10 were the dev users during development: their folds are slightly optimistic).

| method | zero single | cal300 single | zero 80-rep (test) | cal300 80-rep (test) |
|---|---|---|---|---|
| R3 (old best: ATM-S + hypernetwork-initialised calibration) | 7.55 +- 2.16 | 9.68 +- 2.47 | 25.3 +- 8.3 | 34.0 +- 8.4 |
| **STACKc2** (SESAME backbone + label-free recentring + calibration) | **8.76 +- 2.79** | 9.72 +- 2.68 | **45.2 +- 6.9** | **49.3 +- 6.5** |
| paired difference | **+1.20 +- 0.35 (SE), 9/10** | +0.04 +- 0.16, 7/10 | | |

Ladder (n = 200 unlabelled, val single, m = 0 / 30 / 100 / 300 / 1000): STACKc2 8.83 / 8.11 / 8.45 / 9.34 / 10.12;
R3 7.34 / 7.44 / 8.10 / 9.13 / 9.73. Repeated queries (test, no labels): STACKc2 k = 5 / 20 / 80: 22.8 / 37.9 / 45.3;
R3 14.2 / 21.3 / 24.7. Controls at chance on all 20 folds (shuffle 0.46-0.54, no-EEG 0.47-0.49, chance 0.5).
Summary: STACKc2 is better without labels (+1.2, 9/10) and far better with averaged queries; with 300+ labels both
reach ~9.7. The remaining weak spot is 30-100 labels (STACKc2 dips 0.4-0.7 below its own zero-label score).

**Shuffled-training control** (SA1-rc-cal trained on consistently mismatched pairs, 4 users): 0.32 / 0.29 single
(zero / cal300), 0.25 / 0.37 at 80-rep: chance. The label-free recentring and calibration create no signal from
image-side structure alone.

**S-target (SA1-rc single head, LOSO-lite, zero-label val single / test 80-rep):** ResNet-50 L3 (25M) 7.60 / 35.7,
ViT-H L10 (0.6B) 6.55 / 34.7, DINOv2-g L16 (1.1B) 6.74 / 31.5, bigG L27 (1.8B) 6.96 / 33.5, InternViT-6B L28 7.35 /
36.9. No scaling with target-model size: the smallest model's mid-level layer is best at single trial. What matters
is the layer's level (early/mid visual features), and combining several targets (STACK, +0.8). For the cost case,
target-model scale is not a lever; EEG data is.

## S-users: data-scaling study (STACKc2, LOSO-lite, 2026-12-10)
Grid: training users U in {2, 4, 6, 9} (random subset per fold) x fraction of training images f in {0.25, 0.5, 1}
(same subset for every user), 4 held-out users each; held-out user's unlabelled/calibration pools unchanged.

| zero-label val single (cal300) | U = 2 | 4 | 6 | 9 |
|---|---|---|---|---|
| f = 0.25 | 2.57 (3.40) | 4.42 (4.87) | 5.29 (5.87) | 5.69 (6.39) |
| f = 0.5 | 3.61 (4.42) | 5.21 (6.26) | 6.00 (7.47) | 7.02 (8.16) |
| f = 1 | 4.14 (4.96) | 5.56 (6.69) | 6.65 (8.36) | 8.15 (9.04) |

Fit acc = a + b log2 U + c log2 f + user effects (bootstrap 95% CI over held-out users):
- zero single: +1.61 [1.27, 1.94] per doubling of users, +0.82 [0.48, 1.07] per doubling of trials per user (R2 0.90)
- cal300 single: +1.71 [1.39, 1.90] vs +1.06 [0.89, 1.24] (R2 0.94)
- zero 80-rep: +12.3 [10.7, 13.6] vs +6.9 [5.9, 7.8] (R2 0.94)
Positive interaction (+0.17 single, +2.1 at 80-rep): users and trials per user are complements; no saturation
visible at U = 9.

At a fixed number of trials, more users with fewer trials each wins: e.g. 4 users x 1/2 the images 5.21 vs 2 users
x all 4.14; 9 x 1/2 7.02 vs 6 x all (more trials) 6.65. Doubling users at half the trials per user: +0.6-0.8 single.
This reverses observation 5 of plan v3 (old ATM recipe: accuracy followed the trial count, not users): the SESAME
backbone (SubjectMix, synthetic subjects) and label-free recentring turn user diversity into new-user accuracy.
Caveats: U <= 9 (extrapolation beyond is a forecast, not a measurement); f also reduces the number of distinct
images, so "trials per user" and "image diversity" are confounded; 4 held-out users.

**Accuracy vs viewings averaged (test, 1000 unlabelled trials, LOSO-lite 4 users, mean +- std; one viewing = 0.2 s
of passive RSVP; blocks of consecutive viewings, k <= 20 within one session, k = 80 spans 4 sessions):**

| k viewings (stimulus time) | 1 (0.2 s) | 2 (0.4 s) | 3 (0.6 s) | 5 (1 s) | 10 (2 s) | 20 (4 s) | 80 (16 s, 4 days) |
|---|---|---|---|---|---|---|---|
| STACKc2, no labels | 7.1 +- 1.5 | 12.2 +- 2.2 | 16.5 +- 2.9 | 22.5 +- 3.6 | 31.7 +- 4.2 | 37.8 +- 4.9 | 46.5 +- 3.8 |
| STACKc2, 300 labels | 7.8 +- 1.4 | 13.9 +- 2.3 | 18.6 +- 3.2 | 25.5 +- 4.2 | 35.5 +- 4.6 | 44.9 +- 6.1 | 52.5 +- 5.8 |
| R3, no labels | 5.8 +- 1.5 | 8.1 +- 2.4 | 10.0 +- 2.8 | 12.2 +- 3.8 | 15.8 +- 5.1 | 18.5 +- 6.9 | 23.8 +- 10.8 |
| R3, 300 labels | 7.2 +- 1.6 | 10.8 +- 2.6 | 13.4 +- 3.3 | 17.1 +- 3.8 | 22.9 +- 4.5 | 27.0 +- 5.3 | 31.0 +- 7.0 |

STACKc2 roughly doubles accuracy from 1 to 2-3 viewings and passes 30% at 10 viewings (2 s) without labels; its
advantage over R3 grows from +1.3 (k = 1) to +16 (k = 10). Validation (unseen concepts, k = 1-4) agrees.

**Per-user SIGReg (LeJEPA's isotropic-Gaussian regulariser, applied to each user's main-head embeddings during
training), LOSO-lite vs STACKc2:** weight 0.1: zero 7.77 (-0.38, 0/4), cal300 8.91 (-0.12), 80-rep 48.5 (+1.3, 3/4);
weight 0.02: zero 8.04 (-0.11), cal300 9.22 (+0.19, 3/4), 80-rep 48.1 (+0.9). Ladder unchanged within noise;
controls at chance. Verdict: discard (single trial within noise or slightly worse; small gain only at 80
repetitions). Consistent with the whitening results: forcing per-user second- and higher-order statistics to match
does not help single trials; the per-user difference that matters is the mean (recentring). SIGReg stays a candidate
as the anti-collapse term of JEPA pretraining on pooled users, a different use.

## Proposal B diagnostic: neighbouring images in the RSVP stream (scripts/overlap_diagnostic.py, 2026-12-11)
sub-01, raw-derived epochs with stream order (offline variant, MVNN), 66,480 training-image trials, window 0-1 s.
Cross-validated ridge encoding (folds by image) from CLIP ViT-H features (64 PCs) of the image at stream lag L to the
single-trial epoch, after removing each lag's image-independent response. Out-of-sample R^2 (% of single-trial
variance), whole window: own image 0.041; previous images L = -1: 0.086, L = -2: 0.031; next images L = +1..+4:
0.038 / 0.035 / 0.027 / 0.005; all neighbours together 0.221 (5x the own image).

R^2 by 100 ms bin (0-100 ... 900-1000 ms):
| lag | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 |
|---|---|---|---|---|---|---|---|---|---|---|
| -2 | 0.13 | 0.08 | 0.07 | 0.05 | 0.04 | 0.03 | 0.02 | 0.02 | 0.02 | 0.01 |
| -1 | 0.32 | 0.31 | 0.14 | 0.08 | 0.08 | 0.07 | 0.07 | 0.06 | 0.06 | 0.05 |
| 0 (own) | 0.07 | 0.39 | 0.18 | 0.11 | 0.02 | . | . | . | . | . |
| +1 | . | . | 0.05 | 0.31 | 0.14 | 0.09 | 0.01 | . | . | . |
| +2 | . | . | . | . | 0.04 | 0.26 | 0.12 | 0.08 | 0.01 | . |
| +3 | . | . | . | . | . | . | 0.03 | 0.21 | 0.09 | 0.06 |
| +4 | . | . | . | . | . | . | . | . | 0.02 | 0.17 |

Each image's information peaks 100-200 ms after its own onset and decays slowly (L = -1 still 0.05-0.08 at 500-1000
ms, i.e. 700-1200 ms after its onset). In the window where the own image is decodable (0-300 ms), the two previous
images carry more image-specific variance than the own image (0.77 + 0.28 vs 0.64). The linear 64-PC encoder
underestimates absolute R^2; the ratios are the point. Implication: explaining away the known previous images
(a display-driven system knows them) should raise single-trial SNR in the decisive window. Next: (1) check whether
the stream order can be attached to the compact release via the BIDS events (no raw EEG needed); (2) STACK with
learned neighbour explaining-away (x - sum_L G_L(f_L), G_L linear, trained jointly), LOSO-lite.

**Stream neighbours for the compact release (scripts/build_neighbours.py):** image ids at stream offsets -2, -1,
+1..+4 for every (subject, training image, stored repetition), from the BIDS events. Stored repetition r = the
(3, 0, 2, 1)[r]-th showing in (session, run, onset) order for images shown 4 times (unique best of all 24 orders by
the previous image's predictive power, sub-01); images shown 5-6 times (4%) are marked unknown. 100% agreement with
sub-01's raw-derived order. Per-user check, out-of-sample R^2 at 200-400 ms (the release array starts at 0 s): previous image 0.023-0.050% vs shuffled
-0.001%, 50-100% of the own image's 0.023-0.080%, on all 10 users.
Correction: the release's 80 test repetitions are **not** in session order (a fixed shuffle). The "k consecutive
viewings" averages of the ladder therefore mix sessions/days; they are averages of k random viewings, not k
consecutive ones. Test-set neighbours are not mapped (no fixed rule).

**Proposal B, result: negative.**
- STACK-B (learned linear explain-away map per lag, 6M parameters, trained only through the contrastive loss):
  zero 2.69 vs 8.15 (0/4), cal300 3.31 vs 9.04; the shuffled-neighbour control is equally bad (3.14 / 3.60), so the
  damage comes from the unconstrained map, not from the neighbour information: nothing ties it to the actual
  neighbour responses, and it adds a large term at test time (single-trial features, while training saw
  4-repetition means).
- Direct test of the idea with a properly fitted correction (ridge encoding model neighbours -> single-trial EEG,
  cross-validated by image), within-user linear decoder EEG -> image features, single-trial 200-way:
  sub-01 raw 1.87 / corrected 1.88 / shuffled correction 1.84; sub-08 2.96 / 2.99 / 2.94. No gain.
- Why: the neighbours' image-specific variance is large relative to the own image's (5x), but both are tiny
  relative to the single-trial noise (0.22% vs 0.04% of variance), and removing 0.2% of the noise does not change
  decodability. My earlier inference ("explaining away should raise single-trial SNR") was wrong. The stream
  structure is real (and the neighbour table is validated), but it is not a lever for single-trial decoding.

**Proposal C (pooling 49 THINGS-EEG1 users into STACK, 9 per step), LOSO-lite: negative.** zero 7.12 vs 8.15
(-1.02, 1/4), cal300 8.37 vs 9.04 (-0.66, 0/4), 80-rep 45.3 vs 47.3; ladder lower at every n x m; controls at chance.
The user-scaling law measured within THINGS-EEG2 (+1.6 per doubling) does not transfer to users from another
protocol (10 Hz RSVP, 50 ms exposure, other lab, single viewings): same outcome as with the old model (E1-E6). For
the cost case: the extra users must be recorded with the deployment protocol and hardware; cross-dataset users are
not a substitute. Not pursued further (per-dataset stems were already tried, E6: removes the harm, no gain).

**Proposal A, STACK-k (train on averages of a random 1-4 of the stored repetitions instead of fixed 4-repetition
averages), LOSO-lite vs STACKc2: positive at single trial.** Val single Top-1 zero 8.74 vs 8.15 (+0.59, 4/4), cal300
9.94 vs 9.04 (+0.90, 4/4); test single (descr.) +0.68 / +0.90 (4/4 both). Trade-off at many viewings: 80-rep
44.8 vs 47.3 (zero), 52.0 vs 52.8 (cal300); test k = 1 / 2 / 3 / 5 / 10 / 20 / 80 (zero): 7.7 / 12.5 / 16.4 / 22.3 /
30.4 / 36.6 / 44.4 vs 7.1 / 12.2 / 16.5 / 22.5 / 31.7 / 37.8 / 46.5 (crossover at ~3 viewings). Calibration curve
(n = 200, m = 0 / 30 / 100 / 300 / 1000): 8.91 / 8.25 / 9.20 / 9.70 / 10.06: helps from 100 labels on; the 30-label
dip remains (-0.66). Controls at chance. Above best by > 0.25: replicate and the 6 remaining folds queued.
STACK-k replicate (LOSO-lite): zero 8.42, cal300 9.91 (test single 7.79 / 8.54). Two-run mean vs STACKc2: zero
8.58 vs 8.15 (+0.43), cal300 9.92 vs 9.04 (+0.89): **kept, new best at single trial.** 10-fold LOSO running.
(Two of the six extra folds ran out of GPU memory at startup with two STACK-k jobs per card; requeued after freeing
the 4-repetition averages once the statistics are computed, faa1f37, memory only.)

## Headline update: full 10-user LOSO, STACK-k (2026-12-11)
| method | zero single (val) | cal300 single (val) | zero single (test) | cal300 single (test) | zero 80-rep | cal300 80-rep |
|---|---|---|---|---|---|---|
| R3 (old best) | 7.55 +- 2.16 | 9.68 +- 2.47 | | | 25.3 | 34.0 |
| STACKc2 | 8.76 +- 2.79 | 9.72 +- 2.68 | 7.31 | 8.12 | 45.2 | 49.3 |
| **STACK-k** | **9.59 +- 2.86** | **10.49 +- 2.75** | **8.10** | **9.03** | 44.7 | 50.5 |
| STACK-k - STACKc2 (paired) | **+0.83 +- 0.21 SE, 10/10** | **+0.77 +- 0.11 SE, 10/10** | +0.79 | +0.91 | -0.5 | +1.2 |

Calibration curve (val single, m = 0 / 30 / 100 / 300 / 1000): n = 200 unlabelled: 9.66 / 9.35 / 9.62 / 10.62 / 11.02;
n = 1000: 9.44 / 9.47 / 10.10 / 10.69 / 11.21 (the small-label dip is nearly gone with 1000 unlabelled trials).
Viewings (test, no labels, n = 1000): k = 1 / 2 / 3 / 5 / 10 / 20 / 80: 8.0 / 13.1 / 17.3 / 23.1 / 31.2 / 37.6 / 44.5
(random viewings across sessions; see the test-order correction above). Controls at chance (0.47-0.59).
Chance = 0.5%. sub-08..10 were dev users during development (slightly optimistic folds).

## Hypernetwork vs number of training users (R3 with vs without its context hypernetwork, 2026-12-11)
LOSO-lite, U random training users per fold (identical subsets for both arms), val single Top-1, hyp / no-hyp (diff):

| U | zero | cal300 | n200 m0 | m30 | m100 | m300 | m1000 |
|---|---|---|---|---|---|---|---|
| 2 | 3.45 / 3.35 (+0.10) | 4.29 / 3.89 (+0.40) | +0.38 | +0.47 | +0.64 | +0.99 | +0.42 |
| 4 | 5.11 / 5.36 (-0.25) | 6.61 / 6.19 (+0.43) | -0.75 | -0.19 | +0.40 | +0.32 | -0.04 |
| 6 | 5.99 / 6.29 (-0.30) | 8.15 / 7.45 (+0.70) | -0.48 | +0.15 | +0.71 | +1.06 | -0.12 |
| 9 | 6.56 / 7.87 (-1.31) | 8.95 / 8.41 (+0.54) | -1.13 | +0.21 | +0.18 | +0.48 | +0.34 |

Trend of the hypernetwork's advantage per doubling of users (bootstrap 95% CI over held-out users): zero-label
-0.58 [-0.96, -0.19]; cal300 +0.10 [-0.50, 0.47]; ladder m = 30 / 100 / 300 / 1000: -0.10 / -0.15 / -0.14 / -0.08 (all
CIs include 0). U = 9 hyp arm = R3L (same code, run earlier).
Verdict: the "hypernetwork needs more users" hypothesis is not supported. With labels, its advantage is a constant
warm start (+0.4-0.7 at 300 labels at every U); without labels it costs accuracy, increasingly with more users (the
no-hypernetwork R3 is +1.3 better at U = 9 without labels). Within U <= 9 there is no sign of amortisation improving
with user diversity.

## Cross-headset zero-shot: lab-trained STACK-k on Alljoined (consumer headset), 2026-12-11
STACK-k trained on all 10 THINGS-EEG2 users restricted to the 32 Alljoined electrodes, evaluated on all 20 Alljoined
users (`loso_confirm --heldout-root`), no alignment. 200-way, chance 0.5:

| track | val single | test single | test 80-viewing average |
|---|---|---|---|
| zero | 0.83 ± 0.24 | 0.69 ± 0.22 | 1.97 ± 1.85 |
| cal300 | 0.77 ± 0.20 | 0.67 ± 0.24 | 1.95 ± 2.09 |

Ladder: flat in n and m (val single 0.67-0.75 at n = 50-4000, m = 0-1000); 5 viewings 1.0, 80 viewings 2.0.
For scale: models trained on 17 Alljoined users reach 1.2-1.7 single trial on Alljoined dev users (AJ-R3, AJ-LL).
Verdict: the lab model barely transfers (just above chance); input-adapter calibration with 300 labels does not
recover it. Follow-up queued: label-free per-user alignment (8-SD clipping, 56 ms latency shift, channel-covariance
recolouring onto the lab users' average, the setting the whitening ideas were designed for).

### Label-free alignment of the consumer-headset users (same lab-trained STACK-k, 20 Alljoined users)
Paired over users vs no alignment (bootstrap 95% CI, users up), zero-label track; cal300 is the same within noise:

| alignment | val single | test single | test 80-viewing |
|---|---|---|---|
| none | 0.85 | 0.69 | 1.97 |
| clip (8 SD) | +0.01 | +0.00 | +0.10 |
| clip + 56 ms shift | **1.29** (+0.44 [0.26, 0.61], 18/20) | **1.37** (+0.69, 19/20) | **8.17** (+6.2 [4.2, 8.2], 19/20) |
| clip + shift + recolour | **1.37** (+0.53, 18/20) | **1.42** (+0.74, 20/20) | 7.32 (+5.4, 19/20) |
| recolour only | -0.05 | -0.01 | -0.37 |

Recolouring on top of clip + shift: +0.08 [-0.02, 0.18] val single, +0.05 [-0.00, 0.11] test single, but -0.85
[-1.67, 0.05] at 80 viewings (zero-label; cal300: +0.13 [0.02, 0.23] / +0.02 / -0.90 [-1.57, -0.18]).
Verdict: the latency shift is the lever (8 SD clipping alone does nothing; recolouring alone does nothing). With it, a
model that never saw a consumer headset reaches 1.3-1.4 single trial / 8% at 80 viewings on 20 consumer-headset
users, on a par with models trained on 17 Alljoined users (1.2-1.7 single). Covariance recolouring (whitening idea):
small single-trial gain, CI touching 0, and it costs at 80 viewings: not a robust gain. Follow-up queued: per-user
latency estimated label-free from the user's evoked GFP (xshift).

## Posterior hypernetwork on STACK-k, meta-trained on out-of-sample users (scripts/posterior_adapt.py, 2026-12-11)
10 STACK-k LOSO folds retrained with embedding dumps (loso-STACKkD: zero 9.40, cal300 10.34, = STACK-k within noise).
Offline, embedding space, frozen backbone; per held-out user the hypernetwork is meta-trained on the other 9 users'
dumps (each out-of-sample to its own fold's backbone). It maps invariant statistics of the supplied data (n, m, data
quality, offsets, leave-one-out accuracies) to the hyperparameters of a closed-form posterior (recentring strength,
ridge strength per head, head weights). Reproduction: offline recentring = harness zero on 10/10 users (one 0.05 off).
Val single Top-1, gain over recentring (bootstrap 95% CI over 10 users, users up); n = 4000 unlabelled:

| labels m, data | pooled setting | per-user LOO | hypernetwork | hyper - pooled |
|---|---|---|---|---|
| 0, single | -0.05 | 0 | -0.02 [-0.29, 0.24] | +0.03 |
| 30, single | -0.03 | +0.05 | -0.14 [-0.32, 0.05] | -0.11 |
| 100, single | +0.13 | +0.09 | +0.27 [0.03, 0.49] 8/10 | +0.14 |
| 300, single | +0.23 | +0.20 | **+0.97 [0.60, 1.35] 10/10** | **+0.73 [0.48, 1.03] 10/10** |
| 300, 2-viewing avg | +0.23 | +0.28 | **+1.39 [1.06, 1.71] 10/10** | +1.16 [0.89, 1.43] 10/10 |
| 300, 4-viewing avg | +0.63 | +0.38 | **+1.44 [1.13, 1.74] 10/10** | +0.80 [0.53, 1.13] 10/10 |
| 1000, single | +1.07 | +0.66 | +1.94 [1.49, 2.44] 10/10 | +0.87 [0.48, 1.28] 9/10 |
| 1000, 4-viewing avg | +2.97 | +2.77 | +2.53 [2.16, 2.87] 10/10 | -0.44 [-0.93, 0.02] |

n = 200 is the same within noise (m = 300 single: +0.95, 10/10). The "oracle" grid (a, lam tuned on the user's own
val queries, equal head weights) gains +0.61 at m = 300 single: the hypernetwork beats it, so per-user head weighting
is part of its gain (ablation with equal weights running).
Against STACK-k's input-space SGD calibration (same folds, n = 4000, m = 300 single): 10.41 vs 10.34, +0.06
[-0.46, 0.68], 4/10: equal, by a different route (embedding-space posterior; the two are not yet combined).
Verdict: first positive result for an amortised per-user hypernetwork on the best model. It needs labels (no gain at
m <= 30), beats the same posterior with a pooled setting or per-user leave-one-out tuning at m = 100-1000, and
cleaner supplied data (2-4 viewing averages) raises its gain from +1.0 to +1.4. Zero-label: no gain.

## Per-user latency for the consumer headset (xshift), 20 Alljoined users
Shift estimated label-free per user (evoked GFP matched to the lab users'): mostly 12 samples (48 ms; range 32-120 ms,
one at the 120 ms bound). Vs the fixed 56 ms shift: single trial -0.04 [-0.28, 0.18] (zero) / +0.02 (cal300); 80
viewings +1.6 [-0.7, 4.1] / +2.0 [-0.4, 4.8]. Neutral: the fixed population shift captures it.

### Head-weight ablation and the pre-registered decision for the posterior hypernetwork (2026-12-12)
Equal head weights (hypernetwork sets only recentring and ridge strengths): m = 300 single +0.76 (vs +0.97 with
weights; weights add +0.20 [0.03, 0.36], 8/10); m = 100 -0.01 (weights add +0.28); m = 1000 +1.75 (+0.19). With 2-4
viewing averages the weights add nothing (+0.01 to +0.10). Most of the gain is the per-user, per-head posterior
strengths.
Decision rule, fixed before the run: STACK-kP (input calibration + amortised posterior, 10-fold LOSO, paired with plain
calibration on the same model, track cal300_nopost) is kept if cal300 - cal300_nopost > +0.2 val single, confirmed
by a replicate (two-run mean). Otherwise the hypernetwork conclusion is: amortised posterior tuning beats per-user or
pooled tuning in embedding space, but adds nothing to the best model's calibration. Either way, no further variants.

### STACK-kP result (10-fold LOSO, paired on the same models), 2026-12-12
cal300 (input calibration + amortised posterior) vs cal300_nopost (plain STACK-k calibration), val single:
11.40 vs 10.58, **+0.81 [0.38, 1.30], 8/10** (per user: +0.50 +0.85 -0.05 +0.90 +0.15 +1.50 +2.05 +0.35 0.00 +1.90).
Test single +0.57 [0.21, 0.88] 9/10; test 80-viewing -0.05 [-1.8, 1.7] (no gain at 80 viewings). Zero-label 9.39
(the posterior needs labels; STACK-k run: 9.59).
Ladder (val single, STACK-kP / STACK-k from its own 10-fold run, unpaired), n = 1000 unlabelled:
m = 0 9.33 / 9.44, m = 30 10.21 / 9.47, m = 100 11.11 / 10.10, m = 300 11.60 / 10.69, m = 1000 12.22 / 11.21;
test 5 viewings m = 300 27.3 / 26.1, m = 1000 29.3 / 26.9. The ensemble also helps at 30 labels (+0.7), where the
posterior alone did not.
Pre-registered rule: first run passes (+0.81 > +0.2); replicate (loso-STACKkP-rep) queued before keeping.
Replicate (loso-STACKkP-rep): +0.88 [0.52, 1.29] val single, 10/10; test single +0.51 [0.29, 0.70] 9/10; 80 viewings
-0.10. Two-run mean paired gain: **+0.85 [0.48, 1.28], 10/10 users**. Decision (pre-registered rule): **kept**.
New best (branch ar/STACKkP), 10-fold LOSO two-run means, val single: zero 9.40, cal300 **11.41** (plain STACK-k
calibration on the same models 10.56); test single 8.02 / 9.48.
Hypernetwork conclusion: an amortised per-user posterior, meta-trained on out-of-sample users and outputting the
hyperparameters of a closed-form embedding-space posterior, adds +0.85 to the best model's calibration (30-1000
labels: +0.7 to +1.0), none without labels and none at 80 viewings. Earlier hypernetworks (input-space proposals
trained on the backbone's own, in-sample users) did not help. Not tested (10 users): a large hypernetwork that outputs
the per-user parameters themselves.

## STACK-kP on the consumer headset (20 Alljoined users, lab-trained, 2026-12-12)
STACK-kP trained on the 10 lab users (32 shared channels); posterior hypernetwork meta-trained on all 10 lab users'
dumps (all.pt, never saw consumer data). Paired on the same model, 20 users, cal = plain input calibration (300 labels):

| alignment | metric | zero | cal | cal + posterior | posterior gain |
|---|---|---|---|---|---|
| clip + 56 ms shift | val single | 1.28 | 1.25 | **1.37** | +0.12 [0.01, 0.22], 14/20 |
| | test single | 1.38 | 1.40 | **1.49** | +0.09 [0.02, 0.18], 12/20 |
| | test 80 viewings | 8.10 | 8.02 | **10.15** | +2.13 [1.22, 3.13], 15/20 |
| none | val single | 0.85 | 0.80 | 0.87 | +0.06 [-0.03, 0.17] |
| | test 80 viewings | 1.97 | 1.92 | 3.02 | +1.10 [0.60, 1.63] |

Ladder (clip + shift, n = 1000), m = 0 / 300 / 1000: val single 1.32 / 1.29 / 1.50; test 80 viewings 8.1 / 9.7 / 11.2.
Verdict: on a new device, input calibration does nothing while the lab-trained posterior still adds a little (+0.1
single, +2.1 at 80 viewings, CIs above 0). Best lab-only result on the consumer headset: 1.4-1.5 single trial,
10-11% at 80 viewings (chance 0.5), without any training data from the device. The 56 ms shift remains the main lever.

## S-users on STACK-kP (LOSO-lite, f = 1, same user subsets as the STACKc2 study), 2026-12-12
Val single Top-1 by number of training users U (U = 9: the 10-fold runs' folds 01/03/05/07), slope per doubling of
users (bootstrap 95% CI over held-out users):

| model / track | U = 2 | 4 | 6 | 9 | per doubling |
|---|---|---|---|---|---|
| STACKc2 zero | 4.14 | 5.56 | 6.65 | 8.15 | +1.82 [1.27, 2.32] |
| STACKc2 cal300 | 4.96 | 6.69 | 8.36 | 9.04 | +1.95 [1.50, 2.23] |
| STACK-kP zero | 4.04 | 6.64 | 7.37 | 8.47 | +2.02 [1.33, 2.62] |
| STACK-kP cal (plain) | 5.39 | 7.75 | 8.82 | 10.11 | +2.16 [1.85, 2.47] |
| STACK-kP cal + posterior | 6.56 | 8.65 | 9.90 | 10.77 | +1.97 [1.43, 2.52] |

80-viewing average: +13.4 [10.6, 15.6] per doubling (zero), +12.7 (cal + posterior).
Posterior gain by U: +1.17 / +0.90 / +1.07 / +0.66, trend -0.19 [-0.48, 0.12] per doubling: flat, already present
with 2 training users (its hypernetworks were meta-trained on 9-user models' dumps).
Verdict: the user-scaling law holds on the new best model (~+2 points single trial per doubling of in-protocol users,
no saturation visible at 9). The posterior's gain does not depend on the number of training users. Forecast (log-
linear extrapolation, not a measurement; noise ceiling ~20% single trial): 18 users ~12.8, 36 users ~14.7 single trial
with 300 labels.

## Caveat found while finalising (2026-12-12): LOSO replicates reused the training seed
`scripts/ar_run.sh` gives a replicate another training seed only for tags ending in `-rep<digit>` and only
`benchmark.py` read it; `loso_confirm.py` always trained with seed 20261208. So every LOSO "replicate" in this log
(e.g. STACKk-rep, STACKkP-rep) retrained with the same seed and differed only by GPU non-determinism (per-user
run-to-run differences of 0.05-0.8 points). Those replicates show robustness to retraining, not to the seed; seed
variance may be larger. The paired posterior gain (+0.85, on/off on the same model) is unaffected. Fix: `--train-seed`
(commit 63130c1); the final STACK-kP run (loso-STACKkP-final: controls, ladder, saved models) uses seed offset 2, so
the reported STACK-kP numbers pool two seeds (0, run twice; 2).

## Final STACK-kP run (seed offset 2, controls, ladder, saved models), 2026-12-12
New seed: zero 9.54, cal300 11.37, cal300 without posterior 10.69; posterior gain +0.68, 9/10 (seed 0 runs: +0.81,
+0.88). Pooled over the three runs: zero 9.45 ± 2.52, cal300 11.40 ± 2.75 val single; test single 8.02 / 9.51;
posterior on vs off +0.79 [0.46, 1.15], 10/10. Controls at chance (pairing shuffle 0.55-0.57, no-EEG 0.40-0.46;
training shuffle 0.29-0.32); shuffled calibration labels 4.88 ± 1.50, below the zero-label 9.54 (the calibration
gains need correct labels). Models: /workspace/data/bci/models/STACKkP/sub-XX.pt (25 MB each). Tables and figures:
docs/experiments/final_results.md.
