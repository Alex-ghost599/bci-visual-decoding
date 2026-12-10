# Plan v3: amortised per-user adaptation that scales with users seen, bridged from favourable settings to deployment


Status: current plan, 2026-12-10. Supersedes `plan_v2.md` (kept for its cost ledger, gates and data inventory).
## Context
The user asked me to step back: write down the core observations, read them as someone shipping an EEG product would,
and combine them into a plausible method. The user still favours "a hypernetwork proposes per-user parameters, then the
pipeline adapts in a few steps, with the proposal trained for that". They also said downstream usefulness comes before
their preferences.

Then the user added: aim for an ambitious, scalable vision. Show it first in slightly unrealistic settings and bridge
gradually towards realism. A justified cost case for collecting more data makes everything afterwards easier to defend.

This plan replaces Plan v2: its data-scaling route was gated, and gate G1 failed (cross-dataset trials don't add to the
backbone). Here scaling is re-aimed at the adapter.

## Core observations so far

THINGS-EEG2, new user, 200-way retrieval of the presented image. "Single trial" = one viewing of the image; "80-rep" =
EEG averaged over 80 viewings before decoding. "4/4" = better on all 4 held-out users.

1. **Target space is the biggest lever.**
   - **The target space:** a 128-d embedding matched to a learned linear projection of intermediate vision-model
     features (InternViT-6B layer 28).
   - **The model using it (SA1, the reproduced SESAME base):**
     - beats our best model without labels: 6.6 vs 6.1 single trial, 31 vs 21 at 80-rep;
     - is within noise of the paper's own single-head result (31 on our 4 users vs 33-35 over 10).
   - **Earlier signs pointing the same way:**
     - an extra contrastive head onto low- or mid-level image features gave our last big gain (+2.9 test single, 4/4);
     - z-scoring the targets alone moved SESAME from 20 to 31.
2. **Label-free per-user alignment works in embedding space, not in input space.**
   - **Embedding space, no labels needed (both positive):**
     - recentring a new user's embeddings on their own unlabelled trials: +0.75 single trial (4/4), +5.8 at 80-rep;
     - inductive CSLS: +0.35.
   - **Input space, every per-user transform tried (all neutral or negative):**
     - mean-ERP subtraction, mean-ERP into the hypernetwork, Kronecker spatial x temporal adapter;
     - source unmixing to 16 or 32 sources: -1.5 to -1.9;
     - adaptive gain whitening: +0.07 after the replicate.
   - **Likely reason:** MVNN already whitens each session, so what differs between users is in the representation, not
     the sensor statistics.
3. **Labels help through calibration.**
   - One minute (300 trials) is the largest single-trial gain in our model: 6.1 -> 8.7 on LOSO-lite.
   - The hypernetwork's measured value is as the *starting point* for that calibration: +0.76, 10/10 folds.
   - With no labels the hypernetwork adds nothing.
   - MAML-style learned calibration (one differentiable step on the input adapter) did not beat "hypernetwork
     initialisation + plain SGD".
4. **Benchmark rankings don't carry over to deployment.**
   - SESAME-style methods win at 80-rep and lose or tie at single trial. The paper's own synthetic-subject gain
     shrinks from 15 points at 80-rep to 1.2 at 5-rep.
   - The noise ceiling is about 20% single trial, so the 7-9% we have is about half of what's attainable.
5. **Data scaling doesn't add on its own.**
   - Accuracy follows the trial count, not the number of users.
   - Pooling other datasets is neutral, including with per-dataset input layers.
   - The consumer headset (Alljoined) carries 2-4x less signal per trial, and its responses lag by 56 ms.

## How someone deploying this would read it
- **They need a curve, not one number:** accuracy against how long the new user has worn the device (unlabelled
  minutes) and how many labelled trials they gave. Labelled time costs users and is what they skip first. Unlabelled
  wear time is free.
- **Per-user state must be small and fast:** kilobytes, set in seconds, on-device, no backbone retraining. It must be
  refreshable when the cap is put back on (session drift).
- **Repetitions are realistic only in small numbers:** k = 1-5 for selection/search interfaces, never 80. 80-rep numbers
  are for comparison with the literature only.
- **What matters for value:** zero labels working out of the box, smooth gains with passive use, cheap optional
  calibration, and robustness across sessions and headsets. Peak accuracy alone does not.

## The ambitious, scalable vision (user direction, 2026-12-10)
**Aim:** an ambitious, scalable vision. Show it first in favourable settings, bridge step by step to deployment
realism, and above all produce a quantitative case for collecting more data.

**The vision: a decoder that gets better the more people it has seen and the longer a new person wears it.**
- **Shared backbone:** maps EEG into the representation space of large vision models.
- **Amortised adapter:** a hypernetwork that turns any amount of a new user's data (unlabelled wear, a few labels) into
  per-user parameters, refined in a few steps.

**Why it scales:**
- **The backbone scales with trials:** shown (trial-count law).
- **The amortised adapter should scale with the number of *users/sessions/devices seen*:** each is one meta-training
  task. Untested; this is the main new scientific claim.
- **What it reframes:**
  - Gate G1 failed: cross-dataset trials didn't help the backbone. They may still help the adapter (task diversity).
  - SESAME-style synthetic subjects become cheap extra *tasks* for training the adapter, not backbone augmentation.

**The cost case it produces:** fitted scaling laws, each priced in recording hours (lab EEG vs consumer headset).
These turn "collect more data" into a forecast of points per recording hour:
1. **Accuracy vs training users U** at a fixed total of trials. This tells a collection budget whether to recruit many
   users with short sessions or few users with long ones. It's the decision a data-collection proposal has to defend.
2. **Accuracy vs trials per user** (have it: ~log-linear).
3. **Accuracy vs target-model scale.** Cheap, all features extracted: ResNet-50 → ViT-H → bigG → DINOv2-g →
   InternViT-6B.
4. **Test-time scaling:** accuracy vs a new user's unlabelled wear time n and labelled trials m. This gives the
   time-to-usable figure a product needs.

**Bridging favourable settings to realism.** Every method is reported on every rung:

| rung | queries | new user's data | recording | why |
|---|---|---|---|---|
| R0 favourable | 80-rep average | 4000 unlabelled + 300-1000 labelled | lab, same session | comparable to the literature (SESAME, GALA) |
| R1 | 5-rep average | 1000 unlabelled + 100 labelled | lab | selection / search interfaces |
| R2 | single trial | 200-1000 unlabelled + 0-30 labelled | lab | plug-and-play |
| R3 | single trial | 200 unlabelled, 0 labels | new session or cap re-donned; causal preprocessing | daily use |
| R4 | single trial | as R3 | consumer headset (Alljoined, 20 users) | product |

**The claim to defend:** the amortised adapter's advantage over the simple stack (E2) grows with users seen, and
persists or grows towards R3/R4. Then the scaling forecasts justify collecting data on consumer devices.

## Combined method: amortised few-step adaptation in embedding space
This keeps the user's hypernetwork-proposal idea but moves it to where the evidence says adaptation pays:
1. **Backbone:** the SESAME-style trunk with 128-d heads onto intermediate vision-model features (SES2 / SA1 code in
   `src/bci/research/sesame.py`, branches `ar/SA1*`, `ar/SES2`), frozen at test time.
2. **Per-user state φ_u (small):**
   - an embedding-space affine per head (centre u, plus low-rank whitening/rotation in 128-d);
   - optionally a low-rank input adapter (rank 8).
   - Total: a few thousand numbers.
3. **Proposal:** a hypernetwork reads the user's unlabelled context (n trials) and outputs φ_u⁰. It reuses
   `HyperAdapter` (`src/bci/research/method.py`) with pooled-embedding statistics as input (mean, covariance of the
   128-d embeddings) instead of the sensor covariance. The closed-form recentring is the baseline the proposal must
   beat. Shrinkage for small n and the single-trial-to-averaged-query shift are what it can learn.
4. **Few-step adaptation:** K ∈ {0, 1, 5, 20} steps from φ_u⁰:
   - with labels: contrastive loss on the calibration trials (as in SA1-rc-cal);
   - without labels: hubness-corrected (CSLS) self-training or a Sinkhorn registration onto the gallery (GALA-style).
5. **Training the proposal:**
   - Episodes over training users: sample a context size n ∈ {50…4000} and a calibration size m ∈ {0, 30, 100, 300}.
   - Run K first-order steps from the proposal, take the loss on that user's held-out trials, and backpropagate into the
     hypernetwork (first-order MAML, plus a learned per-parameter step size).
   - This is cheap because φ_u is small and lives on the frozen embedding.

**Risk, stated plainly:**
- Our earlier MAML and hypernetwork variants failed at zero-label; all of them acted in input space.
- Kill criterion: if the trained proposal doesn't beat closed-form recentring + CSLS + plain SGD calibration at n ≤ 500
  or m ≤ 100 (the low-data regime, where amortisation should matter most), drop the hypernetwork. Ship the simple
  stack and report the negative result.

## Experiment ladder (each step gated on the previous one)
| step | run | question | gate to continue |
|---|---|---|---|
| E1 (running) | SA1-rc-cal | does our calibration add on top of the SESAME target space + recentring? | cal300 ≥ our 8.7 (R3) on LOSO-lite |
| E1b (running) | SES2 | full SESAME with the fix: how close to the paper (~57 at 80-rep on these users)? | informs backbone choice (1 vs 5 heads) |
| E2 | STACK | best backbone + recentring + CSLS + calibration, no hypernetwork: the simple baseline | becomes the new best if ≥ R3 at zero and cal300 |
| E3 | ladder harness | `scripts/ladder_eval.py`: n ∈ {0, 50, 200, 1000, 4000} × m ∈ {0, 30, 100, 300, 1000} × k-rep ∈ {1, 2, 5, 20, 80} on saved models | none (tooling) |
| E4 | EMB-STATE | per-user embedding affine (centre + low-rank whitening) solved label-free; then K SGD steps with labels | beats E2 on ≥ 2 rungs, 4/4 folds |
| E5 | PROPOSAL | hypernetwork proposal + first-order few-step training (above) | beats E4 at small n/m (kill criterion) |
| E6 | sessions/headset | E5 vs E2 on Alljoined (consumer headset, 20 users) and cross-session refresh | reported either way |

**Scaling and data-cost studies.** They run alongside E2-E5 on GPUs 0-1 and reuse the `V-*` subset patch.
| study | design | cost |
|---|---|---|
| S-target | the best backbone with each target model (ResNet-50 L3, ViT-H L10, bigG L27, DINOv2-g L16, InternViT L28), LOSO-lite, x model parameter count | ~5 x 1 h GPU, features exist |
| S-users | training users U ∈ {2, 4, 6, 9} at fixed total trials, 2 seeds; adapter (E5) vs simple stack (E2) | ~16 runs x 20 min |
| S-tasks | add synthetic users (matrix-normal mean ERP + cohort residual, from SESAME) and THINGS-EEG1's 49 users as *adapter* tasks only (backbone unchanged) | ~6 runs; tests whether cheap tasks substitute for real users |
| S-testtime | the E3 ladder grid on saved models; fit accuracy = f(n, m, k) | evaluation only |
| Forecast | fit each law with bootstrap intervals over users; express predicted gains per recording hour, lab vs consumer headset; ledger entry in `docs/research/plan.md` | analysis |

**Stop exploring:**
- input-space per-user transforms (5 negatives);
- naive cross-dataset pooling;
- synthetic subjects as a single-trial lever.

## Critical files
- **Method code:** `src/bci/research/sesame.py` (worktrees `ar/SA1-rc-cal`, `ar/SES2`). New branches stack on the
  winning one.
- **Reuse:**
  - `HyperAdapter`, `Predictor` with inductive CSLS, and the `adapt()` calibration loop (`src/bci/research/method.py`);
  - `scripts/loso_confirm.py`, `scripts/summarise_loso.py`, `scripts/ar_queue.sh`.
- **New:**
  - `scripts/ladder_eval.py`, built from `loso_confirm.py`'s data loading;
  - a `--save-model` path in `loso_confirm.py`. Save the state_dict only; the feature tables are reloaded from
    `features/`, which keeps each model small.

## Verification
- **Every claim:** LOSO-lite (4 held-out users) with per-fold wins. Headline results on full 10-fold LOSO. Test numbers
  are descriptive.
- **Ladder curves:** bootstrap intervals over users. Report time-to-accuracy (seconds of unlabelled wear / labelled
  trials needed to reach X%).
- **Regression gate:** `PYTHONPATH=src pytest -q tests` keeps passing.
- **Docs:** each result goes into `docs/experiments/autoresearch_log.md` and the plan doc ledger. Update the Claude Doc
  when the doc tools are available again (they are disconnected now).
