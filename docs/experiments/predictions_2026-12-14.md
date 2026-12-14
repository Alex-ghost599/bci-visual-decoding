# Registered predictions for the cheap data analyses (2026-12-14)

Written and committed **before** running the analyses of `docs/research/report_paper_blueprint.md` (§6 T1, §7).
Each prediction has an ID, a pass criterion, and whether it is genuinely prospective.

"Seen" means a related number was already looked at, so the prediction is not fully blind. Results go to
`docs/experiments/data_nature_results.md`, with one verdict per ID: pass, fail, or not run.

Conventions:
- Accuracies are validation single-trial Top-1 (%), mean over the 10 held-out users, on the saved STACK-k (M3) / STACK-kP (M4) models and embeddings, unless stated otherwise.
- "Day 1" = sessions 1-2 = training repetitions {1, 3}; "day 2" = sessions 3-4 = repetitions {0, 2}.
- The rep → day map was checked on 2026-12-14 for all 10 users: in every user the most similar repetition pair is {1,3} or {0,2}.

## A. Recording structure (T1-1)

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| A1 | Every user has 4 sessions, 2 per day on 2 different days | 10/10 users | sub-01 seen |
| A2 | One session (first to last scan, plus the final 5-min rest) lasts 2.0-2.5 h | all 40 sessions in [1.8, 2.7] h | sub-01 seen |
| A3 | Room time per training presentation (train runs only, breaks included) is 0.30-0.34 s | every user's mean in range | sub-01 seen |

## B. Variance components over user ⊃ day ⊃ session (T1-9)

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| B1 | The per-user embedding offset (mean embedding minus mean target) is mostly a user trait. Day-to-day variation of the offset within a user is small next to between-user variation. | σ²_day\|user / σ²_user < 0.10 (mean over heads) | no |
| B2 | Image-specific responses repeat across days almost as well as within a session | cross-day repeat reliability ≥ 85% of same-session reliability, in every user | partly: raw cosines show a 5-15% same-session bump |
| B3 | Users whose offset lies far from the population perform worse without labels | Spearman ρ(distance, zero-track val Top-1) < 0 | no |

## C. Cross-day calibration transfer (T1-2)

Unlabeled and labeled pools are restricted to day-1 repetitions, and queries are taken from day 1 or day 2. Same-session vs other-session is compared where the session map allows.

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| C1 | Recentering estimated on day 1 works on day 2 | day-2 minus day-1 query accuracy ≥ −0.3 pp (mean) | **yes**: quick check gave 9.43 / 9.29 / 9.37 (same session / other session same day / other day) |
| C2 | The posterior (hypernetwork, m = 300 labels from day 1) transfers to day 2 | loss ≤ 0.3 pp vs same-day queries, and posterior − recentering > 0 on day 2 for ≥ 8/10 users | no |
| C3 | 300 labels from one contiguous block (one run of one session) are as good as 300 scattered labels | contiguous − scattered ≥ −0.3 pp | no |
| C4 | The input adapter (if run on GPU) transfers across days like the posterior | loss ≤ 0.3 pp | no |

## D. Single-trial signal, ceiling, timing (T1-4, T1-5)

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| D1 | Image-specific variance (between-repeat covariance) is below 1% of single-trial variance | 10/10 users | sub-01 seen (0.37%) |
| D2 | A CPU port of the noise ceiling reproduces the earlier per-user values | within ±1.5 pp per user | values seen |
| D3 | **Pre-specified statistic:** Spearman ρ between the per-user ceiling (k = 1) and M4 cal300 test single-trial Top-1 is positive; at k = 80 it is lower | ρ_k1 ≥ 0.5 and ρ_k80 < ρ_k1 | **yes**: earlier ρ 0.43-0.59 seen; not prospective |
| D4 | Time-resolved within-user decodability (20-ms bins) peaks between 80 and 200 ms | 10/10 users | no (literature) |
| D5 | Decodability after 500 ms is small | mean over bins ≥ 500 ms < 25% of the peak | no |

## E. Channel and time occlusion on the saved M4 models (T1-6, GPU)

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| E1 | Removing the 17 parieto-occipital channels hurts far more than removing an equal number of frontal channels | drop_posterior > 2 × drop_frontal | no |
| E2 | No eye-movement shortcut: removing Fp1/Fp2 changes accuracy little | drop ≤ 0.3 pp | no |
| E3 | Information sits early | occluding 0-0.4 s drops accuracy by > 50%; occluding 0.5-1.0 s drops it by ≤ 1 pp | no |

## F. Averaging model and statistics (T1-8, T0-5, T1-14)

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| F1 | 1/d′² = a/k + b fits each user's test k-curve | R² ≥ 0.95 for ≥ 9/10 users | pooled fit seen |
| F2 | Pure averaging (b = 0, d′ ∝ √k) is rejected | b > 0 with a bootstrap CI excluding 0, for ≥ 9/10 users | pooled seen |
| F3 | The crossover k* = a/b, where trial noise equals non-averaging error, is small | mean k* in [2, 6] (zero track) | pooled 3.4 seen |
| F4 | The posterior gain vanishes at k = 80 | \|on − off at k = 80\| ≤ 0.5 pp (mean) | partly seen |
| F5 | "Users rank almost identically across M1-M4 (Spearman ≥ 0.87 with M4)", `main.tex:399` | reproduces from the JSONs | not checked before; keep or delete |

## G. Evaluation-only ablations on embeddings (T1-3)

| ID | Prediction | Pass if | Seen? |
|---|---|---|---|
| G1 | No recentering (n = 0) is worse than recentering from 50 trials | n50 − n0 in [0.4, 1.0] pp, ≥ 8/10 users | similar number seen on an older model (+0.75) |
| G2 | A hypernetwork that sees only (n, m) recovers part of the full hypernetwork's gain over the pooled setting at m = 300 | ≥ 50% of the gap | no |
| G3 | Dropping any single head costs little; the InternViT L28 head costs most | max drop ≤ 0.5 pp; argmax = L28 | no |
