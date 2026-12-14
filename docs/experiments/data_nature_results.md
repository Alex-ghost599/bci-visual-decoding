# Data-nature analyses: results against the registered predictions (2026-12-14)

The predictions were registered in `docs/experiments/predictions_2026-12-14.md` (commit 168520e) before any analysis ran.

- **Scripts:** `scripts/data_nature/*.py`. Every computation ran through `slot.sh` (3 single-thread CPU slots); occlusion and the input-adapter part of the cross-day analysis used GPU 1.
- **Numbers:** `/workspace/data/bci/data_nature/<analysis>.json`, with per-user values and figure-ready curves.
- **Verification:** each analysis was reviewed by an independent adversarial verifier. All 7 were judged free of material errors. Their wording and caveat points are folded in below.
- **Conventions:** mean ± population SD (ddof=0) over the 10 users. CIs are percentile bootstraps over users (10k resamples). "k/10" counts users in the stated direction.

**Score: 17 of 26 predictions pass and 9 fail** (corrected 2026-12-14: an earlier count said 16 and 10; the verdict table below is unchanged). The verdicts are as registered and the criteria were not changed. Where a registered contrast turned out to be confounded, the controlled contrast is given next to it and labelled as post hoc.

## Verdicts

| ID | Verdict | Number |
|---|---|---|
| A1 | fail | 9/10 users have 2 + 2 sessions on 2 dates. sub-02 has 3 dates: ses-01 was recorded 6 days after ses-03/04. |
| A2 | fail | Session length 2.43 ± 0.26 h, range 2.02-3.14 h. 34/40 sessions fall in [1.8, 2.7] h; all 4 of sub-10's are longer. |
| A3 | fail | Room time per training presentation is 0.346 ± 0.025 s (0.311-0.383); 4/10 users fall in [0.30, 0.34]. It also fails when breaks between runs are counted (0.318-0.480). |
| B1 | pass | σ²_day\|user / σ²_user = 0.0005, CI [−0.027, 0.030]. The session-level term is 7.0% of σ²_user, CI [4.7, 12.9]%. |
| B2 | pass (embeddings) | Cross-day / same-session repeat reliability is 0.965 ± 0.013, ≥ 0.94 in 10/10 users. Inconclusive in input space (0.92, CI [0.83, 1.02]). |
| B3 | fail | Spearman ρ(offset distance, zero-track Top-1) = +0.25. The predicted sign was negative. |
| C1 | fail (confounded) | day-2 − day-1 queries with a day-1 pool: −0.36 [−1.07, 0.27]. The all-day pool already gives −0.34, so day-2 trials are simply harder. Controlled transfer loss (post hoc): −0.03 [−0.10, 0.04]. |
| C2 | fail (confounded) | Registered loss −0.55. Gain over recentering on day 2: +0.83, 9/10 (passes). Controlled transfer loss (post hoc): −0.20 [−0.30, −0.11]. |
| C3 | pass | A contiguous 300-label block vs scattered labels: +0.01 [−0.06, 0.08]. |
| C4 | fail (confounded) | Registered −0.59 (recentering alone gives −0.49 on the same contrast). Controlled adapter loss (post hoc): −0.11 / −0.28. On the other day the adapter keeps 93% of its gain over recentering. |
| D1 | pass (release space) | The image-specific share of single-trial variance is 0.21 ± 0.07% (SNR ≈ 1/535), below 1% in 10/10 users. In the whitened space it is below 1% in only 8/10. |
| D2 | pass | The CPU port reproduces the earlier ceilings within 0.05 pp: 20.07 ± 8.74. |
| D3 | pass (not prospective) | ρ(ceiling, M4 cal300 test k=1) = 0.59, CI [−0.10, 0.96]; at k=80, ρ = 0.01. |
| D4 | pass | Peak decodability in the 100-120 ms bin for 10/10 users; onset at 60-80 ms in 10/10. |
| D5 | pass | After 500 ms decodability is 0.8% of peak above chance (raw ratio 0.13). |
| E1 | pass | Occluding 17 parieto-occipital channels costs 8.49 pp (89%); 17 frontal channels cost 0.03 pp. |
| E2 | pass (weak test) | Fp1/Fp2 cost −0.05 pp. The release is whitened, so zeroing channels doesn't fully remove the scalp signal. |
| E3 | fail (marginal) | Occluding 0-0.4 s costs 91%, but 0.5-1.0 s costs 1.05 pp (CI [0.76, 1.30]) against the 1 pp limit. |
| F1 | pass | 1/d′² = a/k + b gives R² ≥ 0.95 in 10/10 users (zero track) and 9/10 (cal300; sub-04 0.948). |
| F2 | pass | b > 0 in 10/10 users. Pure √k scaling gives R² ≈ −10. The conservative worst-case noise bound gives 8/10. |
| F3 | pass | k* = a/b = 3.61 ± 1.15 (range 2.5-6.3) zero; 3.46 cal300. |
| F4 | pass | Posterior on − off at k=80: +0.05 pp, CI [−1.40, 1.58]. No detectable gain, though not an equivalence result. |
| F5 | pass | Spearman ρ of user rankings with M4 (validation): ≥ 0.90 (M1-M3). It doesn't hold for M0 (0.48) or on test for M1 (0.72). |
| G1 | pass (narrow) | Recentering n=50 vs none: +0.41 [0.08, 0.73], 8/10. With 5 instead of 10 draws it gives 0.399 (a fail). sub-04 and sub-08 are hurt at every n. |
| G2 | pass | A hypernetwork that sees only (n, m) recovers 76% [56, 91] of the full net's gain over the pooled setting at m=300, and 93% at m=1000. |
| G3 | fail | Dropping the bigG L27 head costs the cal300 posterior 0.51 pp, more than the predicted ≤ 0.5 pp, and the most important head is bigG, not the predicted InternViT L28 (L28 costs 0.39). On the zero track both hold. |

## What the analyses establish

### 1. The recording, and what a user costs (A)
- **Every session has the same layout:** rest → test run (about 23.5 min) → 5 training runs → rest, with 16,710 training presentations per session.
- **Days:** two sessions per day, about 2.2 h apart. The two days are 1-4 days apart, except sub-02 (dates 03-18, 03-19 and 03-25).
- **Room time per presentation:** 0.346 s, of which 0.20 s is stimulus. About 41% of training-run time has no stimulus, mostly the pauses between 20-image sequences.
- **Per user:** 9.7 ± 0.9 h in the room and 8.0 h of task runs, against 4.61 h of stimulus. The report's "4.6 h" is stimulus time.
- **Calibration in room time:** 300 labels = 1.7 min; n = 4000 unlabeled = 23 min.

### 2. How much is in a single trial, and where (D, E)
- **Signal-to-noise ratio:** 0.21% of a single trial's variance is image-specific (SNR ≈ 1/535 in release space; the earlier sub-01 raw-pipeline value was 0.37%).
- **Within-user template-matching reference:** 20.1% Top-1 at k=1 over 63 channels and 32.2% over the 17 parieto-occipital channels. Adding uninformative channels hurts nearest-template matching, so neither number is a strict ceiling.
- **M4 reaches 0.54 ± 0.16 of each user's 63-channel reference** with 300 labels (test, single trial).
- **When:** decodability starts at 60-80 ms, peaks at 100-120 ms (with a second bump at 180-200 ms at k=10), and falls to about chance after 500 ms.
- **Where:** frontal channels are at chance even at k=10.
- **The trained new-user model agrees:**
  - parieto-occipital occlusion costs 89%, frontal 0%;
  - 100-200 ms is the most important window (−60%), then 200-300 ms (−45%);
  - 0.5-1.0 s still carries about 1 pp, likely partly the next images' responses, since onsets come every 200 ms.

### 3. Averaging (F)
- **The model fits:** separability follows 1/d′² = a/k + b well. Error that does not average away (b) equals trial noise (a/k) at k* ≈ 3.6 viewings.
- **Pure averaging is rejected:** a 1/√k law predicts 85.9% at k=10; the observed value is 31.1%.
- **Consequences:**
  - Gains from changes that act on trial noise (training on 1-4-viewing averages, the posterior) appear at k=1 and are undetectable at k=80. The posterior adds +0.55 at test k=1 (9/10) and +0.05 [−1.45, 1.53] at k=80.
  - M3 − M2 is +0.79 (10/10) at k=1 and −0.15 (CI ±2) at k=80. The sign flips, but the crossover point is not identified.
- **Statistics for the report (test, k=1, Holm over 4 planned contrasts):** M4 − M0 zero +4.65, M4 − M0 cal300 +5.85 and M4 − M2 cal300 +1.40 are each 10/10, exact Wilcoxon p = 0.002 and Holm 0.0078. The posterior gives +0.55, 9/10, Holm 0.0078 (Wilcoxon) / 0.0215 (sign).

### 4. Users, days and sessions: calibrate once per user (B, C)
- **The per-user embedding offset is a user trait.** Variance between days within a user is ≈ 0. The only within-user term is the session (7% of the between-user variance), which may partly come from the release's per-session whitening.
- **Image responses repeat across days** at 96.5% of their same-session reliability (embeddings).
- **Moving calibration to another day costs little** (controlled for query difficulty; these contrasts are post hoc):

  | Component | Loss when moved to another day |
  |---|---|
  | recentering | −0.03 pp |
  | posterior | −0.20 pp (0/10 users gain) |
  | input adapter | −0.11 to −0.28 pp |
  | full M4 | −0.17 to −0.34 pp, keeps about 89-93% of its gain over recentering |

- **The small loss is tied to the session, not the day:** posterior other-session −0.31 vs other-day −0.34.
- **Day 2 is harder for every method** in some users (sub-04, sub-07), so day-to-day variation in a user's own data quality is larger than any transfer loss.
- **Contiguous calibration equals scattered** (+0.01), so the scattered pools of the main protocol did not inflate the result.
- **Deployment reading:** calibrate once per user; recalibration buys at most about 0.2-0.3 pp. This holds on data whitened per session, so a deployed system still needs per-wear whitening (unlabeled) before this applies.

### 5. What the hypernetwork actually learns (G)
- **Mostly a fixed setting.** A net that sees only (n, m) recovers 76% of the full net's advantage over the single pooled setting at m=300. Both nets learn:
  - half-strength recentering (a ≈ 0.5);
  - heavy head weighting: InternViT L28 and L31 and bigG up, ViT-H and DINOv2 down;
  - per-head ridge strengths at the clamp bounds.
- **The data-dependent part is worth +0.17 pp** [0.06, 0.28], 8/10.
- **Honest framing:** meta-learning across out-of-sample users finds a better per-head setting than per-user tuning or one pooled value can. Adapting to each user's statistics adds only a little.
- **Recentering itself is small and not universal:** +0.41 to +0.63 pp; it hurts sub-04 and sub-08.

## Prediction failures that change the report
- **A1-A3:** use the measured costs: 9.7 h room time per user and 0.346 s per presentation. Mention sub-02's dates.
- **B3:** the distance of a user's offset from the population does not predict accuracy. Don't claim "atypical users decode worse".
- **C1/C2/C4:** the registered "day-2 minus day-1" contrast was confounded with query difficulty. Report it as registered, then the controlled transfer loss as a post hoc analysis.
- **E3:** 0.5-1.0 s is not empty (about 1 pp, or 11%). Say so, and give the RSVP-overlap explanation as a possibility.
- **G3:** bigG L27 matters most for the posterior. Don't name L28 as the key head.
