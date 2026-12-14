# Blueprint: one structure for the course report and a later paper

Branch `research/new-brain-adaptation` (Direction 2: a new user, single trials). Written 2026-12-14.

**Scope (2026-12-14, from the user).** The course is AI for BCI, not neuroscience. The report and the paper are ML- and math-led. They characterise the data *quantitatively* (signal-to-noise ratio, ceilings, variance components, recording structure, device shift) and leave out physiology: no sections on EEG generators, ERP components or volume conduction, and physiology is cited in at most one sentence, where it backs a number. Sections 1.2 A, 3 (S3-S4), 6 (T1-5, T1-9), 7 and 8 have been rescoped to this.

**Fact-check status (2026-12-14).** Two independent fact-checkers checked the data headers on disk, the repo and the primary sources (Gifford et al. 2022, PMC9771828; Alljoined-1.6M, arXiv 2508.18571). Their corrections are applied in this file. Items still open are marked **(verify)** and listed in §9.

**How this was made.** Five reviews of `report/main.tex` and `report/slides.tex` (a neuroscience examiner, an ML reviewer, an evidence inventory, a data and device study, a literature map) and three competing outline proposals. Their findings were merged here and the main line references were rechecked against `report/main.tex`.

**Conventions.**
- Line references such as `main.tex:102` point to `report/main.tex` at commit 70f541e. "AR log" means `docs/experiments/autoresearch_log.md`; "FR" means `docs/experiments/final_results.md`.
- Every number here comes from a repo file or a data file named next to it.
- **(verify)** marks a fact the reviews could not settle, or one that rests on an analysis not yet in the repo.

Model names. The report calls its models M0 to M4. This document keeps those labels and proposes descriptive names next to them:

| Report | Proposed name | What it is |
|---|---|---|
| M0 | ATM-S-x | ATM-S trained across users |
| M1 | best ATM-family model | moves to the appendix |
| M2 | SESAME-r | our reimplementation of the SESAME backbone |
| M3 | SESAME-k | SESAME-r trained on random 1-4-viewing averages |
| M4 | SESAME-k+AP | SESAME-k plus the amortised posterior (STACK-kP) |

---

## 0. TL;DR

**Verdict on the current report**

1. **The work is stronger than the write-up. The report would pass well, at about 72-80/100.**
   - The examiner's breakdown: reproduction 32-35/40, design and analysis 20-23/30, report and defence 12-14/20, reliable improvement 7-9/10.
   - The controls, paired bootstrap tests and 10/10 user counts are real strengths.
2. **It says almost nothing about the data it fits, and it has no formal problem statement.**
   - There is no description of the recording structure or the release's preprocessing, no related work, and the task is never defined formally (what is adapted per user, from what data, at what cost).
   - The report has one figure (`main.tex:307`).
   - Nowhere does it say that each user was recorded in 4 sessions over 2 days.
   - It does not say that the released EEG was whitened per session using that session's test trials.
   - The analyses that explain the obstacles (signal-to-noise ratio of about 1/270, a 20.1% noise ceiling, RSVP overlap, the 56 ms headset latency) sit in the lab log, not in the report.
3. **What is measured is under-defined.**
   - "Trial", "viewing", "repetition" and "query" are used interchangeably.
   - "First 20 of the 80 viewings" (`main.tex:102`) is wrong: those 20 are a fixed shuffle spread over all sessions.
   - "About one minute" and "4.6 h per user" count stimulus time, not time in the lab.
   - The zero and cal300 data pools are spread over about 8 h on 2 days, not drawn from one contiguous block.
4. **Several claims go beyond their evidence, and three protocol facts are not disclosed.**
   - Overstated: "four steps, each tested against the previous one" (`main.tex:45-46`; M2 is not M1 plus one change), "the only change we make" (`:130-131`), the scaling forecast in the abstract (4 users; a saturating fit matches the data equally well), and "buy users, not trials" (confounded with image diversity).
   - Not disclosed:
     - held-out users were also used for model selection;
     - test numbers were visible during development;
     - the MVNN whitening of the release is transductive.
5. **The baselines are incomplete for a paper.**
   - SESAME is never reported under our protocol; published SESAME is 54.0 at k=80 against our 45.0 / 50.7.
   - The posterior has no reported per-user ridge baseline, although that comparison was run (AR log:716-735).
   - There is no Euclidean-alignment baseline.
   - The final model has 2 seeds; the other models have 1.
   - The "published ATM-S" row cites an ablation row of the ATM paper (verify).

**What to do**

1. **Adopt one spine for both documents: a deployment ladder with predictions taken from the data (§3).**
   - Define the deployment setting formally: users as samples, a shared encoder, per-user adaptation from (n, m) trials, the target Acc(n, m, k; U) and its cost.
   - Characterise the data with small statistical models: signal-to-noise ratio, averaging, user / day / session variance components, device shift.
   - Derive the obstacles from those models and write down numbered predictions.
   - Relax one assumption at a time (unlabeled data, labels, viewings, another day, another device, more training users), price each step in minutes of the user's time, and check each prediction.
   - STACK-kP is the measuring instrument, not the headline.
2. **Do the zero-compute work first (tier T0, §6).**
   - Fix the errors and inconsistencies listed in §1.
   - Add the disclosures.
   - Add a glossary table.
   - Report the unreported results already on disk: ridge baselines for the posterior, the ranking flip, the noise ceiling, signal-to-noise ratio, overlap, latency, and the 3 users never used for selection.
3. **Add a formal problem statement (S3.0) and a quantified data section, "The data, quantified, and what it predicts" (S4), with 3-4 figures**: recording timeline, variance budget and time course, viewing curve against a noise model, per-user ceiling against accuracy. Most of these already exist on disk.
4. **Run the cheap experiments that answer the user-facing questions (tier T1, no training).**
   - Calibrate on one day and decode on another, using the saved models.
   - No-recentering and component ablations.
   - ERP, topomap and time-resolved decodability for all 10 users.
   - A per-user ceiling saved to JSON.
   - Channel and time occlusion, which also answers the brief's "fewer channels" question for new users.
5. **Then the GPU reruns (tier T2), and teacher input on data and protocol (tier T3).**
   - T2: seeds; deployable (causal) preprocessing; a faithful SESAME; Euclidean alignment; the posterior on other backbones; scaling robustness.
   - T3: send the teachers the questions in §8, mainly on the transductive MVNN, selection users, and access to multi-day or more-user recordings.

---

## 1. Assessment of the current report and slides

### 1.1 Strengths (keep)

- **Clear problem.** A new user, single trials, 200-way retrieval, a label-free track and a 300-label track. Single-trial (k=1) leave-one-subject-out retrieval on THINGS-EEG2 appears in no prior paper the literature review found.
- **Inductive calibration.** Calibration pools come from training concepts that never appear as queries. SCORE, GALA and CHORUS adapt on the test queries themselves (transductive).
- **Reproduction.** Within-user ATM-S gives 25.15 ± 5.99 Top-1, with the epoch chosen on validation (`main.tex:202-223`).
- **Headline effects with paired statistics.**

  | Contrast | Track | Gain (pp) | 95% CI | Users improved |
  |---|---|---|---|---|
  | M4 vs M0 | zero | +5.26 | [4.15, 6.59] | 10/10 |
  | M4 vs M0 | cal300 | +6.82 | [5.70, 8.06] | 10/10 |
  | posterior on vs off | val | +0.79 | [0.46, 1.15] | 10/10 |
  | posterior on vs off | test | +0.55 | [0.33, 0.76] | 9/10 |

- **Controls the brief asks for:**
  - pairing shuffle 0.55-0.57;
  - no-EEG 0.40-0.46;
  - calibration-label shuffle 4.88 ± 1.50 against 9.54 with zero labels.
- **Honest limitations already present:** the seed bug (`:444-449`) and the fact that all trials come from the same sessions (`:450-451`).
- **A real methodological lesson:** hypernetworks help only when meta-trained on users that are out of sample for the backbone (`:410-414`).

### 1.2 Weaknesses and fixes

#### A. Data characterisation and formalisation (largest gap)

| Problem | Where | Fix |
|---|---|---|
| No formal problem statement | `main.tex:37-49`, `:116-199` | Add S3.0: users as samples from a population, a shared encoder, a per-user adaptation operator fed by (n unlabeled, m labeled) trials, an inductive constraint, and the target $\mathrm{Acc}(n,m,k;U)$ with its cost. The ladder is then the set of finite differences of Acc along each argument. |
| Recording facts in 5 lines | `main.tex:80-85` | One compact paragraph or table: actiCHamp, 63 channels, 1000 Hz → release at 250 Hz, 0-1 s; 5 Hz RSVP in 20-image sequences; catch-target task; 10 users. Don't describe the physiology. |
| No recording schedule: the nested design user ⊃ day ⊃ session ⊃ run is never stated | absent | 4 sessions = 2 per day on 2 days, 1-4 days apart (sub-02's ses-01 is dated 7 days after the others, verify). Each training image is seen 2× on day 1 and 2× on day 2; test images 20× per session. Source: `/workspace/data/bci/things-eeg2-raw/bids/sub-*/ses-*/*_scans.tsv`. The design decides which shifts can be measured (S4, O4). |
| The release whitening (MVNN) is fitted per session on the whole session, test trials included. Never stated; it conflicts with the brief's "preprocessing fitted on train only". | `main.tex:85`; explanation buried at `:403-406` | Disclose it in the data section and quantify it with the R0 pilot (`docs/experiments/realism_gap_sub01.md`): causal preprocessing without whitening loses 8.7 validation points; whitening fitted on training trials recovers all but 1.6. |
| Single-trial signal and noise ceiling not reported | absent | About 0.37% of single-trial variance is image-specific (signal-to-noise ratio about 1/270, AR log:151-156). Per-user template ceiling 7.4-36.8%, mean 20.1 (AR log:262-269). These two numbers bound everything else, and they belong in the main text with a variance-decomposition model (S4, O1). |
| Overlap between neighbouring images not quantified | absent | Model each epoch as a linear superposition of the shown image's response and its neighbours'. Neighbours carry 0.22% of the variance (AR log:575-597): too little to matter, which explains the STACK-B null. |
| Where and when the information sits is asserted, not measured | `:259-260`, `:455-456` | Time-resolved decodability (20-ms bins) and channel occlusion on the saved models, as data statistics. This also checks for an eye-movement shortcut (Fp1/Fp2 are included and the release removes no artefacts). No ERP-component discussion. |
| Transfer-learning baselines from the BCI literature missing | no related work | Euclidean alignment (He & Wu 2019), Riemannian recentering (Zanini 2018), Riemannian Procrustes analysis (Rodrigues 2019), and the surveys of Lotte 2015 and Wu 2022: cited as ML baselines and as the recenter / stretch / rotate frame (S5). |
| No application frame | absent; ITR slide | One sentence: RSVP image triage, not communication. Drop ITR or reframe it as decision rate. |

#### B. Measurement definitions

| Problem | Where | Fix |
|---|---|---|
| "Trial", "viewing", "repetition" and "query" used interchangeably | `:28, 69, 83, 100-102, 106` | Glossary table (§2). One word per concept. |
| "First 20 of the 80 viewings" | `:102` | "20 of the 80 viewings (stored repetitions 0-19), which the release orders in a fixed shuffle across all 4 sessions". The comment in `scripts/loso_confirm.py:139` ("k <= 20 stays within one session") is outdated. |
| Validation queries and their day not defined | `:97-99` | Gallery j uses stored repetition j mod 4 (`scripts/loso_confirm.py:336-339`): even galleries are day-2 queries, odd galleries day-1 queries. |
| "200 images" | abstract, slides | Say "200-way concept-distinct retrieval": one image per concept, so this is not fine-grained discrimination within a concept. |
| "About one minute" / "quarter of an hour" / "4.6 h per user" | `:41-42`, `:106`, `:337` | State stimulus time and in-room time separately; arithmetic in §2.4. |
| SD convention never stated, and mixed | FR and report use population SD (`final_tables.py:69`); README and `tab:repro` use sample SD | Choose one, state it. With sample SD, M4 is 9.45 ± 2.66 / 11.40 ± 2.90. |
| "pp" defined (`:15`) but "points" used | throughout | "percentage points (pp) of Top-1", used everywhere. |
| Training time "often shared by two folds" | `:234` | GPU-hours per fold, or mark as indicative. The table shows M4 (32 min) below M3 (38 min), although M4 is M3 plus the posterior. |

#### C. Narrative and prose

| Problem | Where | Fix |
|---|---|---|
| Abstract has no numbers; the scaling forecast is in it | `:25-35` | Give 4.18 → 9.45 (zero) and 4.58 → 11.40 (cal300), chance 0.5, posterior +0.79 10/10. Remove the forecast. |
| Introduction: two short paragraphs, no motivation, no research questions, no contributions | `:37-49` | Rewrite around calibration cost, with RQ1-RQ5 and a contribution list (§3, S1). |
| "Built in four steps, each tested against the previous one" is false | `:45-46`, `:192-199`, Step rows in `tab:main` | M2 swaps the whole backbone. Replace the ladder with a model table plus a paired-contrast table. |
| "The only change we make to this training" | `:130-131` | List the departures from SESAME: no concept-level loss, no scalp rotations, 9 users, recentering and calibration added. Our reimplementation reaches 44.4 against the paper's 56.8 on the same 4 users (AR log:439). |
| Contradiction: the m=0 posterior "reduces to recentering with strength a" (`:189`), yet the posterior "is used only when labels exist" (`:262`) | `:189`, `:262`; backup slide L450 | The label-free track deploys plain recentering (`src/bci/research/sesame.py:216-217`). State that the m=0 episodes only regularise meta-training. |
| Ensemble of adapter score and posterior score not explained; σ_h formula and the leave-one-out feature not written out | `:159-177` | Write both out. State the learning-rate rule 0.02·min(1, √(m/300)) (`sesame.py:228-230`). |
| Claims with no table behind them: "most of it came from the auxiliary head onto ResNet-50 stage-3" and "largest gains came from intermediate vision-model features" | `:259-260`, `:455-456` | Back them with the decomposition (MH-ll-r3 vs depth-4, about +3.7, AR log:286; LL-head +1.96 / +1.75, 4/4) and the teacher screen. Otherwise soften. |
| "Spearman 0.87 or more" between model user rankings | `:399` | No script or log entry exists. Verify from the `loso-*` JSONs or delete. |
| Consumer headset: "would likely need training users recorded on the consumer device" | `:392-393` | Contradicts the team's own data: 17 Alljoined training users reach only 1.2-1.7% (AR log:200-202, 686). The obstacle is per-trial signal, not only domain mismatch. |
| Notation table before the data are described, with "M0-M4" as notation | `:53-78` | Keep only the symbols used in equations; move after Method or to the appendix. |
| Placeholders | authors `:19`, contributions `:464-465` | Fill in. |
| Conclusion repeats unsupported attribution claims | `:453-462` | One answer per research question. |

#### D. Statistics and claims

| Problem | Evidence | Fix |
|---|---|---|
| Users used for model selection are among the reported users | sub-08..10 were dev users (`scripts/benchmark.py:43-44`; AR log:506, 656). sub-01/03/05/07 were the LOSO-lite gate (AR log:238-240). | Disclose. Add a row for the 3 users never used for selection. |
| "Test never used for selection" | `:111-112`; STACKg was rejected partly on test (AR log:484); the switch to SESAME was decided on 80-repetition test numbers (AR log:324-330, 349) | "Test numbers were computed for every run and were visible during development; one rejection cited them." Make test the confirmatory column, with SDs. |
| Many variants tried | about 130 `ar/*` branches; 66 distinct 10-fold or 4-fold LOSO configurations; ~55 experiment files | State the counts. Separate exploratory from confirmatory results. Name the one pre-registered decision: the posterior keep rule (AR log:748-752). Apply Holm correction over the planned family (M4 vs M0, M4 vs M2, posterior on/off, M3 vs M2). Add Wilcoxon or sign tests (10/10 gives p ≈ 0.002). |
| Scaling forecast 12.9 / 14.8 at 18 / 36 users | `:33-34`, `:335-336`; 4 held-out users; U spans 2.17 doublings | The ML reviewer refit the 4 points. For cal300, the log fit gives 12.87 / 14.84 and the saturating fit A − B/U gives 11.38 at U=36 (asymptote 11.7). For the zero track the saturating fit fits better (RSS 0.130 vs 0.212) and gives 9.13. Present both fits; the functional form is not identifiable from these data. |
| "Doubling users is worth twice doubling trials per user; buy users" | `:332-334` | Reducing trials per user also cuts image diversity (AR log:551-552). The old ATM recipe gave the opposite (users +0.06 [−0.08, 0.19] vs trials +0.61, AR log:158-163). Downgrade to "for this backbone, in this range". |
| "Posterior gain shows no trend with U" | `:330-331`, `tab:scaling` last row; slides L316-318 "each user is a lesson" | Those hypernetworks were meta-trained on 9-user dumps (AR log:804-806), so this is not a test of how meta-training scales. Drop the row and the slide claim. |
| "Unlabeled trials matter little; 10 s is free" | `:322-323`; slides | True on the release (n=50: 9.52; n=4000: 9.44), but the release has already whitened each session with all of its trials. Qualify. |
| Training shuffle caption | `:277-281` | It was run on SA1-rc-cal (one head, 4 users), not M2. The values 0.29-0.32 are below chance; comment on that. |
| Negative-table rows against unlabelled baselines | `tab:negative` `:416-438` | The "vs M2, one head" rows are vs SA1-rc-cal. The "vs M1" rows are dev-metric runs vs MH-r3 (10.14), not the 10-fold M1. Relabel each row and give its evidence level (3, 4 or 10 users). |
| Second-order leak in meta-training | fold-u hypernetwork is trained on user v's embeddings from fold v's backbone, which saw user u | Disclose (small effect: it only touches 11 hyperparameters). |
| M0 fairness | M0 uses older calibration settings. With the same per-user settings it gives 4.58 / 5.06 (AR log:97-104) | Say the M4-vs-M0 gain includes those settings, or rerun M0 with them. |

#### E. Missing baselines and ablations

| Baseline | Status | Section of the work plan |
|---|---|---|
| SESAME published (54.0 / 83.5 at k=80) and the reimplementation gap (44.4 vs 56.8) | numbers exist, not in tables | T0 |
| Published ATM-S LOSO (11.84 ± 4.80 / 33.73 ± 8.73, ATM Table 8) next to M0 (10.2 at k=80) | not cited | T0 (verify) |
| Published within-user ATM-S row. The report cites 23.73 ± 7.62; the literature review reads this as the no-TSConv ablation, with full ATM-S at 28.64 ± 6.39 / 58.47 ± 8.97 (arXiv 2403.07721v7 Tables 3, 4, 8) | wrong row (verify before changing) | T0 |
| Per-user ridge without hypernetwork. Gains at m=300 (AR log:716-735): pooled setting +0.23, per-user leave-one-out +0.20, oracle grid +0.61, hypernetwork +0.97 | run, not reported | T0 |
| Posterior alone vs input calibration alone vs both: 10.41 / 10.34 / 11.40 (AR log:732-733) | run, not reported | T0 |
| Equal head weights: +0.76 vs +0.97 for learned weights; weights add +0.20 [0.03, 0.36], 8/10 (AR log:744-746) | run, not reported | T0 |
| No recentering (n=0) at 10 folds on M3/M4 | not run | T1 (evaluation only) |
| Hypernetwork with only (n, m) as inputs; leave-one-head-out; gradient fine-tuning of the heads with 300 labels | not run | T1 (evaluation only) |
| Euclidean alignment (He & Wu), trained and tested | only on older models (−0.13) | T2 |
| Known-user single-trial reference with the same backbone | not run | T2 |
| Posterior on other backbones (M0, M1) | not run | T1/T2 |
| Shrinkage-LDA or ridge on whitened ERPs (Kaneshiro style) | not run | T2 |
| Seeds: M0-M3 have 1, M4 has 2 (3 runs) | gap | T2 |

#### F. Consistency errors to fix in one pass

| Item | Current values | Correct |
|---|---|---|
| Headline | README 9.40 ± 2.55 / 11.41 ± 2.85 (2 runs) | 9.45 ± 2.52 / 11.40 ± 2.75 (report, 3 runs) |
| "Seen-category images" | `README.md:133` | `main.tex:90-92` says validation and test concepts are absent from training |
| Forecast | 12.9 / 14.8 (report, slides) | 12.8 / 14.7 in AR log:807 |
| M4−M3 CI | zero [−0.37, 0.09] and cal300 [0.59, 1.24] in the report | [−0.38, 0.09] and [0.61, 1.24] in FR. Regenerate from one script. |
| Calibration gain on slides | +2.3 (L337, which is the n=1000 ladder value), +2.0 (L272) | the report's 1.95 at n=4000; state n |
| Users on slide 5c | U=9 fit values 8.6 / 10.9 | measured 8.47 / 10.77 |
| Title slide "4.2% → 11.4%" | mixes zero-track M0 with cal300 M4 | 4.6 → 11.4 (cal300) or 4.2 → 9.5 (zero) |
| Days | AR log:557 says "4 days" | 4 sessions on 2 days |
| Trial count | log:576 says 66,480 | the JSONs say 66,840 |
| Registry | `docs/experiments/registry.md` has no Direction-2 entries; E2 marked superseded vs "promoted" elsewhere | Update |
| README status | top line says "still need to agree on the dataset" | Update |

### 1.3 Slides (`report/slides.tex`)

**Problems**

- **Load:** 12 main slides in 7 minutes (notes total 6:50, `report/README.md:7`). Two operating points share the deck with no framing slide.
- **ITR slide** (L233-246):
  - "EEG per decision 0.2 s" is wrong; each decision uses a 1-s epoch, and 0.2 s is only the spacing between presentations.
  - The k viewings are random across days.
  - ITR assumes intentional communication.
- **Unsupported slide claims:** "Each user is a lesson" (L316-318) and the "shared lesson" (L216-221).

**Proposed 7-minute order**
1. Task and terms, including the 1-s epoch that covers 5 images.
2. What is in a single trial: time course, signal-to-noise ratio, ceiling with per-user spread, 2 recording days.
3. Baseline problems.
4. Results table, with the controls in one line.
5. How adaptation works.
6. Labels vs unlabeled data, with the MVNN caveat.
7. User scaling, showing both fits.
8. Obstacles predicted vs observed.
9. Asks: cross-day recordings and more users.

Direction 1 gets one slide. Bits per minute and the "works now" list go to backup.

---

## 2. Glossary and measurement definitions

Use exactly these words in the report, the slides and the paper.

### 2.1 Recording

| Term | Definition | Source / status |
|---|---|---|
| **Device** | Brain Products actiCHamp amplifier, 64-channel EASYCAP, 63 EEG channels stored, 10-10 layout, 1000 Hz. **Online reference Fz**: Gifford 2022 says so, and Fz is the one channel not stored. The BIDS sidecar's "FCz (online)" is an error from the BIDS conversion, since FCz is a recorded channel. | Gifford 2022 (PMC9771828); `bids/sub-01/ses-01/eeg/*_channels.tsv`; `docs/research/dataset_inventory.md:44` |
| **Online filter** | 0.1-100 Hz (Gifford 2022 and `channels.tsv`; the sidecar's 0.01 Hz is a conversion error). 50 Hz mains. | Gifford 2022; BIDS |
| **Participants** | 10; 8 F, 2 M; aged 24-34 | `bids/participants.tsv` |
| **Session** | One sitting: 5-min rest → test run (200 images × 20) → 5 training runs → 5-min rest. Length is about 2.2 h from the first rest run to the end of the last: sub-01 ses-01 runs 11:28 → 13:36 + 5 min of rest. A BIDS "run" here is an approximately 18-min block (1,076 s), which bundles several of the paper's approximately 5-min runs. Impedances are re-measured each session; e.g. sub-01 medians 3/3/10/6 kΩ **(verify units)**. | scans.tsv, events.tsv, electrodes.tsv |
| **Day** | 2 sessions per day (about 11:00-12:00 and 15:30-17:30), on 2 days 1-4 days apart. sub-02: ses-01 is dated 7 days after the others **(verify)**. | scans.tsv |
| **Presentation** | One 100-ms image display, then 100 ms blank (SOA 199.93 ms median), in 20-image RSVP sequences with about 2.4-2.5 s gaps between sequences | events.tsv |
| **Catch-target task** | The participant presses a button on target images: 90 per session in training runs, 24 in the test run. Target trials are excluded from the data. | events.tsv |
| **Recording-time rate** | sub-01 session 1: 16,710 training presentations in 90.6 min of recording = **0.325 s of room time per presentation** (including gaps and breaks) | examiner computation from onsets **(verify for other users)** |

### 2.2 Data units

| Term | Definition |
|---|---|
| **Epoch** | EEG from 0 to 0.996 s after a presentation onset: 250 samples at 250 Hz × 63 channels. Because of the 200 ms SOA it also contains the onsets of the next 4 images and the tail of the previous ones. |
| **Viewing** | One epoch of a given image. Training images have 4 viewings (2 on day 1 and 2 on day 2, in two different sessions); test images have 80 (20 per session). |
| **Stored repetition r** | Index in the release array. Training: r maps to showing (3, 0, 2, 1)[r] in session order (`scripts/build_neighbours.py:6-9`, checked against sub-01 raw). So **reps {1, 3} are day 1 and reps {0, 2} are day 2**, for the 15,866 of 16,540 images shown exactly 4 times. Test: one fixed permutation for all images, with exactly 20 repetitions per session (AR log:607-609). It cannot be read from the array, but a fact-checker recovered it for sub-01 by matching each repetition to our session-labelled raw-derived epochs (median r 0.94-0.96). **(verify on a second user before relying on it)** |
| **Query** | What is scored: the mean of k epochs of one image. |
| **k** | Viewings averaged per query. **Single trial** means k=1. Values of k>1 average *random* viewings drawn across both days, not consecutive ones. |
| **Gallery** | 200 real images, one per concept, so retrieval is **200-way and concept-distinct**. Test: the 200 test images. Validation: gallery j (j = 0..9) holds the j-th image of each of the 200 validation concepts. |
| **Chance** | 0.5% Top-1, 2.5% Top-5. |
| **Top-1 / Top-5** | Fraction of queries whose true image ranks first / in the top 5 of the 200. Validation: computed per gallery, averaged over the 10 galleries (2,000 queries per user). Test: averaged over stored reps 0-19 (4,000 single-trial queries per user). Then mean ± SD over users (state ddof). |
| **pp** | Percentage points of Top-1. |

### 2.3 Users, tracks and budgets

| Term | Definition |
|---|---|
| **User** | One participant. In each leave-one-subject-out (LOSO) fold one user is held out from backbone training and from hypernetwork meta-training; the other 9 train. **n per analysis:** 10 users for the main results; 4 (sub-01/03/05/07) for scaling; 3 dev users (sub-08..10) for several negative-table rows. **Clean users** (never used for any selection decision): sub-02, 04, 06. |
| **U** | Number of training users (2..9 in the scaling study). |
| **n** | Unlabeled epochs from the new user: training-concept images, a random repetition each, sampled with replacement, so drawn from both days. |
| **m** | Labeled epochs: m distinct training-concept images, one random-repetition epoch each, with the image identity known. |
| **zero track** | n = 4000, m = 0 ("label-free"; not "no data"). |
| **cal300 track** | n = 4000, m = 300. The 300 epochs are scattered over about 8 h on 2 days, **not a contiguous minute** (`scripts/loso_confirm.py:316-320`). |
| **Labels in passive RSVP** | The display knows which image it showed, so labels are free. What costs is the user's time spent viewing known images. The zero track therefore needs a use case, e.g. decoding images the system did not choose. |
| **Validation vs test** | Validation = 200 validation concepts × 10 images (held out from training); used for every design decision. Test = the 200 test images; confirmatory, but numbers were visible during development (§1.2 D). Neither validation nor test concepts appear in training, calibration or unlabeled pools. |

### 2.4 Converting data budgets to minutes of user time (arithmetic)

Two rates are used:
- **stimulus time:** 0.2 s per presentation (the SOA);
- **room time:** about 0.325 s per presentation, from sub-01 (verify).

| Budget | Stimulus time | Room time | Report currently says |
|---|---|---|---|
| m = 300 labeled | 300 × 0.2 s = **60 s** (15 sequences of 20) | 300 × 0.325 ≈ 98 s ≈ **1.6 min** | "about one minute" (OK as stimulus time) |
| n = 50 unlabeled | 50 × 0.2 = **10 s** | ≈ 16 s | n=50 gives 9.52 vs 9.44 at n=4000 |
| n = 4000 unlabeled | 4000 × 0.2 = 800 s ≈ **13.3 min** | ≈ 21.7 min | "about a quarter of an hour" (stimulus time, for n + m = 4,300: 14.3 min) |
| one query, k viewings | k × 0.2 s of presentations, plus the 1-s epoch of the last one | — | slide says "EEG per decision 0.2 s" (wrong) |
| one training user, training partition only | 16,540 × 4 = 66,160 × 0.2 s = 13,232 s ≈ **3.7 h** | ≈ 6 h | — |
| one training user, all data | 66,160 + 16,000 test = 82,160 × 0.2 s ≈ **4.56 h** | 8.4-11.7 h in the lab, mean 9.7 h, **excluding cap preparation** (verify; the examiner estimated about 8 h); sub-01 training + test runs alone total 7.3 h | "about 4.6 hours" (`:337`) |
| 9 / 18 / 36 training users | 41 / 82 / 164 h of presentation (slides L377-379) | about 66 / 132 / 264 h of recording (examiner) | — |
| cap preparation | — | unknown; 20-45 min for gel caps is a guess **(verify; ask teachers)** | — |

**Key point for the paper.** Every per-user cost is a matter of minutes, while each extra *training* user costs about 10 lab hours over 2 days. The scaling argument rests on this asymmetry.

---

## 3. The unified skeleton

**Name of the spine.** "Deployment ladder with data-derived predictions".

**Course vs paper.** Both documents share the spine. The course version keeps the reproduction, Direction 1, contributions and the controls table in the main text. The paper version moves those to the appendix.

**Status codes:**
- **E**: exists, keep.
- **R**: exists, rewrite.
- **N**: new, writing only.
- **N\***: new, needs computation (tier in brackets).

Lengths are given as course pages / paper pages, for an 8-page course report and an IJCAI body of 7 pages plus appendix. A journal version (JNE or TNSRE) has room for about 12 pages.

### Title options
1. *Single-trial visual decoding for a new EEG user: what the data predict and what a minute of calibration buys*
2. *What does a new EEG user have to give? A cost-accuracy ladder for single-trial visual decoding*
3. *Decoding a new user's single EEG trials: what calibration buys, and why 80-trial benchmarks mislead*

### Abstract (0.2 / 0.2), status R

**Opening.** Visual EEG decoders are benchmarked within one user, on queries averaged over 80 viewings, with preprocessing fitted on whole sessions. A deployed decoder meets a new user, sees each image once, and can ask for minutes of calibration.

**What we do.** We define that setting and characterise the data:
- about 0.37% of single-trial variance is image-specific;
- a within-user template ceiling of 20.1%;
- 5 onsets per epoch;
- a 56 ms consumer-headset lag.

From these properties we predict the obstacles. We then measure a ladder of user budgets (n unlabeled epochs, m labeled epochs, k viewings, another day, another device, more training users), each priced in minutes of the user's time.

**Results** (THINGS-EEG2, LOSO, 10 users, 200-way, chance 0.5%):
- The reference decoder reaches 9.45% single-trial Top-1 with no labels and 11.40% with 300 labels (60 s of stimulus). ATM-S reaches 4.18 / 4.58.
- Unlabeled data saturates at about 10 s.
- The amortised posterior adds +0.79 [0.46, 1.15] for 10/10 users.
- Rankings of methods on 80-viewing averages reverse at single trial.
- [Cross-day number.]
- Accuracy rises about 2 points per doubling of training users (4 users; the functional form is not identified).

### S1. Introduction (0.6 / 1.0), status R

**Claim.** Calibration cost is the central practical obstacle in BCI. Visual-decoding benchmarks hide it three ways: averaged queries, within-user training, and whole-session whitening.

**Content:**
- ¶1 Calibration cost in classical BCI: P300 spellers need minutes of calibration, motor imagery tens of minutes (Lotte 2015; Jayaram 2016; exact durations **(verify)**).
- ¶2 The THINGS benchmark gap. No paper the literature review found reports k=1 LOSO; SESAME, GALA, SCORE and CHORUS are transductive or use k=80. Application frame: RSVP image triage.
- ¶3 Research questions, each tied to a numbered prediction in S4:
  - **RQ1** How much is in a single trial, and what limits it?
  - **RQ2** What do unlabeled data and labels each buy, and how should per-user parameters be set from 300 labels?
  - **RQ3** What does each extra viewing per decision buy, and does the benchmark regime (k=80) rank methods correctly?
  - **RQ4** Does a calibration survive another session or day, and another device?
  - **RQ5** What does each extra training user buy?
- ¶4 Contributions:
  1. a budgeted, inductive new-user protocol (n × m × k, day, device) with measured costs;
  2. data analyses that predict the obstacles, each prediction checked;
  3. the regime finding: rankings at k=80 reverse at k=1;
  4. a cross-fitted amortised ridge posterior, with the lesson that a meta-learner must be trained on users that are out of sample for the backbone;
  5. user-scaling and device-transfer measurements, stated with their limits.

**Drop:** "four steps, each tested against the previous one" (`:45-46`) and "quarter of an hour" (`:41-42`).

### S2. Background and related work (course 0.3, merged into S1 if short / paper 0.8), status N

**Claim.** The obstacles are known in BCI transfer learning, but no one has quantified them for new-user single-trial visual retrieval.

Four paragraphs, from the literature review:
1. **THINGS decoding:** NICE, ATM, UBP, Shallow Alignment / SAMGA.
2. **The 2026 new-user wave and its protocols:** ATM-S LOSO 11.84; SVTL; SESAME 54.0 at k=80, with a synthetic-subject gain of only 1.2 at k=5; GALA; SCORE; CHORUS; SA-LBC; CMRE.
3. **Calibration reduction and alignment:** Euclidean alignment, Riemannian recentering, Riemannian Procrustes analysis, Shenoy, Kindermans. Meta-learned closed-form solvers: R2-D2, Franceschi, HyperNetworks.
4. **Scaling:** Banville 2025 found "little gain from more subjects" for seen subjects. That contrasts with our new-user setting.

No neuroscience paragraph. At most one citation backs the timing statistics in S4 (e.g. Grootswagers 2019 for RSVP decoding).

### S3. Problem, data and what is measured (1.3 / 1.4), status R + N

**S3.0 Formal setting** (status N, about 0.4 page). This is the math spine the rest of the document refers to.
- **Users** $u \sim \mathcal{U}$. User $u$ produces trials $x \in \mathbb{R}^{C\times T}$ for image $i$ with distribution $p_u(x \mid i)$. A query averages $k$ trials: $\bar x_k(i) = \frac1k\sum_{r=1}^k x^{(r)}(i)$.
- **Shared encoder** $f_\theta$ with heads $e_h(x) \in S^{d-1}$, trained on $U$ users, against frozen image targets $t_h(i)$.
- **Per-user adaptation** $\phi_u = \mathcal{A}_\psi(D_u^{\text{unl}}, D_u^{\text{lab}})$, with $D_u^{\text{unl}} = \{x_j\}_{j\le n}$ and $D_u^{\text{lab}} = \{(x_j, i_j)\}_{j\le m}$, both drawn from concepts disjoint from the gallery (the **inductive constraint**). Here $\psi$ is meta-learned across users: the hypernetwork.
- **Score** $s_u(x,i) = \sum_h w_h \cos\big(g_{\phi_u,h}(e_h(x)),\, t_h(i)\big)$.
- **Target quantity**
  $$\mathrm{Acc}(n,m,k;U) = \mathbb{E}_{u\notin\text{train}}\ \mathbb{E}_{i\in G}\ \Pr\big[\arg\max_{i'\in G} s_u(\bar x_k(i), i') = i\big],$$
  estimated by leave-one-subject-out with the user as the statistical unit.
- **Cost model:**
  - the user pays $\tau(n+m)$ once per user, or per wear, with $\tau$ = 0.2 s of stimulus or about 0.32 s of room time;
  - each decision costs $\tau k$;
  - the developer pays about 10 lab hours per training user.
- **The ladder** is the set of finite differences of Acc along $n$, $m$, $k$, the day, the device and $U$, each priced by the cost model. Every result section estimates one of them.


**S3.1 Device, paradigm, recording schedule** (status R; expands `:80-85`).
- **Claim:** the recording structure decides what "calibration", "session" and "new user" can mean.
- **Content:**
  - the facts of §2.1;
  - the image split: the two sessions of a day show disjoint halves, so every image is seen on both days;
  - one compact fact row each for THINGS-EEG2, Alljoined-1.6M and THINGS-EEG1 (paper: a table; course: text):

  | | THINGS-EEG2 | Alljoined-1.6M | THINGS-EEG1 |
  |---|---|---|---|
  | Users | 10 | 20 | 50 (49 in our compact copy) |
  | Device | actiCHamp, 63 ch, gel | Emotiv Flex 2, 32 ch, saline, about $2.2k | 63 ch, ref Cz |
  | Sampling | 1000 Hz | 256 Hz | 1000 Hz |
  | RSVP | 5 Hz, 100 ms on / 100 ms off | 5 Hz, 100 / 100 ms | 10 Hz, 50 / 50 ms |
  | Sessions | 4 = 2 per day on 2 days | 4, on separate days (per paper) | 1 (about 1 h) |
  | Session labels on disk | recoverable (training: repetition index; test: by matching to raw) | not in our compact copy | n/a |

  Sources: Gifford 2022; arXiv 2508.18571; ds003825; `alljoined/compact/sub-XX/meta.json`.
- **Raw data on disk:** `things-eeg2-raw/osf-raw` holds 80 continuous per-session `.npy` files (138 GB; 10 users × 4 sessions × training/test). The BIDS `.bdf` files are not downloaded (only their tsv/json sidecars). Only sub-01 has been preprocessed from raw so far (`things-eeg2-raw/processed/{offline,causal}/sub-01`).
- **Figure:** F1.

**S3.2 Release preprocessing and the MVNN disclosure** (status N).
- ATM release: 63 channels, 250 Hz, 0-0.996 s, zero-phase filters, MVNN fitted per session on the whole session including test trials.
- Say it violates "preprocessing fitted on train only".
- Give its cost from the R0 pilot (release 20.80; offline 21.60; causal without whitening 12.95; causal with whitening fitted on training trials 20.05; validation Top-1, sub-01, within-user).
- Define the **honest floor**: causal preprocessing plus whitening from the user's own unlabeled pool. It is currently measured only within one user.

**S3.3 Measurement definitions** (status N). Table T1 = §2.2-2.3 of this document. Also states the SD convention and the per-analysis n.

**S3.4 The ladder and its price list** (status N). Table T2 = §2.4, with columns rung / what the user supplies / stimulus time / room time / labels? / how often (per decision, per wear, per user, developer-side) / measured?

### S4. The data, quantified, and what it predicts (1.0 / 1.3), status N\* (mostly T0, partly T1)

**Claim.** Five measurable properties of the data predict the obstacles. Each is stated as a small generative or variance model with numbers estimated from the data, and ends in a prediction P#. Table T3 (the prediction register, §7) collects them. No physiology beyond one sentence.

- **O1. Single-trial SNR and the limit of averaging.**
  - Model: $x = \mu + s_u(i) + \varepsilon$ with $\mathrm{Var}(s)/\mathrm{Var}(x) \approx 0.37\%$.
  - Averaging shrinks only $\varepsilon$, so separability follows $1/d'^2 = a/k + b$: $a$ is trial noise, $b$ is representation and decoder error that does not average away.
  - Gives the noise ceiling and predicts the k-curve shape, the crossover near k≈3, and why per-user corrections matter only at small k. (F3a, F4)
- **O2. Temporal and spatial structure, including neighbour overlap.**
  - Time-resolved decodability and channel occlusion.
  - A linear superposition model $x_t = \sum_l h_l * s(i_{t-l}) + \varepsilon$ for the RSVP stream; neighbours explain 0.22% of the variance.
  - Predicts which targets (mid-level features) and which inputs matter, and that neighbour removal is futile. (F3b-c)
- **O3. Between-user shift.**
  - In embedding space, $e = R_u\, t(i) + o_u + \eta$.
  - The first-order offset $o_u$ can be estimated without labels, with error $\propto 1/\sqrt n$. That predicts recentering saturates within tens of trials.
  - The second-order part $R_u$ needs labels and has more parameters than 300 labels can fit freely. That predicts the ridge posterior beats a free adapter and that richer input transforms fail.
  - Random-effects view: the shared model's error falls with $U$ towards the between-user variance $\sigma_b^2$. That predicts where the per-doubling gain must bend. (F5, F9)
- **O4. Sessions and days: variance components.**
  - Decompose the per-user embedding offset over the nested design: $\sigma^2_{\text{user}}$ vs $\sigma^2_{\text{day}\mid\text{user}}$ vs $\sigma^2_{\text{session}\mid\text{day}}$.
  - If $\sigma^2_{\text{day}} \ll \sigma^2_{\text{user}}$, calibrate once per user; otherwise per wear. This is the direct, quantitative answer to "once or repeatedly?".
  - On the release, the per-session MVNN removes part of the sensor-level session shift, so this is a lower bound. (F7)
- **O5. Device shift.**
  - Covariate shift with three measurable parts: a constant latency offset (56 ms), heavier tails (p99.9 18 vs 8 SD), and 2-4× lower image-specific signal.
  - The first two are fixable with input alignment; the third is not. That predicts the consumer-headset ceiling. (F8)

### S5. Reference decoder: one component per obstacle (0.9 / 1.2), status R

**Claim.** Each component is the cheapest fix for one obstacle, and its per-user cost is stated.

- **S5.1 Shared backbone and targets (O2, O3).**
  - SESAME-style multi-head trunk; five mid-level targets (InternViT-6B L28/L20/L31, bigG L27, DINOv2-g L16), each with one sentence of rationale tied to the time course.
  - State the deviations from SESAME and the gap to published results.
- **S5.2 Training on random 1-4-viewing averages (O1).**
- **S5.3 Label-free recentering (O3, O4).** Euclidean or Riemannian recentering moved into embedding space. This is prior art; say so.
- **S5.4 Input adapter plus amortised ridge posterior (O3).**
  - An explicit ensemble of two scores; σ_h formula; the leave-one-out feature; the learning-rate rule.
  - Fix the m=0 contradiction.
- **S5.5 Cross-fitted meta-training.**
  - Rationale moved here from `:410-414`: in-sample hypernetworks fail (STACK-H −2.16 / −2.83; R3 hypernetwork −0.58 per doubling).
  - Disclose the second-order leak.
- **S5.6 Device front end (O5).** 8-SD clipping and a 56-ms population shift.
- **Table T4, model table** (replaces `:192-199`).
  - Columns: backbone, targets, training input, per-user steps, labels needed, parameters adapted per user.
  - Rows: ATM-S-x (M0), SESAME-r (M2), SESAME-k (M3), SESAME-k+AP (M4). M1 goes to the appendix.
- **Figure:** F2.

### S6. Protocol, selection and statistics (0.4 / 0.6), status R

- **Generalisation target:** unseen user × unseen concepts.
- **Selection disclosure:** dev users, the LOSO-lite gate users, clean users, number of configurations tried, test visibility, the pre-registered rule.
- **Statistics:**
  - the unit is the user;
  - paired percentile bootstrap, plus Wilcoxon or sign test;
  - Holm correction over the 4 planned contrasts on test;
  - query-level McNemar or permutation test for the posterior (per-user binomial SE is about 0.7 pp at 11% with 2,000 queries).
- **Seeds:** state them in captions (M4: 3 runs, 2 seeds).
- **Cost:** GPU-hours per fold.

### S7. Results along the ladder (2.6 / 2.6), status R + N\*

Each subsection opens with the prediction it tests and ends with a verdict.

| Sub | Content | Status |
|---|---|---|
| 7.0 Reproduction and baselines (course: main text, 0.3; paper: appendix) | `tab:repro` with the corrected published row. Published LOSO references: ATM-S 11.84 at k=80; SESAME 54.0; our reimplementation 44.4 vs 56.8. Direction 1 in one sentence (known user, k=80: 48.95 raw / 60.70 inductive-calibrated, `git show main:docs/RESULTS.md`). | R |
| 7.1 Headline, controls, where accuracy comes from | Table T5: val and test k=1 with SDs for both tracks, test k=80, GPU-h, plus a row for the 3 clean users (M4 zero / cal300: sub-02 9.00 / 9.92, sub-04 8.18 / 9.72, sub-06 10.52 / 12.60). Separate small paired-contrast table. Controls in one table (caption fixed). Decomposition: shared-model changes M0 → M3 ≈ +5.4 (zero); per-user steps on top (recentering, labels, posterior) ≈ +2-2.7, from one consistent evaluation-only run. | R + N\* (T1 for the decomposition) |
| 7.2 Rung 1: unlabeled n | n = 50 / 200 / 1000 / 4000 → 9.52 / 9.60 / 9.42 / 9.44 (P3a). Add n = 0 (no recentering) at 10 folds. MVNN caveat. | E + N\* (T1) |
| 7.3 Rung 2: labels m | m = 30 / 100 / 300 / 1000 → 9.85 / 10.72 / 11.41 / 12.45. Every cell is at or above the label-free level, whereas naive fixed-step calibration was below it for m < 300 (AR log:116-125, 461). Posterior on/off. Hypernetwork vs pooled / leave-one-out / oracle (+0.97 / +0.23 / +0.20 / +0.61). Posterior-only vs adapter-only vs both (10.41 / 10.34 / 11.40). Calibration with 2-4-viewing averages raises the posterior gain to about +1.4. | E (move to main text) |
| 7.4 Rung 3: viewings k and the ranking flip | Test, zero track, k = 1/2/3/5/10/20/80: 7.9 / 13.1 / 17.2 / 23.0 / 31.1 / 37.6 / 44.8. Fit a/k + b against pure 1/√k (P1b). Ranking flip: SES-avail beats R3 at k=80 (34.1 vs 21.0) but loses at k=1, 4/4 users (AR log:349-353); M3 vs M2 +0.83 at k=1 but about −0.5 at k=80; crossover at about k=3. | E + N (fit) |
| 7.5 Per user | Ceiling vs accuracy scatter, with one pre-specified statistic (P1a). Paired lines per user. | N\* (T1 to make the ceiling a JSON) |
| 7.6 Rung 4: same session, other session, other day | Recentering source × query session, and calibration on day 1 used on day 2, on the release. A contiguous-block calibration variant. Paper: the raw-causal version with day-1 whitening. | N\* (T1; raw version T1 + T2) |
| 7.7 Rung 5: consumer headset | Three rows: as is, + clip, + clip + shift (val single 0.85 → 1.28 zero; cal300 1.37; 80-view 1.97 → 10.15). Posterior +0.12 [0.01, 0.22], 14/20. The 56 ms lag and the signal ratio predicted this. Add a lab-users-on-32-channels reference. Rewrite `:392-393`. | R + N\* (T1 masking, T2 retrain) |
| 7.8 Rung 6: training users | Slope per doubling: zero +2.02 [1.33, 2.62], cal300 +1.97 [1.43, 2.52], 4 users. Log and saturating fits side by side; the forecast is a range (cal300 at U=36: 11.4-14.8). Users vs trials per user (+1.61 vs +0.82) with the confound stated. Drop the "posterior gain vs U" row. | R |

### S8. Cost-accuracy map and deployment recipe (0.3 / 0.5), status N

- **F10:** Top-1 against the user's minutes, with separate panels for user-side costs, per-decision k and developer-side training users. The rungs are not nested, so do not draw them as one line.
- **Recipe:**
  1. per-wear whitening, label-free;
  2. 10 s of unlabeled data;
  3. 1-3 min of labels, ideally viewed 2-4 times;
  4. k chosen from the decision rate the application needs;
  5. recalibrate per day only if S7.6 says so.
- Replaces the ITR slide.

### S9. What did not work, and why the data predicted it (0.4 / 0.6), status R

`tab:negative`, regrouped by obstacle, with an evidence level per row. See §5.

### S10. Limitations (0.3 / 0.4), status R

Keep `:440-449`. Add:
- transductive MVNN;
- selection users among the reported users;
- pools and k averages mixing days;
- concept-distinct galleries only;
- one lab dataset;
- no ocular-artefact check (until T1);
- the weak use case for zero labels;
- unmeasured cap-setup cost;
- post hoc predictions;
- the meta-training leak.

### S11. Conclusion (0.15 / 0.25), status R

One answer per RQ1-RQ5.

### Back matter

**Course:**
- member contributions (required);
- a map from code, configs and logs to the claims (from `:467-478`; run tags and seeds go to `report/README.md`).

**Appendix (both versions):**
- per-user table, Top-5, the n × m ladder, the users table;
- M1 and its decomposition;
- the full fact sheet;
- the prediction-registration note;
- negative rows that rest on 3 dev users;
- paper only: the reproduction and the controls.

**Course page budget:** 0.2 + 0.6 + 0.3 + 1.0 + 1.2 + 0.9 + 0.4 + 2.6 + 0.3 + 0.4 + 0.3 + 0.15 ≈ 8.35 pages.

To fit 8 pages:
- merge S2 into S1;
- put F8 and F10 in the appendix;
- shorten S7.7 to 3 lines.

Check whether the course limit excludes references and the appendix **(ask teachers)**.

**Rubric map:**

| Criterion | Where it is earned |
|---|---|
| Reproduction (40) | S7.0 |
| Design and analysis (30) | S3, S4 + T3, S6, S7 |
| Report and defence (20) | structure, F1-F7, glossary |
| +10 reliable improvement | S7.1 / S7.3 paired tests with Holm correction |

**Brief items:**

| Brief requirement | Where it is met |
|---|---|
| gallery, repetitions, generalisation target | S3.3, S6 |
| selection on validation only (with disclosure) | S6 |
| shuffle and no-EEG controls | S7.1 |
| preprocessing fitted on train only | S3.2 (violation disclosed and quantified) |
| per-subject results | S7.5, appendix |
| training cost | T5 |
| negative results | S9 |

---

## 4. Figure plan

**Cost tiers:**
- **none**: data and numbers on disk; plotting only.
- **cheap**: CPU minutes to hours or GPU minutes, no training.
- **training**: GPU retraining.
- **new data**.

**Placement:** "C" means main text of the course report, "P" main text of the paper; anything else goes to the appendix.

| # | Figure | Data source / computation | Cost | Place |
|---|---|---|---|---|
| F1 | **Paradigm and recording timeline.** (a) 5 Hz RSVP with one 1-s epoch spanning 5 onsets; (b) one user: 2 days × 2 sessions, test run first, 5 training runs, rest runs; how an image's 4 viewings split 2 + 2 across days; (c) where the unlabeled, calibration and query pools and the test come from. | `/workspace/data/bci/things-eeg2-raw/bids/sub-*/ses-*/*_scans.tsv`, `*_events.tsv`; `processed/causal/sub-01/trials.npz`. Logic in the scratch scripts `ev.py`, `dur.py`, `ses.py` (see T0-6). | none / cheap | C, P |
| F2 | **Pipeline schematic with costs.** Device → per-wear whitening → shared trunk and 5 heads → recentering (label-free, 10 s) → adapter + amortised posterior (1 min of labels) → gallery. Each box tagged with its obstacle O1-O5, its frequency (shared / per wear / per user / per decision) and its cost. Right inset: decomposition bar M0 → shared-model changes → recentering → labels → posterior. | Drawing; diagram in the data-nature review §4. The decomposition bar needs one consistent evaluation-only run. | none (+ cheap) | C, P |
| F3 | **What is in a single trial.** (a) variance budget bar for sub-01: image-independent ERP 0.78%, image-specific 0.37%, own-image linear 0.041%, neighbours 0.22%, rest noise; (b) own-image R² in 20-ms bins (onset 60-80 ms, peak 100-120 ms, 0.556%); (c) lag × time overlap heatmap; (d) split-half image-reliability topomap at 100-200 ms, all users, occipital vs frontal/Fp. | (a-c) `/workspace/data/bci/realism/overlap_sub-01_offline.json`, AR log:152 and 575-597, `scripts/overlap_diagnostic.py`; (d) `/workspace/data/bci/things-eeg2-atm/compact/sub-XX/eeg_test_f16.npy` (200 × 80 × 63 × 250) with MNE. The 10-user versions of (a-b) use the same script. | (a-c) none for sub-01; (d) and 10-user versions cheap | C, P |
| F4 | **Averaging and its limit.** k-curves for M4 zero and cal300, STACKc2, R3 and within-user ATM-S (8.32 → 25.15) against pure 1/√k and the fitted a/k + b. Mark the crossover near k=3 and the ranking flip. Optional: within-user ceiling against k. | FR §5; `/workspace/data/bci/autoresearch/loso-STACKkP-final-sub-*.json` (`ladder.*.test_k*`), `loso-STACKc2K-*`, `loso-R3K-*`; fit logic in scratch `kcurve.py`; ceiling vs k from `scripts/noise_ceiling.py` (GPU-only now; a CPU port is easy) | none (+ cheap for the ceiling) | C, P |
| F5 | **Users.** (a) per-user noise ceiling vs M4 single-trial accuracy, and vs 80-view accuracy, clean users marked; (b) paired per-user lines, M0 → M4 and posterior off → on; (c, paper) within-user cross-day vs between-user RDM and ERP similarity, and each user's distance to the population vs accuracy. | (a) ceilings from AR log:263-269 (stdout only; regenerate to JSON) + FR §3; (b) per-user JSONs via `scripts/final_tables.py`; (c) compact data + the rep→day map | (a, b) none; (c) cheap | C (a, b), P |
| F6 | **Calibration budget.** Top-1 against m with posterior on vs off *in the same models* (not the M3-vs-M4 curve of `:320-321`); Top-1 against n (flat from 50). | ladder keys in the STACK-kP JSONs; `report/make_figures.py`; `/workspace/data/bci/autoresearch/posterior_STACKk*.json` | none | C, P |
| F7 | **Sessions and days.** (a) R0 realism-gap bars; (b) recentering source (same session / other session same day / other day) × query session; (c) calibration from day 1 used on day 2 vs same day, for recentering alone and for the full adapter + posterior; (d, paper) the raw-causal variant with day-1 whitening. | (a) `/workspace/data/bci/realism/runs/r0-*/`; (b, c) `/workspace/data/bci/emb/STACKk/sub-XX.npz`, `emb/STACKk-nets/`, `models/STACKkP/sub-XX.pt`, session map from `scripts/build_neighbours.py`; (d) `src/bci/raw/preprocess.py` on `things-eeg2-raw/osf-raw` | (a) none; (b, c) cheap; (d) cheap but long (CPU) + training for a retrain | C (a-c), P |
| F8 | **Consumer headset diagnosis.** (a) mean-ERP GFP curves, THINGS-EEG2 vs Alljoined, showing the 56 ms shift with equal peak widths (320 vs 336 ms); (b) amplitude tails (p99.9 = 18 vs 8 SD); (c) encoding r on the 32 shared channels; (d) accuracy bars none → clip → clip + shift → calibration, with a reference for lab users on 32 channels. | both compacts (`/workspace/data/bci/alljoined/compact`); `loso-xh-*.json`; the 32-channel reference by evaluation-time masking (cheap) or retraining | (a-c) cheap; (d) none + cheap / training | appendix (C), P |
| F9 | **Training-user scaling.** Top-1 against log₂U for the 4 held-out users, with log and saturating fits and residuals; a second x-axis in lab hours; inset of the U × f grid. | `/workspace/data/bci/autoresearch/loso-SU-U*-f*-sub-*.json`; `docs/experiments/volume_law.json` | none (fits are cheap) | C (merged with F6 as a panel), P |
| F10 | **Cost-accuracy map** (synthesis): separate panels for user-side minutes (n, m, other day, device), per-decision k, and developer-side training users. Chance and ceiling bands. | everything above | none + cheap | C, P |

**Optional figures:** teacher and layer screen bars (`loso-ST-*` JSONs, none); controls bar (FR §4, none); test-time-training ρ/β diagnostics (`/workspace/data/bci/runs/m1-inner-diag/`, none).

---

## 5. Cut, move to appendix, or move to "What did not work"

### Cut from the main text
- "Four steps, each tested against the previous one" (`:45-46`, `:192-199`), and the Step CI sub-rows of `tab:main` (`:239-252`). Replace them with a paired-contrast table.
- The forecast in the abstract and conclusion (`:33-34`, `:335-337`, `:461-462`). Keep it only in S7.8, with both fits.
- "Training noise" (`:262-263`). Replace with a statement about seeds.
- "Spearman 0.87 or more" (`:399`), unless verified.
- `tab:viewings` (`:578-592`), which duplicates F4.
- From the slides: ITR / bits per minute (move to backup as decision rate), "Each user is a lesson" (L316-318), the "shared lesson" until backed, and "10 s is free" without the MVNN caveat.
- "Buy users, not trials" as a recommendation. Keep it as a qualified result.
- Direction 1 recipes (E6-E8, J1, T1/T2) as methods. Reuse only their data facts (channel subsets, time windows) in S4.

### Move to the appendix
- M1 as a model row (it bundles five or more changes), with its decomposition (AR log:106-110; `docs/experiments/loso_LL_vs_L4.md`, `loso_R3_vs_L4.md`).
- The n × m ladder, the users table, Top-5, the per-user table (the course requires it, so it stays in the course appendix).
- The full notation table.
- Run tags and seeds (`:476-478`, to `report/README.md`).
- The "cal300, no posterior" headset row (to the text).
- Paper only: the reproduction, the controls table and the headset.

### Move to "What did not work" (S9), grouped by obstacle

Each row says whether the result rests on 3 dev users, 4 users or 10 users.

| Group | Entries | Predicted by |
|---|---|---|
| **Per-user input transforms** | KRON −1.82; SRC −1.89 / −1.54; A-spatialmix; V-film; MERP | O3: a 63×63 adapter has 3,969 parameters for 300 labels; MVNN has already whitened the sensors |
| **Whitening ("stretch")** | embedding whitening / GALA-style E4W (−0.19 / +0.12 vs SA1-rc-cal); temporal whitening; adaptive gain whitening +0.07; SIGReg; covariance recolouring; Euclidean alignment toward a frozen encoder −0.13 | O4: the release's per-session MVNN |
| **In-sample meta-training** | STACK-H −2.16 / −2.83; R3 hypernetwork −0.58 [−0.96, −0.19] per doubling of users without labels | cited by S5.5 as the reason for cross-fitting |
| **Removing neighbour responses** | STACK-B 2.69 vs 8.15, equal to its shuffled-neighbour control; proper ridge correction null (sub-01 1.87 → 1.88) | O2: neighbours carry 0.22% of the variance |
| **Label-free test-time training by reconstruction** | ρ ≈ 0, β < 0 in every fold; collapses at lr 1.0 | O1: reconstruction models the noise |
| **Cross-protocol pooling** | THINGS-EEG1 (STACK-C −1.02 / −0.66; EEG1x-L4 −1.70); Alljoined as extra training data (+0.04 at matched exposure) | 10 Hz SOA, 50 ms exposure and single viewing in EEG1; device signal in Alljoined |
| **Capacity** | depth 4: +0.55 on dev but +0.10 / −0.03 under LOSO; 2× steps −0.48 | methods lesson: why the LOSO-lite gate exists |
| **Rows to drop or merge** | "Adaptive gain whitening +0.07" (`:430`); "Input hypernetwork of M1, trend per doubling" (`:435`) | inconsistent baselines |

---

## 6. Work plan

**Priority:** P1 = do before the course submission; P2 = before any paper submission; P3 = nice to have or long term.

**CPU rule** (from the user's CLAUDE.md): the cgroup has 16 CPUs shared by all jobs. Measure use first and size pools to what is left (at most about 14 in total), use `nice -n 10` and `OMP_NUM_THREADS=1`, and make long jobs resumable.

### T0: writing only, plus figures from existing results (no compute)

| # | Item | Strengthens | Priority |
|---|---|---|---|
| T0-1 | Fix every error in §1.2 F, the ATM published row (verify), the M0 description, the training-shuffle caption, the negative-table baselines, the m=0 contradiction, "first 20", the stimulus vs room time. | report grade, credibility | P1 |
| T0-2 | Disclosures: transductive MVNN with R0 numbers; selection users and clean-user row; test visibility; about 66 configurations and 130 branches; pre-registered posterior rule; meta-training leak; seeds in captions. | honesty, brief compliance | P1 |
| T0-3 | Add the glossary (§2), the cost table (§2.4) and the model table (T4). | measurement clarity | P1 |
| T0-4 | Report results already on disk: hypernetwork vs pooled / leave-one-out / oracle; posterior-only vs adapter-only vs both; equal head weights; ranking flip; teacher screen (ResNet-50 L3 7.60, InternViT 7.35, bigG 6.96, DINOv2 6.74, ViT-H 6.55: no gain with size); "every label budget at or above label-free"; noise ceiling, SNR, overlap, latency; SESAME 54.0 and the reimplementation gap. | contributions 2-4; RQ2, RQ3 | P1 |
| T0-5 | Statistics on existing per-user numbers: Wilcoxon and sign tests, Holm correction over the 4 planned test contrasts, paired d_z. The ML reviewer computed d_z = 1.32 for the posterior gain. | +10 reliable improvement | P1 |
| T0-6 | Done 2026-12-14: the six analysis scripts are in `scripts/data_nature/` (`xsess.py` cross-session recentering, `kcurve.py` a/k+b fit, `ev.py` / `dur.py` / `ses.py` event, duration and session parsing, `imp.py` impedances). They are quick scratch versions: clean them up and give them JSON outputs before citing them. | reproducibility of the new facts | P1 |
| T0-7 | Figures from existing data: F2 (schematic), F3a-c (sub-01), F4 (k-curves + fit), F5a-b, F6, F9 (both fits), F7a. | report and defence (20) | P1 |
| T0-8 | Restructure the slides per §1.3. | defence | P1 |
| T0-9 | Rewrite following the skeleton (§3): introduction with RQs, related work, S3/S4, S9 regrouped, conclusion as answers. | narrative | P1 |
| T0-10 | Write the predictions of the open tests into a dated file in the repo **before** running them (§7, column "prospective"). | honesty of the "predictable" claim | P1 |

### T1: cheap compute, no training

| # | Question | Expected outcome / prediction | Cost | Strengthens | Priority |
|---|---|---|---|---|---|
| T1-1 | Recording timeline and durations for all 10 users | Confirms 2 days × 2 sessions; settles sub-02's dates, session length (1.5 vs 2 h) and in-lab hours | seconds (tsv parsing) | S3.1, F1, cost table | P1 |
| T1-2 | **Does recentering and calibration transfer across sessions and days?** (release, saved models) | Recentering offset behaves as a user trait. A quick unreplicated check on M3 embeddings, zero track, gave 9.43 / 9.29 / 9.37 for same session / other session same day / other day, against 8.71 with no recentering and 9.41 from all sessions. Prediction: calibration also transfers within ≤0.3 pp **(prediction to register)**. Also test a contiguous-block calibration (one run). | CPU minutes for the posterior; GPU minutes for the adapter | RQ4, F7b-c; turns `:450-451` from a limitation into a result | P1 |
| T1-3 | Evaluation-only ablations on M4 at 10 folds: n=0 (no recentering), pooled hyperparameters, a hypernetwork whose only inputs are (n, m), leave-one-head-out, gradient fine-tuning of the heads with 300 labels | n=0 about 0.7 below n=50 (SA1-rc gave +0.75, 4/4); the (n, m)-only hypernetwork recovers part of the +0.97; head fine-tuning ≤ posterior | a few GPU-h, evaluation only | RQ2, S7.1 decomposition, "is the hypernetwork needed" | P1 |
| T1-4 | Per-user noise ceiling saved as JSON, as a function of k, with day-1 templates and day-2 queries | Ceiling vs accuracy correlates at k=1 and not at k=80. Earlier values: r 0.72-0.82 on validation, Spearman 0.43-0.59 on test. Choose **one** pre-specified statistic now. | GPU minutes or a CPU port | P1a, F4, F5a | P1 |
| T1-5 | Time-resolved decodability (ridge per 20-ms bin; occipital vs all channels vs Fp1/Fp2) for all 10 users, as data statistics. ERP and topomap plots only if they come for free. | Information concentrated at 100-200 ms and in posterior channels; near zero after about 500 ms; Fp channels carry little (no eye shortcut) | CPU 5-10 min per user | O2, F3, the shortcut check | P2 |
| T1-6 | Channel and time occlusion on the saved M4 models | Posterior channels and 0-0.4 s carry most of the accuracy for new users too. This is the brief's "fewer channels, is cross-subject kept?" question. | GPU minutes | O2, brief | P1 |
| T1-7 | Variance budget and overlap for all 10 users (`scripts/overlap_diagnostic.py`) | Image-specific share well below 1% for every user; ranking follows the ceiling | CPU minutes per user | O1, F3a | P2 |
| T1-8 | Fit the k-curve model 1/d′² = a/k + b per user with CIs | Trial noise dominates up to k ≈ 3.4 (fit a = 0.52, b = 0.154 zero; 0.43 / 0.137 cal300); the crossover of training on 1-4 averages should land near this k | seconds | P1b, the ranking-flip contribution | P1 |
| T1-9 | **Variance components over the nested design** (user ⊃ day ⊃ session) of the embedding offset and of per-image responses, from the saved embeddings and the repetition → day map. Also each user's distance to the population mean vs accuracy. | $\sigma^2_{\text{day}} \ll \sigma^2_{\text{user}}$ (calibrate once per user); the distance to the population correlates negatively with zero-track accuracy; $\sigma_b^2/\sigma_w^2$ feeds the scaling prediction P3d | CPU about 10 min | O3, O4, P3d, P4a; answers "once or repeatedly?" | P1 |
| T1-10 | Time on task: accuracy by run 1-5, morning vs afternoon; impedance vs session quality (n = 40 sessions) | Small decline over runs; weak impedance effect; session quality varies (sub-03 5.90-11.85 by session, about ±1.3 pp per cell) | CPU minutes | O4 | P3 |
| T1-11 | Headset diagnostics: GFP latency curves, tails, Alljoined noise ceiling on 32 channels, and a lab-on-32-channels reference by masking | If the Alljoined ceiling is about 3× lower than the lab's on the same channels, the gap is device signal, not domain | CPU / GPU minutes | O5, F8, rewrite of `:392-393` | P2 |
| T1-12 | Raw causal preprocessing for the other 9 users (sub-01 is done), keeping session, run and onset per trial | Enables realistic day-1 whitening. sub-01 took about 20-25 min at 3 workers; 9 users about 3-4 h at 3 CPUs; about 3.1 GB float16 per user per variant | CPU hours, resumable, nice | O4, MVNN disclosure → result | P2 |
| T1-13 | Posterior on other backbones where embedding dumps exist; dump M0 and M1 embeddings and meta-train | The posterior helps on any backbone at k=1 and not at k=80 | dumps need GPU evaluation; meta-training is minutes | "different model types" | P2 |
| T1-14 | Verify "Spearman ≥ 0.87" from the `loso-*` JSONs | keep or drop | seconds | `:399` | P1 |

### T2: GPU reruns

| # | Question | Expected outcome | Cost | Strengthens | Priority |
|---|---|---|---|---|---|
| T2-1 | Seeds: at least 3 for M2, M3 and M4 (M4 needs one more) | Retraining noise floor about 0.1-0.15 pp; per-user differences up to 0.8; the main contrasts should survive | about 5 runs × 5-6 GPU-h ≈ 30 GPU-h | every main claim | P1 for the paper, P2 for the course |
| T2-2 | Deployable preprocessing: retrain M4 on causal data with whitening from the user's unlabeled pool; then cross-day with day-1 whitening | Some loss on day 2, recovered by label-free re-whitening from day-2 data. Within-user R0: no whitening −8.7; calibration-fitted whitening −1.6. **(prediction to register)** | needs T1-12; about 6 GPU-h per 10-fold run | removes the MVNN caveat; RQ4 for real | P2 |
| T2-3 | Faithful SESAME: concept-level loss + scalp rotations, or ask the authors for code | Closes part of the 12-point gap at k=80; tests whether the k=1 ranking holds | 1-2 days of engineering + about 6 GPU-h | fair baseline | P2 |
| T2-4 | Euclidean alignment (He & Wu), trained and tested, on M3 | Near zero on the release (MVNN already aligns); positive on causal data | about 6 GPU-h | classical BCI baseline | P2 |
| T2-5 | Other model families under the same ladder: posterior on M0 / M1; a classical shrinkage-LDA / ridge-on-ERP baseline; optionally EEGNet / NICE in the STACK protocol | The ladder shape (n flat, m rising, posterior only at k=1) holds across decoders | about 6 GPU-h per family; the linear baseline is CPU | protocol generality, the user's "different types of models" | P2 |
| T2-6 | Known-user single-trial reference with the same backbone | Lets us state what fraction of the gap from zero labels to full data 1 min of calibration closes (sub-01 within-user single trial was 7.8 on the old recipe) | about 5 GPU-h | narrative | P2 |
| T2-7 | Scaling robustness: all 10 held-out users, 3 random subsets per U, U ∈ {1, 2, 3, 4, 6, 9}; compare log and saturating forms; external form test on THINGS-EEG1 (49 users) | Distinguishes the two functional forms; bends where the between-user variance is reached | 50-75 GPU-h (+30-60 GPU-h for EEG1) | RQ5, forecast | P2 / P3 |
| T2-8 | Lab users restricted to the 32 Alljoined channels (retrained); new-user results with fewer channels | Separates channel loss from device change | about 6 GPU-h each | O5, brief | P3 |

### T3: new data and collaboration

| # | Item | Why | Priority |
|---|---|---|---|
| T3-1 | Send the teachers the questions in §8 with this blueprint | decide MVNN handling, scope, page limit, data access | P1 |
| T3-2 | New recordings with the deployment protocol: a contiguous calibration block, cap removed and re-applied on separate days, setup time measured, ideally the same users across days and a consumer headset in parallel | the first clean confirmation set; real cross-day and cost measurements | P3 (months) |
| T3-3 | Alljoined data with session labels (our compact copy has none; the paper says sessions were on separate days) | cross-day test on a consumer device (the paper says sessions were on separate days) | P3 |
| T3-4 | Contact the SESAME authors for code or numbers at k=1 | fair baseline | P2 |
| T3-5 | Venue and co-advising (JNE / TNSRE, NeurIPS D&B, IJCAI-27) | see §9 | P2 |

**Minimum set for the course deadline:** T0-1 to T0-10, T1-1, T1-2, T1-3, T1-4, T1-5, T1-6, T1-8, T1-14.

**Minimum set for a paper:** the course set plus T1-12 / T2-2, T2-1, T2-3 or T3-4, T2-4, T2-5.

---

## 7. Data-nature section plan: obstacles, predictions, tests

**How to present this honestly.** Most of the method was found by search before these analyses were written up, so most predictions are **post hoc explanations**. Say so in the prediction register (Table T3). Gain credibility by registering the open predictions (marked **prospective**) in a dated repo file before running T1-2, T1-4, T1-6, T1-11 and T2-2.

| ID | Obstacle and data property | Quantitative prediction | Component it motivates | Test (status) | Type |
|---|---|---|---|---|---|
| **P1a** | O1. Image-specific variance is 0.37% of a single trial (signal-to-noise ratio about 1/270, AR log:152). Per-user ceiling 7.4-36.8%. | A user's single-trial signal-to-noise ratio predicts that user's single-trial accuracy, but not their 80-view accuracy. A new user reaches about half the within-user ceiling (test 8.0-9.5% vs 20.1%). | none (bounds expectations) | Ceiling vs M4 per user: r 0.72 (zero val) / 0.82 (cal300 val); −0.22 at k=80. Redo with one pre-registered statistic (T1-4). | post hoc → re-test on clean users |
| **P1b** | O1. Averaging k viewings divides trial noise by k, but decoder or representation error does not average away. | Pure 1/√k predicts 85.6% at k=10 (observed 31.1). The model 1/d′² = a/k + b (a = 0.52, b = 0.154) has trial noise dominate only up to k ≈ 3.4, so: (i) training on 4-averages mismatches single-trial queries; (ii) a crossover near k=3; (iii) per-user corrections help at k=1 and vanish at k=80. | training on random 1-4-viewing averages (S5.2) | Crossover at about k=3 (AR log:635-640); M3 − M2 +0.83 at k=1, about −0.5 at k=80; posterior gain gone at k=80. The fit uses the same curve it explains (2 parameters, 7 points); cross-check per user (T1-8). | post hoc |
| **P2a** | O2. Information starts at about 60-80 ms and peaks at 100-200 ms. Low-level features win at 40-120 ms, CLIP after 160 ms. Mid-level layers carry it. | Intermediate-layer targets beat final embeddings; teacher size does not matter. | targets (S5.1) | Teacher screen (no gain with size); MH-r3 ≈ MH-vit9; LL-head +1.96 / +1.75 (4/4) | post hoc |
| **P2b** | O2. Information is posterior and early. | Posterior channels and 0-0.4 s keep most new-user accuracy; Fp1/Fp2 contribute little (no eye-movement shortcut). | none (channel-count question) | Within-user E3 / E4: 17 channels keep 97%, 0.4-0.8 s gives 2.20. New-user occlusion (T1-6). | **prospective** for new users |
| **P2c** | O2. 200 ms SOA puts 5 onsets in each epoch, but neighbours carry only 0.22% of the variance. | Removing the neighbours cannot change decodability; trials at sequence position 1 decode within ±0.5 pp of the others. | none | STACK-B = its shuffled control; ridge correction null; position test (cheap) | post hoc (+ prospective position test) |
| **P3a** | O3. On the release, users differ mostly by a first-order offset in embedding space. Its estimate error falls as 1/√n. | Recentering saturates within tens of trials. | label-free recentering (S5.3) | n = 50 → 9.52 vs n = 4000 → 9.44; n=0 at 10 folds pending (T1-3) | post hoc |
| **P3b** | O3. 63×63 adapter = 3,969 parameters for 300 labels; MVNN has already whitened the sensors. | Richer per-user input transforms and second-order whitening are neutral or negative. | small adapter only; whitening not used | negative table (S9) | post hoc |
| **P3c** | O3. Per-user binomial SE is about 0.7 pp at 2,000 queries, so 300 labels cannot tune per-user hyperparameters. A backbone fits its own training users, so they need no correction. | Hyperparameters must be amortised across users; per-user leave-one-out tuning should fail; an in-sample meta-learner learns "no correction". | cross-fitted amortised posterior (S5.4-5.5) | Hypernetwork +0.97 vs leave-one-out +0.20 / pooled +0.23 / oracle +0.61; STACK-H −2.16 / −2.83; R3 hypernetwork −0.58 per doubling | post hoc (the mismatch diagnosis came before the cross-fitted design: verify in AR log order) |
| **P3d** | O3. A random-effects model: between-user deviation σ_b² against within-user noise σ_w². | Shared-model error falls with U until it reaches σ_b², so the +2 pp per doubling must bend at a U predicted from σ_b²/σ_w². | more training users | Not computed yet (T1-9 gives σ_b²/σ_w²; T2-7 tests the form) | **prospective** |
| **P4a** | O4. Variance components of the embedding offset: if $\sigma^2_{\text{day}\mid\text{user}} \ll \sigma^2_{\text{user}}$ (to be estimated, T1-9), the offset is a user trait. | The embedding offset and the label calibration transfer across days on the release (loss ≤0.3 pp). | calibrate once per user | Quick check: offset same-session 9.43 vs other-day 9.37 (+0.06, 6/10 users). Full test T1-2. | **prospective** for calibration |
| **P4b** | O4. Same as P4a, on deployable data. | Without the transductive MVNN, whitening fitted on day 1 loses accuracy on day 2; label-free re-whitening from minutes of day-2 EEG recovers most of it. | per-wear whitening (S5, front end) | R0 within-user bounds; T1-12 + T2-2 | **prospective** |
| **P5** | O5. Alljoined: encoding r 0.02-0.07 vs 0.10 for THINGS-EEG2 on the same 32 channels; p99.9 = 18 vs 8 SD; half-max onset 128 vs 72 ms with equal peak width (a constant 56 ms delay, not jitter). | Without clipping the decoder collapses; a fixed shift helps; single trials stay near chance whatever the alignment; training on consumer users does not fix it (signal-limited). | clip + population shift (S5.6) | 0.54 → 1.39 with clipping; shift 0.85 → 1.29 (18/20); Alljoined-trained 1.2-1.7%. Lab-on-32-channels and Alljoined ceiling pending (T1-11). | post hoc + **prospective** reference |
| **P6** | Cross-protocol (THINGS-EEG1: 10 Hz, 50 ms, a single viewing). | Each EEG1 user is worth a small fraction of an EEG2 user; pooling without per-dataset stems dilutes training. | none | STACK-C −1.02 / −0.66; per-user EEG1 encoding r (cheap) | post hoc |

**Alignment frame for S5** (replaces the earlier "neuroscience text"). Map the system onto the recenter / stretch / rotate decomposition of BCI transfer learning (He & Wu 2019; Zanini 2018; Rodrigues 2019):
- MVNN is sensor-level, per-session recentering and stretching, already in the release;
- embedding recentering is "recenter" (estimates $o_u$);
- embedding whitening is "stretch", and it was negative;
- the ridge posterior is a supervised, regularised "rotate" (estimates $R_u$).

This frame, together with the O1-O5 models, is the whole theory section. There is no physiology section.

---

## 8. Questions for the teachers (in priority order)

1. **Preprocessing compliance.** The ATM release of THINGS-EEG2 applies MVNN fitted per session on all trials, test trials included. Is it acceptable to keep it and disclose it with the measured cost (−8.7 / −1.6 pp within one user), or do you expect a rerun with causal preprocessing and whitening fitted on calibration data only?
2. **Selection users.** Seven of our 10 held-out users were used for development decisions. Is disclosure plus a separate row for the 3 clean users enough, or should we hold out confirmation data (THINGS-EEG1 users, or new recordings)?
3. **Scope and length.** Does 6-8 pages exclude references and appendix? Should Direction 1 (known user, 80 repetitions) and Direction 2 (new user, single trial) share one report as two operating points, or should one lead?
4. **Data access.** Can the lab provide or record users with the deployment protocol: a contiguous calibration block, the cap re-applied on separate days, setup time measured, possibly a consumer headset in parallel? Do you know of other multi-session THINGS-style datasets?
5. **Calibration practice.** How long does cap preparation take in your lab (gel vs dry), and how often do you recalibrate deployed ERP or RSVP systems? This decides whether minutes of calibration matter next to setup time.
6. **Use case.** In passive RSVP the display knows the image, so labels are free and only time costs. Is a zero-label track meaningful (images the system did not choose, covert attention), or should we centre the report on short labeled calibration?
7. **Depth of the data analysis.** We plan a quantitative data section (signal-to-noise ratio and noise ceiling, an averaging model, variance components over user / day / session, device shift) without physiology. Is that the right level for the course, or do you expect any ERP or topographic interpretation?
8. **Compute.** Is there GPU budget for about 30 GPU-h (seeds) and 50-75 GPU-h (scaling robustness)?
9. **Publication.** Would you advise, or co-author, a paper, and which venue fits: J. Neural Eng. / TNSRE for the calibration and session story, or an ML venue? IJCAI-27's paper deadline is Jan 11, 2027 (literature review, verify).

---

## 9. Risks and honest caveats

- **n = 10 users.** Every interval rests on 10 or fewer independent units. Percentile bootstrap under-covers at this n; add exact Wilcoxon or sign tests. Scaling rests on 4 users. A bootstrap over 4 users has only 35 distinct resamples.
- **Forking paths.** About 130 `ar/*` branches; 440 result JSONs covering 66 distinct LOSO configurations; ~55 experiment files; the dossier's "~150 variants" is a round figure for the same. The development metric already overstated one gain (+0.55 on dev became about +0.1 at 10 folds). Validation numbers are optimistic. Only sub-02/04/06 are clean, and n=3 cannot confirm anything. Treat test as confirmatory with Holm correction over a small planned family, and say that test numbers were visible during development.
- **Seed bug.** M4 runs 1 and 2 shared a seed (3 runs, 2 seeds); M0-M3 have single seeds. Per-user differences between same-seed reruns reach 0.8 pp. The paired posterior gain is measured within each trained model, so it is unaffected, but differences between models are not.
- **Scaling extrapolation.** The forecast rests on 4 held-out users (also selection users), one random subset per U, and U ∈ {2, 4, 6, 9}. A log fit and a saturating fit match equally well (cal300 at U=36: 14.8 vs 11.4). "Users beat trials" is confounded with image diversity, and the old recipe showed the opposite.
- **Transductive MVNN.** Claims about cheap label-free adaptation, "10 s suffice" and cross-day stability on the release are all conditional on per-session whitening that used the query session's own data. Until T2-2, state them as bounds.
- **Meta-training leak.** Each fold's hypernetwork sees embeddings from backbones that were trained with the held-out user.
- **Small effects.** The posterior adds +0.79 pp (relative +7.5%, about 0.27 between-user SD). The per-user binomial SE (about 0.7 pp) is of the same size, so the paired design carries the result.
- **Post hoc predictions.** The "predictable from the data" framing is mostly retrospective. Register the open predictions before running them.
- **Novelty for an ML venue.** The backbone is SESAME (our version trails the paper by about 9-12 pp at k=80). Recentering is Euclidean alignment in embedding space. The posterior combines R2-D2 with hyperparameter meta-learning. The contributions are the protocol, the regime finding, the data analyses and the cross-fitting lesson, which fits JNE, TNSRE or NeurIPS D&B better than an IJCAI main-track paper.
- **Unverified facts.**
  - sub-02's session dates (ses-01 is dated after ses-02..04, perhaps re-recorded);
  - in-lab durations for users other than sub-01;
  - cap-setup time;
  - which ATM published row to cite;
  - the test-repetition → session permutation beyond sub-01;
  - the arXiv IDs and titles of SESAME (2612.12179) and GALA (2611.24206);
  - the cross-session quick check (a scratch script on M3 embeddings, zero track only, unreplicated).

  Resolved by the fact-check: the reference is Fz, the online filter is 0.1-100 Hz, and sessions run 2 per day on 2 days.

---

## Appendix: scores of the three proposed structures

**Proposals:**
- **Obstacle-first:** data → obstacles → one component per obstacle → results test the predictions.
- **Assumption ladder:** deployment setting → rungs priced in user minutes → STACK-kP as instrument.
- **Scaling / decomposition claim:** "the shared decoder sets accuracy; per-user calibration adds a bounded amount".

Scores are 1-10 per criterion.

| Criterion | Obstacle-first | Assumption ladder | Scaling / decomposition |
|---|---|---|---|
| Fit for a graduate BCI + neuroscience course | 9 | 8 | 6 |
| Fit for an ML / neuro paper | 6 | 8 | 7 |
| Shows the obstacles are predictable from the data | 10 | 8 | 6 |
| Evidence already available (high = little new work) | 6 | 6 | 8 |
| Honesty (claims match evidence, gaps visible) | 6 | 9 | 5 |
| **Total** | **37** | **39** | **32** |

**Note after the scope change (ML-led, data quantified, no physiology).** Obstacle-first loses its "neuroscience course" advantage. The ladder stays the winner, and its data section is now statistical (S4).

**Winner: the assumption ladder.** It answers the user's practical questions directly: what calibration costs, whether it is needed once or per day, and whether one sitting or several days matters. It makes unmeasured rungs visible instead of hiding them, and it gives a protocol contribution that survives the modest ML novelty.

**Grafted into the unified skeleton:**
- From **obstacle-first**: the dedicated data section with numbered predictions; the prediction register with a "prospective / post hoc" column; "one component per obstacle" in the method; the negative results grouped by obstacle.
- From **scaling / decomposition**: the decomposition inset (shared-model changes vs per-user steps, F2); the ranking-flip result as a named contribution; the scope condition "beyond per-session whitening".

**Rejected:**
- The **decomposition claim as the headline**. The transductive MVNN cuts directly against "per-user adaptation is bounded", and "bounded" holds only for the adaptations we tried.
- The **scaling law as the headline**. It rests on 4 selection users, and its functional form is unidentified.