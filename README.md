<img src="assets/icon.svg" width="64" height="64" alt="">

# BCI Visual Decoding

**Goal:** Given EEG recorded while a participant views a natural image, rank the candidates in a fixed gallery. Report how often the correct candidate ranks first (Top-1) or among the first five (Top-5). Reproduce one main baseline on one dataset, then test one research question in a controlled experiment. A teammate should be able to rerun training and evaluation from the same configuration and verify the reported results against the logs. **Image reconstruction is optional; it does not replace retrieval.**

**Project status:** Final report and defence slides are in [`report/`](report/README.md): `report/main.pdf` (report) and `report/slides.pdf` (slides; an HTML version of the deck also exists). Two directions: a known user (Direction 1, branch `main`) and a new user from single trials (Direction 2, this branch). A one-page visual overview of the architecture, the hypernetwork, calibration and meta-training is [`report/figures/overview.png`](report/figures/overview.png).

The course brief (`Proj.pdf`) covers common requirements on pp. 2–7, visual decoding on pp. 17–19, experiments and grading on pp. 20–24, and references on p. 26. Teams of three choose one of four tracks. Each track accepts up to five teams, in order of registration on the Tencent Docs sheet.

## Deliverables and grading

| Milestone | What the team needs to provide |
| --- | --- |
| Proposal | Name the track, dataset, and main baseline. State one research question in a sentence and explain what evidence would support or refute the hypothesis. |
| Baseline check | A complete retrieval results table, the exact training and test commands, and the configuration needed to reproduce the table. |
| Research check | Compare the baseline and the proposed change under the same protocol. Include a key ablation or shuffled-pair control, a robustness check, and an analysis of failures. |
| Final submission | **Code, configurations, logs, model, written report, and oral defense.** The suggested report length is 6–8 pages of main text. State each of the three members’ contributions. Follow course announcements for dates, final length requirements, and submission instructions. |

Grading: **40 points** for reproducibility (a consistent protocol, complete runs, and verifiable records); **30** for research design and analysis (question, controls, ablations, and conclusions); **20** for the report and defense (clarity, contributions, limitations, and reflection). A reliable improvement can earn **10 bonus points**. Report only results measured by this team. Matching a paper’s score is not a requirement; a well-supported finding of no improvement is a valid conclusion.

## Dataset and baseline options

| Course reference | Role in this project |
| --- | --- |
| [THINGS-EEG2 authors’ repository](https://github.com/gifale95/eeg_encoding) · [Data on OSF](https://osf.io/3jk45/) | Recommended main dataset (10 participants). Start with the authors’ preprocessed EEG and image features. Record the source and version of each and how they map to stimulus IDs. |
| [THINGS-EEG1](https://www.nature.com/articles/s41597-021-01102-7) | An alternative acquisition protocol for an optional follow-up. Running both datasets is not required. |
| [NICE](https://github.com/eeyhsong/NICE-EEG) | Aligns EEG and image representations through contrastive learning. Its concept-template protocol ranks a representative feature for each test concept. **This is not retrieval of the exact image shown to the participant.** Do not compare scores across these protocols. |
| [ATM / ATM-S](https://github.com/ncclab-sustech/EEG_Image_decode) | ATM-S is a retrieval baseline; the generation module is optional. The upstream README points to `develop` for validation splitting and early stopping. Record the exact commit and validation split rather than relying on a moving branch. |

## ATM-S baseline reproduction

The first baseline is implemented in `src/bci/`. It uses the ATM-S encoder from the reference repository at commit `49cb3a2` and the byte-identical THINGS-EEG2 ATM data mirror [`2Levi/eeg2img-THINGS_EEG2`](https://huggingface.co/datasets/2Levi/eeg2img-THINGS_EEG2). The mirror records its source revision and provides `SHA256SUMS` for every file.

| Setting | Choice |
| --- | --- |
| EEG input | 63 channels x 250 samples, 250 Hz, approximately 0 to 0.996 s after stimulus onset. The release is already multivariate-noise-normalised. |
| Training material | 16,540 images from 1,654 concepts, four repetitions per image. |
| Test material | 200 unseen images, one image per concept, 80 repetitions per image. |
| Candidate gallery | The 200 test images; retrieval is 200-way, not concept-template matching. |
| Selection stage | Hold out 200 of the 1,654 training concepts. Train on the other 1,454 concepts. Validate with image 0 of each held-out concept as both the gallery item and the query, averaging the four repetitions. This mirrors the test protocol exactly except for the repetition count. Select the epoch by validation Top-1, then Top-5. |
| Final stage | Retrain from scratch on all 1,654 concepts for the selected number of epochs. Evaluate the 200-way test set once, averaging 80 repetitions per image. |
| Reporting | Top-1 and Top-5 per subject, mean +/- sample standard deviation across subjects. |

This protocol avoids the reference repository's test-set epoch selection. It also uses zero-based subject indices, so `sub-10` receives its own subject embedding rather than the shared fallback. Those are deliberate differences from the upstream training script and should be stated in the report.

### Data and environment

```bash
# On a workstation with access to the AFS gateway; downloads and copies one
# file at a time, then verifies byte counts on AFS.
export BCI_ROOT=/data/afs/<account>/bci
export AFS_BCI_ROOT="$BCI_ROOT"
bash scripts/fetch_data_mac.sh

# On AFS/CCI, create the portable Python environment once.
ssh <afs-gateway> "bash $BCI_ROOT/repo/scripts/setup_env.sh"
```

On a Mac with both Ethernet and Wi-Fi, the default route is not always the fastest one for the Hugging Face CDN. Measure both and set `DOWNLOAD_IFACE` when needed, for example `DOWNLOAD_IFACE=en1 bash scripts/fetch_data_mac.sh`.

The data release is about 103 GB for the 10 training arrays plus the test arrays, images, and features. Verify it against the release manifest before training:

```bash
BCI_ROOT=/data/afs/<account>/bci bash "$BCI_ROOT/repo/scripts/verify_data.sh"
```
 `fetch_data_mac.sh` starts with `sub-01` so the pipeline can be checked before the remaining subjects finish downloading. Do not put the data in Git.

### Run the baseline

```bash
export BCI_ROOT=/data/afs/<account>/bci
export BCI_PYTHON="$BCI_ROOT/envs/atm/bin/python"
export SUBJECTS=sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08,sub-09,sub-10
export RUN_ID=baseline-20261205
bash "$BCI_ROOT/repo/scripts/run_baseline.sh"
```

On a 4-GPU ACP node the script assigns subjects round-robin to the four GPUs, runs selection and final training serially per subject, and writes `summary.csv`, `summary.md`, and `summary.json` under `$BCI_ROOT/runs/$RUN_ID/`. Each subject directory contains the selected epoch, per-epoch history, test metrics, per-image ranks, and model weights.

The ACP command must redirect the script's output to AFS and propagate its exit code:

```bash
L=/data/afs/<account>/bci/runs/<run-id>/acp.log
mkdir -p "$(dirname "$L")"
{ BCI_ROOT=/data/afs/<account>/bci \
  BCI_PYTHON=/data/afs/<account>/bci/envs/atm/bin/python \
  bash /data/afs/<account>/bci/repo/scripts/run_baseline.sh; rc=$?; echo EXIT=$rc; exit $rc; } > "$L" 2>&1
```

Replace every `<account>` placeholder with the actual AFS account. The course report should cite the exact data revision, upstream commit, configuration file, and run directory used for each number.

### Baseline result

Run `baseline-atms-all-1gpu-20261206T1010Z` (ACP job `pt-r21ekl30`) completed all ten subjects. Every EEG, image, and feature file passed `SHA256SUMS`. Each row is 200-way retrieval on the official test images, with 80 test repetitions averaged. The epoch was selected on 200 held-out training concepts using exact-image validation.

| Subject | Top-1 | Top-5 | Best epoch |
| --- | ---: | ---: | ---: |
| sub-01 | 16.50% | 50.00% | 9 |
| sub-02 | 27.00% | 48.00% | 9 |
| sub-03 | 24.00% | 59.00% | 15 |
| sub-04 | 26.00% | 60.50% | 9 |
| sub-05 | 17.00% | 45.00% | 21 |
| sub-06 | 22.50% | 55.00% | 25 |
| sub-07 | 26.00% | 59.00% | 15 |
| sub-08 | 37.50% | 70.00% | 16 |
| sub-09 | 26.00% | 57.00% | 9 |
| sub-10 | 29.00% | 61.50% | 18 |

**Mean Top-1: 25.15% +/- 5.99. Mean Top-5: 56.50% +/- 7.34** (sample standard deviation across subjects).

The ATM-S row in the reference paper reports 23.73 +/- 7.62 Top-1 and 52.71 +/- 9.71 Top-5 across subjects (Table 3). The paper uses its own validation and epoch-selection protocol, so these numbers are context rather than an exact target.

Artifacts are under `/data/afs/<account>/bci/runs/baseline-atms-all-1gpu-20261206T1010Z/`: `summary.csv`, `summary.json`, per-subject `metrics.json`, per-image ranks, and model weights. The run used one GPU because the four-GPU queue was unavailable; the training script and protocol are identical.

## Current follow-up experiment

The next controlled experiment evaluates how test-time repetition averaging
affects retrieval on the frozen baseline models. It changes only the number of
test repetitions and uses the same gallery, labels, checkpoints, and
preprocessing. See [docs/experiments/repetition_curve.md](docs/experiments/repetition_curve.md).
Phase 0 results: [docs/experiments/repetition_curve_results.md](docs/experiments/repetition_curve_results.md).
Comparison and selected contribution: [docs/experiments/comparison.md](docs/experiments/comparison.md).

Selected result: **J1 (T2e2 + shared-split joint training + subject adapters)** reached 50.80% / 82.40% inductive-calibrated and 42.50% / 74.85% inductive-raw on the test set, versus 37.25% / 69.75% and 25.15% / 56.50% for B0. See the comparison document.
Calibration details: [docs/experiments/calibration_results.md](docs/experiments/calibration_results.md).
Channel and time-window ablations: [docs/experiments/ablation_results.md](docs/experiments/ablation_results.md).
Multi-positive training result: [docs/experiments/multi_positive_results.md](docs/experiments/multi_positive_results.md).
New-split confirmation and training comparison: [docs/experiments/new_split_results.md](docs/experiments/new_split_results.md).

## New-user track: single-trial decoding for a user the model never saw

Generalisation target: **new participant** (10-fold leave-one-subject-out on THINGS-EEG2), seen-category images,
**single-trial** queries, 200-way gallery of real images (chance 0.5% Top-1). The new user supplies unlabelled trials
and optionally labelled ones (300 calibration trials = 1.7 min in the room; 50 unlabelled trials = 17 s). Final
method **STACK-kP** (M4 in the report): SESAME-style multi-head backbone trained on random 1-4-viewing averages,
label-free recentring, an input adapter, and an amortised per-user ridge posterior whose 11 hyperparameters a small
hypernetwork (6,731 parameters) predicts; the hypernetwork is meta-trained on out-of-sample (cross-fitted) users.

| 10 held-out users, single-trial Top-1 (%) | no labels | 300 labels |
| --- | --- | --- |
| M0: subject-agnostic ATM-S, test | 3.37 | 3.66 |
| M4: STACK-kP, test | 8.02 | 9.51 |
| M4: STACK-kP, validation (3-run mean) | 9.45 | 11.40 |

How the five models M0-M4 differ, how per-user adaptation works and how the hypernetwork is learnt: report
Section 5 (Figures 3-5) and [`report/figures/overview.png`](report/figures/overview.png).

All tables, controls, per-user results and figures: [docs/experiments/final_results.md](docs/experiments/final_results.md)
(generated by `scripts/final_tables.py`). Full experiment log, including negative results:
[docs/experiments/autoresearch_log.md](docs/experiments/autoresearch_log.md). Reproduce end to end (resumable):
`GPUS="0 1" bash scripts/reproduce_final.sh`.

## Retrieval protocol: decisions to make before training

An EEG sample has shape **channels × time samples**. The course example of `32 × 1000` represents 32 channels sampled at 250 Hz for 4 seconds; it is not a THINGS-EEG2 input specification. Preserve `subject_id` (participant), `session_id` (recording session), `trial_id` (shared by a trial and its derived windows or augmentations), and `stimulus_id` (image shown) to check splits and pairings.

| Decision | What to fix and document |
| --- | --- |
| Preprocessing | Specify channels, sampling rate and any resampling, filter band, stimulus-relative time window, and input representation (time series or features). Fit transformations such as normalization on training data only, then apply them to validation and test data. |
| Splits and generalization | State whether testing is within or across participants and on seen or unseen stimuli. Keep a trial and all its derivatives in one split. Hold out whole sessions to claim cross-session generalization, participants for cross-participant generalization, and stimuli for unseen-image retrieval. A claim about both new participants and new stimuli requires both to be held out. |
| Candidate gallery | Fix its membership and size. Identify each candidate as a concept template or an actual stimulus image. Compare Top-1 and Top-5 only when methods use the same gallery and evaluation script. |
| EEG repetitions | State whether each query uses a single trial or an average of a specified number of repetitions of the same stimulus. Never average across split boundaries. |
| Model selection | Fit the model on the training set. Reserve validation data from the training side for hyperparameters, checkpoint selection, and early stopping. Evaluate on the test set only after those decisions are final. **Never select an epoch using test results.** |
| Controls and provenance | Include a control that shuffles EEG–image pairings and state where shuffling occurs. Record the random seed, split ID, and the single change relative to baseline in the experiment configuration. |

If we attempt reconstruction, fix generation parameters and the rule for selecting examples **before** inspecting outputs. Include a shuffled-pair control. The images in the course brief are examples from a paper, not team results; attractive samples alone do not demonstrate that EEG contributed to reconstruction.

## Research question and results

The brief suggests testing **time window, channel count, or number of repetitions averaged**. Choose one. For example: “With the candidate gallery fixed, does a smaller channel set preserve cross-participant retrieval performance?” To test this, define the full and reduced channel sets in advance. Keep splits, feature processing, model, and training budget constant; examine both mean performance and variation across participants. This is an example, not a team decision.

| Minimum experiment | Purpose and comparison |
| --- | --- |
| Baseline | Establish reference results with a fixed split, input, and evaluation script. |
| Proposed change | Change only the factor under study. Match the training budget and model-selection rule. |
| Ablation or pairing control | Remove a key component or shuffle EEG–image pairings to test an alternative explanation. Hold other components and test conditions fixed. |
| Robustness check | Repeat the comparison across a predefined set of participants or seeds. Do not select the best run after seeing the results. |

For each result, report the **method and single change, split ID, Top-1, and Top-5**. Link each row to its configuration and run record. Report **mean ± standard deviation** and state whether it summarizes participants or seeds. Include per-participant differences, training cost, and failure cases.

## Repository layout

```text
src/              EEG loading and splitting, retrieval models, evaluation code
scripts/          Shared entry points and helper scripts
tests/            Automated tests; do not use real participant data as fixtures
configs/          Shareable examples and experiment configurations
  experiments/    JSON/YAML configurations for reproducing reported runs
assets/           Project icon used by this README
_local/           Local workspace; ignored by Git
  chats/          Chat exports and excerpts
  agents/         Agent plans, prompts, and execution notes
  notes/          Personal drafts and debugging notes
  private/        Private settings and course materials
  data/           EEG, stimuli, and image features, organized by source and version
  outputs/        Configuration snapshots, logs, metrics, weights, and plots by run ID
  submission/     Reviewed course deliverables, including model, logs, report, and slides
```

## Collaboration and submission

- Write shared project documentation, reports, and presentation slides in English.
- **Submitting to the instructor is not the same as pushing to GitHub.** Share code, documentation, dependency lists, example configurations, and `configs/experiments/*.yaml` through Git. Keep personal paths, credentials, and private participant information out of those files. Do not bypass the allowlist with `git add -f`.
- Keep the original course brief in `_local/private/Proj.pdf`. Data, chats, agent notes, logs, weights, and the final submission package stay under `_local/`. Submit only the required deliverables through the course channel, not the entire workspace.
- Git does not create `_local/` on clone. In Bash or Zsh, run `mkdir -p _local/{chats,agents,notes,private,data,outputs,submission}` from the repository root to create it.
- Ignore rules do not encrypt files or protect files already tracked. Inspect `git diff --cached` before committing.
