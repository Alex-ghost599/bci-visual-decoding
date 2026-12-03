<img src="assets/icon.svg" width="64" height="64" alt="">

# BCI Visual Decoding

**Goal:** Given EEG recorded while a participant views a natural image, rank the candidates in a fixed gallery. Report how often the correct candidate ranks first (Top-1) or among the first five (Top-5). Reproduce one main baseline on one dataset, then test one research question in a controlled experiment. A teammate should be able to rerun training and evaluation from the same configuration and verify the reported results against the logs. **Image reconstruction is optional; it does not replace retrieval.**

**Project status:** We have chosen visual decoding. We still need to agree on the dataset, baseline and code revision, retrieval protocol, and research question at the proposal stage.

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
configs/          Shareable examples, e.g. baseline.example.yaml
  experiments/    YAML configurations for reproducing reported runs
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
