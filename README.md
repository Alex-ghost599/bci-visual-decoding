<img src="assets/icon.svg" width="64" height="64" alt="">

# BCI Visual Decoding

This repository studies **EEG-to-image retrieval** on THINGS-EEG2. Given EEG
recorded while a participant viewed an image, the task is to rank a fixed
200-image gallery and report Top-1 and Top-5 accuracy.

The code includes the ATM-S baseline, controlled training and inference
ablations, a shared-split multi-subject training recipe, offline visual-teacher
feature extraction, and a validation-only candidate-score fusion utility.

## Results

All numbers are 200-way official-test retrieval, averaged over the ten subjects.
Inductive and transductive columns are kept separate: the transductive column
uses the test batch at inference and is an offline upper bound, not the
primary inductive result.

| Model | Test Raw | Test Inductive Calibrated | Test Transductive |
| --- | ---: | ---: | ---: |
| B0: ATM-S baseline | 25.15 / 56.50 | 37.25 / 69.75 | 47.20 / 75.30 |
| T2e2: improved contrastive recipe | 38.60 / 71.65 | 47.80 / 79.55 | 58.95 / 85.10 |
| J1: shared-split joint training | 42.50 / 74.85 | 50.80 / 82.40 | 63.50 / 87.30 |
| **D: CLIP ViT-H-14 block -4 teacher** | **48.95 / 81.85** | **60.70 / 89.00** | **75.30 / 94.10** |

Teacher D is the selected model. On a second shared concept split
(`seed=20261207`) it reaches **47.45 / 82.35 raw** and **61.25 / 88.50
inductive-calibrated**, confirming that the calibrated gain is stable across
the two splits.

Other full ten-subject visual-teacher routes:

| Route | Test Raw |
| --- | ---: |
| Official CLIP ViT-H-14 | 42.50 / 74.85 |
| DINOv2 ViT-B/14 | 31.15 / 60.15 |
| Clear+blur CLIP | 39.80 / 74.05 |
| CLIP block -4 | **48.95 / 81.85** |

Calibration uses only the shared 200 held-out concepts. Pairing-shuffle
controls for Teacher D are 0.60 / 2.35 (inductive) and 0.60 / 2.30
(transductive) on the first split, and 0.60 / 2.05 and 0.65 / 2.25 on the
second split.

A candidate-score fusion utility is included for reproducible ablations, but
fusion is not part of the selected result: its calibrated score does not beat
the single Teacher D model.

## Data and environment

The project uses the public THINGS-EEG2 ATM release. Download and verify it
with a remote host that can hold the approximately 100 GB release:

```bash
export BCI_ROOT="$HOME/bci"
export REMOTE_ROOT="/path/to/project/on/data-host"
export SSH_HOST=my-remote-host       # SSH destination for the data host
bash scripts/fetch_data.sh
```

`fetch_data.sh` copies one file at a time, verifies byte counts locally and on
the remote host, and keeps the download resumable. `scripts/verify_data.sh`
checks the release against its `SHA256SUMS`.

Create the Python environment on the machine that will train:

```bash
export BCI_ROOT="$HOME/bci"
bash scripts/setup_env.sh
```

Requirements are listed in `requirements.txt`. The training scripts use
`BCI_PYTHON` to select the interpreter; `ALLOW_CPU=1` enables a small CPU smoke
test.

## Reproduce the baseline

```bash
export BCI_ROOT="$HOME/bci"
export BCI_PYTHON="$BCI_ROOT/envs/atm/bin/python"
export SUBJECTS=sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08,sub-09,sub-10
export RUN_ID=baseline
bash scripts/run_baseline.sh
```

The launcher writes `manifest.txt`, `summary.csv`, `summary.md`, and
`summary.json` under `$BCI_ROOT/runs/$RUN_ID/`, with per-subject checkpoints,
metrics, and per-image ranks. `scripts/run_channel_sweep.sh` and
`scripts/run_time_sweep.sh` run the predefined ablations serially.

## Repository layout

```text
assets/          Project icon
configs/         Reproducible experiment configurations
docs/            Concise results and protocol notes
scripts/         Data preparation, environment, and training entry points
src/bci/         Data, models, training, calibration, fusion, and analysis code
tests/           Unit tests with synthetic fixtures only
```

## Protocol notes

- Whole concepts are held out for validation; all repetitions and image
  variants of a concept stay in one split.
- The shared-split joint recipe uses one global concept split for all subjects;
  no subject-specific validation concept is introduced.
- Epoch selection uses the 10-fold exact-image validation protocol. The test
  set is evaluated once after selection.
- Inductive calibration never reads other test queries. The transductive
  column is reported separately.
- No participant data, model weights, or run logs are stored in this
  repository.

See [docs/RESULTS.md](docs/RESULTS.md) for the compact results table and
reproduction notes.
