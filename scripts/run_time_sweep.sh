#!/usr/bin/env bash
# Run the predefined time-window masking ablations serially in one batch job.
set -u

BCI_ROOT=${BCI_ROOT:?Set BCI_ROOT}
REPO_DIR=${REPO_DIR:-$BCI_ROOT/repo}
RUNS_DIR=${RUNS_DIR:-$BCI_ROOT/runs}
STAMP=${STAMP:-20261206}
SUBJECTS=${SUBJECTS:-sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08,sub-09,sub-10}
NUM_GPUS=${NUM_GPUS:-1}

for name in early mid late; do
  run_id="exp-time-${name}-${STAMP}"
  if [ -f "$RUNS_DIR/$run_id/summary.md" ]; then
    echo "skip $run_id (summary exists)"
    continue
  fi
  echo "start $run_id"
  CONFIG="$REPO_DIR/configs/experiments/time_${name}.json" \
  RUN_ID="$run_id" \
  SUBJECTS="$SUBJECTS" \
  NUM_GPUS="$NUM_GPUS" \
  bash "$REPO_DIR/scripts/run_baseline.sh" || exit $?
done
