#!/usr/bin/env bash
# Run the predefined channel-subset ablations serially in one batch job.
# A spot preemption can rerun this script with the same run IDs; completed
# configurations and completed subject stages are skipped.
set -u

BCI_ROOT=${BCI_ROOT:?Set BCI_ROOT}
REPO_DIR=${REPO_DIR:-$BCI_ROOT/repo}
RUNS_DIR=${RUNS_DIR:-$BCI_ROOT/runs}
STAMP=${STAMP:-20261206}
SUBJECTS=${SUBJECTS:-sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08,sub-09,sub-10}
NUM_GPUS=${NUM_GPUS:-1}

for name in posterior24 visual17 occipital8; do
  run_id="exp-channels-${name}-${STAMP}"
  if [ -f "$RUNS_DIR/$run_id/summary.md" ]; then
    echo "skip $run_id (summary exists)"
    continue
  fi
  echo "start $run_id"
  CONFIG="$REPO_DIR/configs/experiments/channels_${name}.json" \
  RUN_ID="$run_id" \
  SUBJECTS="$SUBJECTS" \
  NUM_GPUS="$NUM_GPUS" \
  bash "$REPO_DIR/scripts/run_baseline.sh" || exit $?
done
