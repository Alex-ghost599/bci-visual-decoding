#!/usr/bin/env bash
# Idempotent relaunch of all local background jobs after a container restart.
# Each job takes its own lock and skips finished work.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=${BCI_LOCAL_DATA:-/workspace/data/bci}
mkdir -p "$DATA/logs"
cd "$REPO"
bash scripts/setup_local_env.sh || echo "local env setup failed"
BCI_LOCAL_DATA=$DATA setsid nohup nice -n 10 bash scripts/fetch_things_eeg2_local.sh \
  >> "$DATA/logs/fetch_things_eeg2.log" 2>&1 < /dev/null &
BCI_COMPACT_ROOT=$DATA/things-eeg2-atm/compact RUN_DIR=$DATA/runs/d1-ttt-alignment GPU=${D1_GPU:-1} \
  setsid nohup nice -n 10 bash scripts/run_d1.sh >> "$DATA/logs/d1.log" 2>&1 < /dev/null &
BCI_LOCAL_DATA=$DATA setsid nohup nice -n 10 bash scripts/fetch_things_eeg2_raw.sh \
  >> "$DATA/logs/fetch_things_eeg2_raw.log" 2>&1 < /dev/null &
BCI_LOCAL_DATA=$DATA WORKERS=${PREPROCESS_WORKERS:-3} setsid nohup nice -n 10 bash scripts/run_preprocess_raw.sh \
  >> "$DATA/logs/preprocess_raw.log" 2>&1 < /dev/null &
echo "launched fetches, D1 and raw preprocessing (logs in $DATA/logs)"
