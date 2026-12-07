#!/usr/bin/env bash
# D1 masked-EEG TTT alignment diagnostic (LOSO on THINGS-EEG2). Idempotent:
# rerunning resumes stage A from its rolling checkpoint and skips finished folds.
#
#   BCI_COMPACT_ROOT=/workspace/data/bci/things-eeg2-atm/compact \
#   RUN_DIR=/workspace/data/bci/runs/d1-ttt-alignment GPU=1 bash scripts/run_d1.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
: "${BCI_COMPACT_ROOT:?}" "${RUN_DIR:?}"
GPU=${GPU:-0}
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.lock"
flock -n 9 || { echo "D1 already running"; exit 0; }
# Wait until every subject has been converted.
for s in 01 02 03 04 05 06 07 08 09 10; do
  until [ -f "$BCI_COMPACT_ROOT/sub-$s/meta.json" ]; do sleep 60; done
done
cd "$REPO"
echo "$(date -u +%FT%TZ) start $(git rev-parse --short HEAD)"
PYTHONPATH=src TORCH_THREADS=${TORCH_THREADS:-4} OMP_NUM_THREADS=${TORCH_THREADS:-4} CUDA_VISIBLE_DEVICES=$GPU \
  python3 -m bci.adapt.ttt_diagnostic --config configs/experiments/d1_ttt_alignment.json \
  --run-dir "$RUN_DIR" ${FOLDS:+--folds "$FOLDS"}
echo "$(date -u +%FT%TZ) done"
