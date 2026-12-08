#!/usr/bin/env bash
# M1 label-free inner-objective diagnostic (LOSO, frozen D1 encoders). Idempotent:
# finished (fold, condition, lr) runs are skipped on rerun.
#
#   BCI_COMPACT_ROOT=/workspace/data/bci/things-eeg2-atm/compact \
#   D1_DIR=/workspace/data/bci/runs/d1-ttt-alignment RUN_DIR=/workspace/data/bci/runs/m1-inner-diag GPU=1 bash scripts/run_m1.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
: "${BCI_COMPACT_ROOT:?}" "${RUN_DIR:?}" "${D1_DIR:?}"
GPU=${GPU:-0}
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.lock"
flock -n 9 || { echo "M1 already running"; exit 0; }
for s in 01 02 03 04 05 06 07 08 09 10; do
  until [ -f "$D1_DIR/fold-sub-$s/stageA_done.json" ]; do sleep 60; done
done
cd "$REPO"
echo "$(date -u +%FT%TZ) start $(git rev-parse --short HEAD)"
PYTHONPATH=src TORCH_THREADS=${TORCH_THREADS:-4} OMP_NUM_THREADS=${TORCH_THREADS:-4} CUDA_VISIBLE_DEVICES=$GPU \
  python3 -W ignore -m bci.adapt.m1_inner_diag --config configs/experiments/m1_inner_diag.json \
  --stage-a-dir "$D1_DIR" --run-dir "$RUN_DIR" ${FOLDS:+--folds "$FOLDS"}
echo "$(date -u +%FT%TZ) done"
