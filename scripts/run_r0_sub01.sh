#!/usr/bin/env bash
# R0 realism check on sub-01: train the T2e2 recipe (bci.train, unchanged) on four
# versions of the same recordings and evaluate Top-1/Top-5 against the number of
# averaged test repetitions (1 = single trial).
#
#   release          the ATM release (offline filters + per-session MVNN, rep order shuffled)
#   offline          our reproduction of that preprocessing from the raw recordings
#   causal           causal filters, global scale only
#   causal_whitened  causal filters + whitening fitted on training trials only
#
# Data roots come from bci.raw.export_release_format under $R/<kind>/things-eeg2.
# Idempotent: bci.train skips finished stages; finished evaluations are skipped.
#
#   KIND=causal GPU=0 bash scripts/run_r0_sub01.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
R=${R0_ROOT:-/workspace/data/bci/realism}
KIND=${KIND:?release|offline|causal|causal_whitened}
GPU=${GPU:-0}
CONFIG=$REPO/configs/experiments/t2_e2_fix_token.json
RUN=$R/runs/r0-$KIND
mkdir -p "$RUN"
exec 9>"$RUN/.lock"
flock -n 9 || { echo "r0-$KIND already running"; exit 0; }
[ -e "$R/$KIND/data" ] || ln -s "$R/$KIND" "$R/$KIND/data"  # evaluator reads $BCI_ROOT/data/<subdir>
cp "$CONFIG" "$RUN/config.json"
{ echo "kind=$KIND"; echo "commit=$(git -C "$REPO" rev-parse --short HEAD)"; echo "subjects=sub-01"; } > "$RUN/manifest.txt"
cd "$REPO"
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2
echo "$(date -u +%FT%TZ) train $KIND"
BCI_DATA_ROOT=$R/$KIND python3 -m bci.train --config "$CONFIG" --subjects sub-01 \
  --run-id "r0-$KIND" --output-root "$R/runs"
if [ ! -f "$RUN/reps/summary.json" ]; then
  echo "$(date -u +%FT%TZ) evaluate $KIND"
  BCI_ROOT=$R/$KIND python3 -m bci.evaluate_repetitions --config configs/experiments/repetition_curve.json \
    --baseline-run "$RUN" --output-dir "$RUN/reps" --subjects sub-01 --repetitions 1,2,4,10,20,40,80 --draws 5
fi
echo "$(date -u +%FT%TZ) done $KIND"
