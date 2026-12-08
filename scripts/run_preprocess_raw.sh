#!/usr/bin/env bash
# Preprocess raw THINGS-EEG2 (causal and offline variants) with MNE as subjects'
# raw files arrive. Idempotent: finished subjects are skipped, cached per-file
# parts are reused, and a lock prevents two copies from running.
#
#   BCI_LOCAL_DATA=/workspace/data/bci WORKERS=3 bash scripts/run_preprocess_raw.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=${BCI_LOCAL_DATA:?Set BCI_LOCAL_DATA, e.g. /workspace/data/bci}
VENV=${BCI_VENV:-/workspace/envs/bci-local}
OUT=$DATA/things-eeg2-raw/processed
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || { echo "preprocessing already running"; exit 0; }
cd "$REPO"
echo "$(date -u +%FT%TZ) start $(git rev-parse --short HEAD)"
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$VENV/bin/python" -W ignore -m bci.raw.preprocess \
  --raw-root "$DATA/things-eeg2-raw/osf-raw" --bids-root "$DATA/things-eeg2-raw/bids" \
  --out "$OUT" --workers "${WORKERS:-3}" --wait
echo "$(date -u +%FT%TZ) done"
