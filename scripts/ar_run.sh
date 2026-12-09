#!/usr/bin/env bash
# Run the autoresearch benchmark from a checkout (a worktree per candidate) on one GPU.
#   bash scripts/ar_run.sh <checkout dir> <gpu> <tag>
# Extra harness flags via AR_ARGS (e.g. --load-model for eval-only candidates).
# A tag ending in -rep<N> trains with seed offset N (replicate of the same commit).
# Writes /workspace/data/bci/autoresearch/<tag>.{json,log}; skips if the json exists.
set -euo pipefail
DIR=$1 GPU=$2 TAG=$3
OUT=/workspace/data/bci/autoresearch
mkdir -p "$OUT"
[ -f "$OUT/$TAG.json" ] && { echo "$TAG done"; exit 0; }
cd "$DIR"
SCRIPT=scripts/benchmark.py
case "$TAG" in loso-*) SCRIPT=scripts/loso_confirm.py ;; esac  # LOSO confirmation jobs
case "$TAG" in *-rep[0-9]*) export AR_TRAIN_SEED_OFFSET=${TAG##*-rep} ;; esac  # replicates: another training seed
echo "$(date -u +%FT%TZ) $TAG $(git rev-parse --short HEAD) gpu=$GPU" >> "$OUT/$TAG.log"
CUDA_VISIBLE_DEVICES=$GPU TORCH_THREADS=3 OMP_NUM_THREADS=3 nice -n 10 \
  python3 -W ignore "$SCRIPT" --out "$OUT/$TAG.json" ${AR_ARGS:-} >> "$OUT/$TAG.log" 2>&1
