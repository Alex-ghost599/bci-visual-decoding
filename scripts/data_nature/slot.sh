#!/usr/bin/env bash
# Run a command in one of N_SLOTS global CPU slots (default 3), single-threaded and niced.
# Every data_nature analysis goes through this wrapper, so parallel analyses never use more than N_SLOTS CPUs together.
# Usage: bash scripts/data_nature/slot.sh python scripts/data_nature/foo.py ...
N_SLOTS=${N_SLOTS:-3}
LOCKDIR=/workspace/data/bci/data_nature/locks
mkdir -p "$LOCKDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=/workspace/projects/bci-visual-decoding/src:/workspace/projects/bci-visual-decoding/scripts/data_nature${PYTHONPATH:+:$PYTHONPATH}
while true; do
  for i in $(seq 0 $((N_SLOTS - 1))); do
    exec 9>"$LOCKDIR/slot$i"
    if flock -n 9; then
      nice -n 10 "$@"
      exit $?
    fi
    exec 9>&-
  done
  sleep 5
done
