#!/usr/bin/env bash
# Fetch (resumable) and convert Alljoined-1.6M to the compact layout; converts each user as soon as its
# files are verified, until all 20 are done. Idempotent, single instance; safe to rerun after a restart.
#   setsid nohup bash scripts/prepare_alljoined.sh >> /workspace/data/bci/alljoined/prepare.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
DATA=${BCI_LOCAL_DATA:-/workspace/data/bci}
exec 8>"$DATA/alljoined/.prepare.lock"
flock -n 8 || { echo "prepare already running"; exit 0; }
PY=/workspace/envs/bci-local/bin/python
# done: all 20 users converted (the 107 GB release is deleted after conversion; do not fetch it again)
[ "$(ls "$DATA"/alljoined/compact/sub-*/meta.json 2>/dev/null | wc -l)" -ge 20 ] && { echo "$(date -u +%FT%TZ) all 20 users converted; nothing to do"; exit 0; }
for round in $(seq 1 200); do
  bash scripts/fetch_alljoined.sh 8>&- || true   # exits at once if another fetch holds its lock
  PYTHONPATH=src nice -n 10 $PY -m bci.raw.alljoined --root "$DATA/alljoined/raw" \
    --eeg2-images "$DATA/things-eeg1/eeg2_images_set_listing.txt" --out "$DATA/alljoined/compact" --workers 3 8>&-
  n=$(ls "$DATA"/alljoined/compact/sub-*/meta.json 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) converted $n of 20"
  [ "$n" -ge 20 ] && break
  sleep 600
done
