#!/bin/bash
# Offline posterior-adaptation study on STACK-k (scripts/posterior_adapt.py): waits for the 10 held-out users'
# embedding dumps (queue jobs loso-STACKkD-sub-XX), then runs. Idempotent and resumable per user; called from
# relaunch_local.sh.
exec 9>/workspace/data/bci/autoresearch/.posterior.lock
flock -n 9 || exit 0
cd "$(dirname "$0")/.."
E=/workspace/data/bci/emb/STACKk
OUT=/workspace/data/bci/autoresearch/posterior_STACKk.json
python3 -c "import json,sys; d=json.load(open('$OUT')); sys.exit(0 if sum('cells' in v for v in d['users'].values()) >= 10 else 1)" 2>/dev/null && exit 0
until [ "$(ls $E/sub-??.npz 2>/dev/null | wc -l)" -ge 10 ]; do sleep 300; done
TORCH_THREADS=${TORCH_THREADS:-4} nice -n 10 python3 -W ignore scripts/posterior_adapt.py --emb $E --out $OUT
