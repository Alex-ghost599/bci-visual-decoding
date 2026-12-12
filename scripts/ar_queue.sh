#!/usr/bin/env bash
# Autoresearch queue: runs lines of $Q ("<checkout dir> <tag> [harness args...]") with at most
# $PER_GPU jobs per GPU in $GPUS, and at most one heavy job per GPU (--dataset alljoined or --extra-root:
# 30-45 GB each, two of them do not fit on one 80 GB card). Idempotent (ar_run.sh skips finished tags); one instance via flock.
set -uo pipefail
OUT=/workspace/data/bci/autoresearch
Q=${Q:-$OUT/queue.txt}
GPUS=${GPUS:-"0 1"}
PER_GPU=${PER_GPU:-2}
REPO=$(cd "$(dirname "$0")/.." && pwd)
exec 9>"$OUT/.queue2.lock"  # children close fd 9 (9>&-) so the lock dies with the queue
flock -n 9 || { echo "queue already running"; exit 0; }
mkdir -p "$OUT/.running"
while true; do
  touch "$Q"
  while read -r dir tag args; do
    [ -z "${tag:-}" ] && continue
    [ -f "$OUT/$tag.json" ] && continue
    [ -f "$OUT/.running/$tag" ] && kill -0 "$(cut -d' ' -f1 "$OUT/.running/$tag")" 2>/dev/null && continue
    # crashed (Traceback) or rejected its arguments (argparse "usage:"): skip until the log is moved away
    # (only the latest attempt counts: ar_run.sh starts each attempt with a "<time> <tag> <commit> gpu=<g>" line)
    if [ -f "$OUT/$tag.log" ]; then
      start=$(grep -n " $tag [0-9a-f]* gpu=" "$OUT/$tag.log" | tail -1 | cut -d: -f1)
      tail -n +"${start:-1}" "$OUT/$tag.log" | grep -qE "Traceback|^usage: " && continue
    fi
    # evaluation-only jobs wait for the model they load
    if [[ " $args " =~ \ --load-model\ ([^ ]+) ]] && [ ! -f "${BASH_REMATCH[1]}" ]; then continue; fi
    heavy=0; [[ " $args " =~ \ --(dataset\ alljoined|extra-root)\  ]] && heavy=1
    for g in $GPUS; do
      n=0; nh=0
      for f in "$OUT"/.running/*; do
        [ -f "$f" ] || continue
        read -r pid gg hh < "$f"
        if kill -0 "$pid" 2>/dev/null; then
          [ "$gg" = "$g" ] && { n=$((n + 1)); [ "${hh:-0}" = 1 ] && nh=$((nh + 1)); }
        else rm -f "$f"; fi
      done
      # other tenants share these GPUs: start only if the GPU has room for a job's peak (MIN_FREE_MIB)
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null || echo 0)
      [ "${free:-0}" -ge "${MIN_FREE_MIB:-36000}" ] || continue
      if [ "$n" -lt "$PER_GPU" ] && [ $((heavy * nh)) -eq 0 ]; then
        AR_ARGS="$args" setsid bash "$REPO/scripts/ar_run.sh" "$dir" "$g" "$tag" < /dev/null > /dev/null 2>&1 9>&- &
        echo "$! $g $heavy" > "$OUT/.running/$tag"
        echo "$(date -u +%FT%TZ) started $tag on gpu $g"
        sleep 90 9>&-  # let it allocate before the next free-memory check
        break
      fi
    done
  done < "$Q"
  sleep 30 9>&-
done
