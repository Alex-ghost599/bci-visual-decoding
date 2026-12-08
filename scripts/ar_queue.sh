#!/usr/bin/env bash
# Autoresearch queue: runs lines of $Q ("<checkout dir> <tag> [harness args...]") with at most
# $PER_GPU jobs per GPU in $GPUS. Idempotent (ar_run.sh skips finished tags); one instance via flock.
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
    grep -q Traceback "$OUT/$tag.log" 2>/dev/null && continue
    # evaluation-only jobs wait for the model they load
    if [[ " $args " =~ \ --load-model\ ([^ ]+) ]] && [ ! -f "${BASH_REMATCH[1]}" ]; then continue; fi
    for g in $GPUS; do
      n=0
      for f in "$OUT"/.running/*; do
        [ -f "$f" ] || continue
        read -r pid gg < "$f"
        if kill -0 "$pid" 2>/dev/null; then [ "$gg" = "$g" ] && n=$((n + 1)); else rm -f "$f"; fi
      done
      if [ "$n" -lt "$PER_GPU" ]; then
        AR_ARGS="$args" setsid bash "$REPO/scripts/ar_run.sh" "$dir" "$g" "$tag" < /dev/null > /dev/null 2>&1 9>&- &
        echo "$! $g" > "$OUT/.running/$tag"
        echo "$(date -u +%FT%TZ) started $tag on gpu $g"
        break
      fi
    done
  done < "$Q"
  sleep 30
done
