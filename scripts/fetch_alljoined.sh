#!/usr/bin/env bash
# Fetch Alljoined-1.6M (CC-BY-NC-SA 4.0; 20 users, 32-channel Emotiv, THINGS-EEG2 images): the
# preprocessed EEG, per-user stimulus order, metadata and the stimulus zip (to verify the image
# mapping), ~107 GB. Via hf-mirror.com (direct, no VPN, no token), at most 3 parallel downloads,
# resumable, verified against each file's LFS sha256. Idempotent, single instance.
#   BCI_LOCAL_DATA=/workspace/data/bci bash scripts/fetch_alljoined.sh
set -euo pipefail
DATA=${BCI_LOCAL_DATA:-/workspace/data/bci}
DEST=$DATA/alljoined/raw
MIRROR=${HF_MIRROR:-https://hf-mirror.com}
REPO=datasets/Alljoined/Alljoined-1.6M
mkdir -p "$DEST"
exec 9>"$DEST/.fetch.lock"
flock -n 9 || { echo "fetch already running"; exit 0; }
MAN=$DEST/manifest.tsv
if [ ! -s "$MAN" ]; then
  tmp=$MAN.tmp
  MIRROR=$MIRROR REPO=$REPO python3 -I - > "$tmp" <<'PY'
import json, os, subprocess, sys, time
base = f"{os.environ['MIRROR']}/api/{os.environ['REPO']}/tree/main"
for p in ["", "preprocessed_eeg"] + [f"preprocessed_eeg/sub-{i:02d}" for i in range(1, 21)]:
    for attempt in range(8):  # the mirror occasionally answers a burst with a non-JSON page
        out = subprocess.run(["curl", "-sf", "--noproxy", "*", "-m", "120", base + (f"/{p}" if p else "")],
                             capture_output=True, text=True).stdout
        try:
            entries = json.loads(out); break
        except json.JSONDecodeError:
            time.sleep(15 * (attempt + 1))
    else:
        sys.exit(f"listing failed: {p or '/'}")
    for e in entries:
        if e["type"] == "file" and not e["path"].endswith((".mp4", ".xlsx", ".gitattributes")):
            print(f"{e['path']}\t{e['size']}\t{(e.get('lfs') or {}).get('oid', '-')}")
    time.sleep(2)
PY
  mv "$tmp" "$MAN"
fi
echo "$(date -u +%FT%TZ) manifest: $(wc -l < "$MAN") files, $(awk -F'\t' '{s+=$2} END {printf "%.1f GB", s/1e9}' "$MAN")"
fetch_one() {
  path=$1 size=$2 sha=$3
  out=$DEST/$path
  [ -f "$out" ] && return 0  # only verified files are renamed into place
  mkdir -p "$(dirname "$out")"
  for attempt in 1 2 3 4 5; do
    curl -sfL --noproxy '*' -m 7200 -C - -o "$out.part" "$MIRROR/$REPO/resolve/main/$path" || true
    if [ -f "$out.part" ] && [ "$(stat -c %s "$out.part")" = "$size" ]; then
      if [ "$sha" = "-" ] || [ "$(sha256sum "$out.part" | cut -d' ' -f1)" = "$sha" ]; then mv "$out.part" "$out"; return 0; fi
      echo "sha mismatch $path" >&2; rm -f "$out.part"
    elif [ -f "$out.part" ] && [ "$(stat -c %s "$out.part")" -gt "$size" ]; then rm -f "$out.part"; fi
    sleep 10
  done
  echo "FAILED $path" >&2
}
export -f fetch_one; export DEST MIRROR REPO
# small files first, then the large arrays
sort -t$'\t' -k2,2n "$MAN" | awk -F'\t' '{print $1" "$2" "$3}' | xargs -P 3 -n 3 nice -n 10 bash -c 'fetch_one "$0" "$1" "$2"'
echo "$(date -u +%FT%TZ) done: $(find "$DEST" -type f ! -name '*.part' ! -name 'manifest.tsv' ! -name '.fetch.lock' | wc -l) of $(wc -l < "$MAN") files"
