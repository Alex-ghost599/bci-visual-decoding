#!/usr/bin/env bash
# Fetch THINGS-EEG1 (OpenNeuro ds003825, CC0; Grootswagers et al. 2022): metadata, per-subject
# events, and the preprocessed continuous EEGLAB derivatives (~12 GB). Direct S3 (no VPN), at most
# 3 parallel downloads, resumable, size-verified against the S3 listing. Idempotent, single instance.
#   BCI_LOCAL_DATA=/workspace/data/bci bash scripts/fetch_things_eeg1.sh
set -euo pipefail
DATA=${BCI_LOCAL_DATA:-/workspace/data/bci}
DEST=$DATA/things-eeg1/ds003825
S3=https://s3.amazonaws.com/openneuro.org
mkdir -p "$DEST"
exec 9>"$DEST/.fetch.lock"
flock -n 9 || { echo "fetch already running"; exit 0; }
MAN=$DEST/manifest.tsv
if [ ! -s "$MAN" ]; then
  tmp=$MAN.tmp; : > "$tmp"; token=""
  while :; do
    url="$S3?list-type=2&prefix=ds003825/&max-keys=1000${token:+&continuation-token=$token}"
    page=$(curl -sf --noproxy '*' -m 120 "$url")
    echo "$page" | python3 -c "
import re, sys
t = sys.stdin.read()
for k, s in re.findall(r'<Key>([^<]+)</Key><LastModified>[^<]+</LastModified><ETag>[^<]+</ETag><Size>(\d+)', t):
    if k.endswith(('.json', '.tsv', '.csv', 'README', 'CHANGES')) or '/derivatives/eeglab/' in k:
        print(k + '\t' + s)" >> "$tmp"
    token=$(echo "$page" | python3 -c "import re,sys,urllib.parse; m=re.search(r'<NextContinuationToken>([^<]+)<', sys.stdin.read()); print(urllib.parse.quote(m.group(1)) if m else '')")
    [ -z "$token" ] && break
  done
  mv "$tmp" "$MAN"
fi
echo "$(date -u +%FT%TZ) manifest: $(wc -l < "$MAN") files, $(awk -F'\t' '{s+=$2} END {printf "%.1f GB", s/1e9}' "$MAN")"
fetch_one() {
  key=$1 size=$2
  out=$DEST/${key#ds003825/}
  [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ] && return 0
  mkdir -p "$(dirname "$out")"
  for attempt in 1 2 3; do
    curl -sf --noproxy '*' -m 3600 -C - -o "$out.part" "$S3/$key" || curl -sf --noproxy '*' -m 3600 -o "$out.part" "$S3/$key" || true
    if [ -f "$out.part" ] && [ "$(stat -c %s "$out.part")" = "$size" ]; then mv "$out.part" "$out"; return 0; fi
    rm -f "$out.part"; sleep 5
  done
  echo "FAILED $key" >&2
}
export -f fetch_one; export DEST S3
awk -F'\t' '{print $1" "$2}' "$MAN" | xargs -P 3 -n 2 bash -c 'fetch_one "$0" "$1"'
echo "$(date -u +%FT%TZ) done: $(find "$DEST" -type f ! -name '*.part' | wc -l) files"
