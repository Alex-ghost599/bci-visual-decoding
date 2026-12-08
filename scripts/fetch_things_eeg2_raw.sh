#!/usr/bin/env bash
# Fetch the raw THINGS-EEG2 recordings.
#
# Recordings: the authors' raw EEG release (OSF crxs4; Figshare+ 18470912),
# mirrored on Hugging Face as gasparyanartur/things-eeg2 (CC-BY 4.0): per
# subject and session, raw_eeg_training.npy and raw_eeg_test.npy, continuous
# 1000 Hz data with a stimulus channel (80 files, about 147 GB). Each file is
# verified against the sha256 of its LFS pointer and only then moved into place.
# The NEMAR S3 copy of the same BDFs ran at about 30 KB/s here, so it is used
# only for metadata.
#
# Metadata: the NEMAR BIDS repository nm000232 (events.tsv with per-trial
# metadata, channels.tsv, per-session CapTrak electrodes.tsv), cloned without
# annexed content.
#
# Idempotent and resumable: verified files are skipped, partial downloads resume,
# and a lock prevents two copies from running.
#
#   BCI_LOCAL_DATA=/workspace/data/bci bash scripts/fetch_things_eeg2_raw.sh
set -euo pipefail

ROOT=${BCI_LOCAL_DATA:?Set BCI_LOCAL_DATA, e.g. /workspace/data/bci}
DEST=$ROOT/things-eeg2-raw
RAWDIR=$DEST/osf-raw
BIDS=$DEST/bids
HF=${HF_BASE:-https://hf-mirror.com}
REPO_ID=gasparyanartur/things-eeg2
GIT_URL=${NEMAR_GIT:-https://github.com/nemarDatasets/nm000232.git}
JOBS=${JOBS:-3}
export HF REPO_ID RAWDIR

mkdir -p "$RAWDIR"
exec 9>"$DEST/.fetch.lock"
flock -n 9 || { echo "raw fetch already running"; exit 0; }

if [ ! -d "$BIDS/.git" ]; then
  rm -rf "$BIDS.tmp"
  git -c http.proxy= -c https.proxy= clone -q --depth 1 "$GIT_URL" "$BIDS.tmp"
  mv "$BIDS.tmp" "$BIDS"
fi

# Manifest: "path size sha256" for every raw-eeg file, from the Hub tree API.
MANIFEST=$DEST/manifest.txt
if [ ! -s "$MANIFEST" ]; then
  curl -fsS --noproxy '*' --retry 5 "$HF/api/datasets/$REPO_ID/tree/main/raw-eeg?recursive=true" |
    python3 -I -c '
import json, sys
for x in json.load(sys.stdin):
    if x["type"] == "file":
        print(x["path"], x["size"], x["lfs"]["oid"])' > "$MANIFEST.tmp"
  mv "$MANIFEST.tmp" "$MANIFEST"
fi

fetch_one() {  # fetch_one PATH SIZE SHA256
  local path=$1 size=$2 sha=$3 dst part
  dst=$RAWDIR/${path#raw-eeg/}
  [ -f "$dst" ] && return 0                       # only verified files are moved here
  part=$dst.part
  mkdir -p "$(dirname "$dst")"
  curl -fL --noproxy '*' --retry 5 --retry-delay 10 -sS -C - -o "$part" "$HF/datasets/$REPO_ID/resolve/main/$path" ||
    { rm -f "$part"; curl -fL --noproxy '*' --retry 5 --retry-delay 10 -sS -o "$part" "$HF/datasets/$REPO_ID/resolve/main/$path"; }
  if [ "$(stat -c %s "$part")" != "$size" ] || [ "$(sha256sum "$part" | awk '{print $1}')" != "$sha" ]; then
    echo "verify failed: $path" >&2; rm -f "$part"; return 1
  fi
  mv -f "$part" "$dst"
  echo "$(date -u +%FT%TZ) ok $path"
}
export -f fetch_one

# Subject by subject, so preprocessing can start on sub-01 early.
sort "$MANIFEST" | xargs -r -P "$JOBS" -L 1 bash -c 'fetch_one "$1" "$2" "$3"' _ || true
total=$(wc -l < "$MANIFEST")
have=$(find "$RAWDIR" -name '*.npy' | wc -l)
echo "$(date -u +%FT%TZ) $have/$total recordings present"
[ "$have" -eq "$total" ] && touch "$DEST/.complete"
[ "$have" -eq "$total" ]
