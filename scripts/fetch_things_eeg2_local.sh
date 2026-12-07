#!/usr/bin/env bash
# Fetch the ATM THINGS-EEG2 release (2Levi/eeg2img-THINGS_EEG2) one subject at a
# time, verify SHA256SUMS, convert EEG to float16 with a restricted unpickler, and
# delete the float64 originals. Peak disk is about 13 GB; final footprint about
# 26 GB for 10 subjects plus features and images.
#
# Idempotent and resumable: finished subjects are skipped, partial downloads
# resume, and a lock prevents two copies from running.
#
#   BCI_LOCAL_DATA=/workspace/data/bci bash scripts/fetch_things_eeg2_local.sh
set -euo pipefail

ROOT=${BCI_LOCAL_DATA:?Set BCI_LOCAL_DATA, e.g. /workspace/data/bci}
BASE=${HF_BASE:-https://hf-mirror.com}/datasets/2Levi/eeg2img-THINGS_EEG2/resolve/main
SUBJECTS=${SUBJECTS:-sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10}
PY=${PYTHON:-python3}
REPO=$(cd "$(dirname "$0")/.." && pwd)

RAW=$ROOT/things-eeg2-atm/raw
OUT=$ROOT/things-eeg2-atm/compact
mkdir -p "$RAW" "$OUT"
exec 9>"$ROOT/things-eeg2-atm/.fetch.lock"
flock -n 9 || { echo "fetch already running"; exit 0; }

get() {  # get RELPATH -> $RAW/RELPATH, resumable
  local rel=$1 dst=$RAW/$1
  mkdir -p "$(dirname "$dst")"
  # Resume when the server honours ranges; otherwise restart the file.
  curl -fL --noproxy '*' --retry 5 --retry-delay 10 -C - -sS -o "$dst" "$BASE/$rel" ||
    curl -fL --noproxy '*' --retry 5 --retry-delay 10 -sS -o "$dst" "$BASE/$rel"
}

verify() {  # verify RELPATH against SHA256SUMS
  local rel=$1 want got
  want=$(awk -v f="$rel" '{p=$2; sub(/^\*/,"",p); sub(/^\.\//,"",p)} p==f {print $1}' "$RAW/SHA256SUMS")
  [ -n "$want" ] || { echo "no checksum for $rel" >&2; return 1; }
  got=$(sha256sum "$RAW/$rel" | awk '{print $1}')
  [ "$want" = "$got" ] || { echo "checksum mismatch for $rel" >&2; rm -f "$RAW/$rel"; return 1; }
}

have() {  # true if RELPATH exists and matches its checksum (never deletes)
  local rel=$1 want
  [ -f "$RAW/$rel" ] || return 1
  want=$(awk -v f="$rel" '{p=$2; sub(/^\*/,"",p); sub(/^\.\//,"",p)} p==f {print $1}' "$RAW/SHA256SUMS")
  [ -n "$want" ] && [ "$want" = "$(sha256sum "$RAW/$rel" | awk '{print $1}')" ]
}

fetch() { have "$1" || { get "$1" && verify "$1"; }; }

rm -f "$RAW/SHA256SUMS"; get SHA256SUMS
for rel in ViT-H-14_features_train.pt ViT-H-14_features_test.pt images_set.tar.gz; do
  if [ ! -f "$OUT/.$rel.ok" ]; then
    fetch "$rel"
    cp "$RAW/$rel" "$OUT/$rel" && touch "$OUT/.$rel.ok"
  fi
done

for sub in $SUBJECTS; do
  if [ -f "$OUT/$sub/meta.json" ]; then echo "$sub done"; continue; fi
  tr=Preprocessed_data_250Hz/$sub/preprocessed_eeg_training.npy
  te=Preprocessed_data_250Hz/$sub/preprocessed_eeg_test.npy
  echo "$(date -u +%FT%TZ) $sub download"
  fetch "$tr"
  fetch "$te"
  echo "$(date -u +%FT%TZ) $sub convert"
  OMP_NUM_THREADS=2 "$PY" -I "$REPO/src/bci/compact_eeg.py" "$RAW/$tr" "$RAW/$te" "$OUT/$sub"
  rm -f "$RAW/$tr" "$RAW/$te"
done
echo "$(date -u +%FT%TZ) all done"
