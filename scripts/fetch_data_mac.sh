#!/usr/bin/env bash
# Download the THINGS-EEG2 ATM release through a workstation and copy each file
# to the shared AFS workspace. Run this outside the ACP container: ACP has no
# direct egress, and the CCI application has a finite lifetime.
#
# Required:
#   AFS_BCI_ROOT=/data/afs/<account>/bci
# Optional:
#   LOCAL_BCI_DATA=$HOME/bci-data
#   SSH_HOST=htroot
#   DOWNLOAD_IFACE=en1   bind curl to a specific interface if one route is slow
#
# The script keeps one file locally, verifies its exact byte count, copies it to
# AFS, verifies the remote byte count, and only then removes the local copy.
set -u

AFS_BCI_ROOT=${AFS_BCI_ROOT:?Set AFS_BCI_ROOT to the project directory on AFS}
LOCAL_BCI_DATA=${LOCAL_BCI_DATA:-$HOME/bci-data}
SSH_HOST=${SSH_HOST:-htroot}
DOWNLOAD_IFACE=${DOWNLOAD_IFACE:-}
REPO=2Levi/eeg2img-THINGS_EEG2
URL_BASE="https://huggingface.co/datasets/$REPO/resolve/main"
REMOTE_DATA="$AFS_BCI_ROOT/data/things-eeg2"
LOCAL_DATA="$LOCAL_BCI_DATA/things-eeg2"
LOG="$LOCAL_BCI_DATA/fetch.log"

mkdir -p "$LOCAL_DATA" "$LOCAL_BCI_DATA"
exec >>"$LOG" 2>&1
echo "=== start $(date -u +%FT%TZ) ==="

fetch() {
  local rel=$1 expected=$2
  local local_file="$LOCAL_DATA/$rel"
  local remote_file="$REMOTE_DATA/$rel"
  local dir
  dir=$(dirname "$local_file")
  mkdir -p "$dir"
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$SSH_HOST" \
    "mkdir -p '$(dirname "$remote_file")'"

  if ssh -o BatchMode=yes -o ConnectTimeout=15 "$SSH_HOST" \
      "test -f '$remote_file' && test \"\$(stat -c%s '$remote_file')\" = '$expected'"; then
    echo "SKIP $rel (already on AFS, $expected bytes)"
    return 0
  fi

  local attempt actual
  if [ -f "$local_file" ] && [ "$(stat -f%z "$local_file")" = "$expected" ]; then
    echo "LOCAL COMPLETE $rel"
  else
    for attempt in $(seq 1 30); do
      echo "FETCH $rel attempt=$attempt $(date -u +%FT%TZ)"
      curl_iface=""
    if [ -n "$DOWNLOAD_IFACE" ]; then
      curl_iface="--interface $DOWNLOAD_IFACE"
    fi
    curl -fL --retry 10 --retry-all-errors --retry-delay 5 \
        --connect-timeout 20 --speed-time 180 --speed-limit 1024 \
        $curl_iface -C - -o "$local_file" "$URL_BASE/$rel?download=true" || {
        echo "CURL FAILED $rel rc=$?"
        sleep 10
        continue
      }
      actual=$(stat -f%z "$local_file")
      if [ "$actual" = "$expected" ]; then
        break
      fi
      echo "LOCAL SIZE MISMATCH $rel expected=$expected actual=$actual"
      sleep 10
    done
  fi

  actual=$(stat -f%z "$local_file" 2>/dev/null || echo 0)
  if [ "$actual" != "$expected" ]; then
    echo "GAVE UP DOWNLOAD $rel expected=$expected actual=$actual"
    return 1
  fi

  for attempt in $(seq 1 20); do
    echo "SYNC $rel attempt=$attempt $(date -u +%FT%TZ)"
    if rsync -rlt --partial --inplace --no-owner --no-group --no-perms --omit-dir-times \
        "$local_file" "$SSH_HOST:$remote_file"; then
      local remote_actual
      remote_actual=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$SSH_HOST" \
        "stat -c%s '$remote_file'" 2>/dev/null || echo 0)
      if [ "$remote_actual" = "$expected" ]; then
        echo "OK $rel $expected bytes"
        rm -f "$local_file"
        return 0
      fi
      echo "REMOTE SIZE MISMATCH $rel expected=$expected actual=$remote_actual"
    else
      echo "RSYNC FAILED $rel rc=$?"
    fi
    sleep 10
  done
  echo "GAVE UP SYNC $rel"
  return 1
}

# Small metadata and feature files first.
fetch images_set.tar.gz 778059007
fetch ViT-H-14_features_train.pt 74523815
fetch ViT-H-14_features_test.pt 1639587
fetch SHA256SUMS 2849

# Advanced mode for parallel workers: fetch only the listed subjects.
if [ -n "${FETCH_SUBJECTS:-}" ]; then
  for sub in $FETCH_SUBJECTS; do
    fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_test.npy" 2016003002
    fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_training.npy" 8336163007
  done
  echo "=== done $(date -u +%FT%TZ) ==="
  exit 0
fi

# Start with one complete subject so the pipeline can be validated.
fetch Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy 8336163007
fetch Preprocessed_data_250Hz/sub-01/preprocessed_eeg_test.npy 2016003002

# Then collect all test files; these are needed for every subject's final score.
for sub in 02 03 04 05 06 07 08 09 10; do
  fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_test.npy" 2016003002
done

# Finally the remaining training files.
for sub in 02 03 04 05 06 07 08 09 10; do
  fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_training.npy" 8336163007
done

echo "=== done $(date -u +%FT%TZ) ==="
