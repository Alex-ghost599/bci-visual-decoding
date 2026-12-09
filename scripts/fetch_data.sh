#!/usr/bin/env bash
# Fetch the THINGS-EEG2 ATM release through a local machine and copy it to a
# remote data host. Run this outside a restricted training worker.
#
# Required:
#   REMOTE_ROOT=/path/to/project/on/remote/host
#   SSH_HOST=user@host
# Optional:
#   LOCAL_DATA=$HOME/bci-data
#   DOWNLOAD_IFACE=en1
#   FETCH_SUBJECTS="01 02"
#
# Files are downloaded one at a time, size-checked locally and remotely, and
# retained locally on failure so the transfer can resume.
set -u

REMOTE_ROOT=${REMOTE_ROOT:?Set REMOTE_ROOT to the project directory on the remote host}
SSH_HOST=${SSH_HOST:?Set SSH_HOST to the remote SSH destination}
LOCAL_DATA=${LOCAL_DATA:-$HOME/bci-data}
DOWNLOAD_IFACE=${DOWNLOAD_IFACE:-}
REPO=2Levi/eeg2img-THINGS_EEG2
URL_BASE="https://huggingface.co/datasets/$REPO/resolve/main"
REMOTE_DATA="$REMOTE_ROOT/data/things-eeg2"
LOCAL_TARGET="$LOCAL_DATA/things-eeg2"
LOG="$LOCAL_DATA/fetch.log"

mkdir -p "$LOCAL_TARGET" "$LOCAL_DATA"
exec >>"$LOG" 2>&1
echo "=== start $(date -u +%FT%TZ) ==="

file_size() {
  if stat -c%s "$1" >/dev/null 2>&1; then
    stat -c%s "$1"
  else
    stat -f%z "$1"
  fi
}

fetch() {
  local rel=$1 expected=$2
  local local_file="$LOCAL_TARGET/$rel"
  local remote_file="$REMOTE_DATA/$rel"
  local actual curl_iface
  mkdir -p "$(dirname "$local_file")"
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$SSH_HOST" \
    "mkdir -p '$(dirname "$remote_file")'"

  if ssh -o BatchMode=yes -o ConnectTimeout=15 "$SSH_HOST" \
      "test -f '$remote_file' && test \"\$(stat -c%s '$remote_file')\" = '$expected'"; then
    echo "SKIP $rel ($expected bytes already present)"
    return 0
  fi

  if [ ! -f "$local_file" ] || [ "$(file_size "$local_file")" != "$expected" ]; then
    for attempt in $(seq 1 30); do
      echo "FETCH $rel attempt=$attempt $(date -u +%FT%TZ)"
      curl_iface=""
      if [ -n "$DOWNLOAD_IFACE" ]; then
        curl_iface="--interface $DOWNLOAD_IFACE"
      fi
      curl -fL --retry 10 --retry-all-errors --retry-delay 5 \
        --connect-timeout 20 --speed-time 180 --speed-limit 1024 \
        $curl_iface -C - -o "$local_file" "$URL_BASE/$rel?download=true" || {
        echo "CURL FAILED $rel"
        sleep 10
        continue
      }
      actual=$(file_size "$local_file" 2>/dev/null || echo 0)
      if [ "$actual" = "$expected" ]; then
        break
      fi
      echo "LOCAL SIZE MISMATCH $rel expected=$expected actual=$actual"
      sleep 10
    done
  fi

  actual=$(file_size "$local_file" 2>/dev/null || echo 0)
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
      echo "RSYNC FAILED $rel"
    fi
    sleep 10
  done
  echo "GAVE UP SYNC $rel"
  return 1
}

fetch images_set.tar.gz 778059007
fetch ViT-H-14_features_train.pt 74523815
fetch ViT-H-14_features_test.pt 1639587
fetch SHA256SUMS 2849

if [ -n "${FETCH_SUBJECTS:-}" ]; then
  for sub in $FETCH_SUBJECTS; do
    fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_test.npy" 2016003002
    fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_training.npy" 8336163007
  done
  echo "=== done $(date -u +%FT%TZ) ==="
  exit 0
fi

fetch Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy 8336163007
fetch Preprocessed_data_250Hz/sub-01/preprocessed_eeg_test.npy 2016003002
for sub in 02 03 04 05 06 07 08 09 10; do
  fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_test.npy" 2016003002
done
for sub in 02 03 04 05 06 07 08 09 10; do
  fetch "Preprocessed_data_250Hz/sub-$sub/preprocessed_eeg_training.npy" 8336163007
done

echo "=== done $(date -u +%FT%TZ) ==="
