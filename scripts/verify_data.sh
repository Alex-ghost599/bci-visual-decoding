#!/usr/bin/env bash
# Verify the downloaded THINGS-EEG2 ATM release against its SHA256 manifest.
# Run on the AFS host; hashing the full 103 GB release is I/O bound.
set -euo pipefail

BCI_ROOT=${BCI_ROOT:?Set BCI_ROOT to the project directory on AFS}
DATA_DIR="$BCI_ROOT/data/things-eeg2"

if [ ! -f "$DATA_DIR/SHA256SUMS" ]; then
  echo "Missing $DATA_DIR/SHA256SUMS" >&2
  exit 1
fi

cd "$DATA_DIR"
sha256sum -c SHA256SUMS
