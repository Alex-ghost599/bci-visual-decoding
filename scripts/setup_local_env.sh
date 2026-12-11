#!/usr/bin/env bash
# Persistent local environment for this box: a venv on /workspace that reuses the
# container's NGC torch/numpy/scipy (--system-site-packages) and adds MNE and
# MNE-BIDS. mne 1.12.1 is the newest release that supports the container's
# numpy 1.26. The installed numpy, scipy and torch are pinned through a
# constraints file, so pip fails instead of replacing them. Idempotent; safe to
# call from the relaunch script after every container restart.
#
#   bash scripts/setup_local_env.sh        # then use $BCI_VENV/bin/python
set -euo pipefail
VENV=${BCI_VENV:-/workspace/envs/bci-local}
PY=/usr/bin/python3

# container restarts wipe ~/.gitconfig: re-trust the repo and its autoresearch worktrees (before any early exit)
for d in "$(cd "$(dirname "$0")/.." && pwd)" /workspace/projects/bci-wt/*; do
  [ -d "$d" ] && { git config --global --get-all safe.directory | grep -qx "$d" || git config --global --add safe.directory "$d"; }
done

if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c 'import sys' 2>/dev/null; then
  rm -rf "$VENV"
  "$PY" -m venv --system-site-packages "$VENV"
fi

if "$VENV/bin/python" -c 'import mne, mne_bids' 2>/dev/null; then
  echo "env ok: $("$VENV/bin/python" -c 'import mne, mne_bids; print("mne", mne.__version__, "mne-bids", mne_bids.__version__)')"
  exit 0
fi

CONSTRAINTS=$VENV/constraints.txt
"$PY" - > "$CONSTRAINTS" <<'EOF'
import importlib.metadata as md
for name in ("numpy", "scipy", "torch"):
    print(f"{name}=={md.version(name)}")
EOF
PIP_CACHE_DIR=$VENV/.pip-cache "$VENV/bin/python" -m pip install --no-input -q \
  -c "$CONSTRAINTS" "mne==1.12.1" "mne-bids==0.20.0"
"$VENV/bin/python" -c 'import mne, mne_bids, numpy, torch; print("env ready: mne", mne.__version__, "mne-bids", mne_bids.__version__, "numpy", numpy.__version__, "torch", torch.__version__)'
