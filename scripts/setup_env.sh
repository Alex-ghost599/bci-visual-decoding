#!/usr/bin/env bash
# Create the portable ACP training environment under BCI_ROOT.
# Run this on a machine that can reach the package index (for example the CCI
# application), not inside an ACP worker: ACP has no direct egress.
set -euo pipefail

BCI_ROOT=${BCI_ROOT:?Set BCI_ROOT to the project directory on AFS}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$BCI_ROOT/envs/uv-cache}
PYTHON_INSTALL_DIR=${PYTHON_INSTALL_DIR:-$BCI_ROOT/uv-python}
ENV_DIR=${ENV_DIR:-$BCI_ROOT/envs/atm}
INDEX_URL=${INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required; install it on the CCI host first" >&2
  exit 1
fi

if [ -z "$(find "$PYTHON_INSTALL_DIR" -maxdepth 3 -name 'python3.10' -print -quit 2>/dev/null)" ]; then
  uv python install 3.10 --install-dir "$PYTHON_INSTALL_DIR"
fi

PYTHON_BIN=$(find "$PYTHON_INSTALL_DIR" -maxdepth 3 -name 'python3.10' -print -quit)
if [ -z "$PYTHON_BIN" ]; then
  echo "Could not locate the managed Python under $PYTHON_INSTALL_DIR" >&2
  exit 1
fi

if [ ! -x "$ENV_DIR/bin/python" ]; then
  uv venv "$ENV_DIR" --python "$PYTHON_BIN"
fi

if ! "$ENV_DIR/bin/python" -c 'import torch' >/dev/null 2>&1; then
  uv pip install --python "$ENV_DIR/bin/python" --index-url "$INDEX_URL" \
    'torch==2.5.0' 'numpy<2'
fi

"$ENV_DIR/bin/python" - <<'PY'
import sys
import numpy
import torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
print("numpy", numpy.__version__)
PY
