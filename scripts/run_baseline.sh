#!/usr/bin/env bash
# Run the ATM-S retrieval baseline on one ACP node with multiple GPUs.
#
# Required:
#   BCI_ROOT=/data/afs/<account>/bci
# Optional:
#   BCI_PYTHON=python3
#   NUM_GPUS=4
#   SUBJECTS=sub-01,...,sub-10
#   RUN_ID=baseline-...
#   STAGE=both|select|final
#   MAX_EPOCHS=40
#   FINAL_EPOCHS=<n>   (skips selection and trains for n epochs)
#
# Layout expected under BCI_ROOT:
#   repo/   this checkout
#   data/things-eeg2/...
#   runs/<RUN_ID>/
set -u

BCI_ROOT=${BCI_ROOT:?Set BCI_ROOT to the project directory on AFS}
if ! df -h "$BCI_ROOT" 2>/dev/null | grep -q quarkfs; then
  echo "FATAL: $BCI_ROOT is not on the AFS volume (expected quarkfs_client)" >&2
  exit 11
fi
REPO_DIR=${REPO_DIR:-$BCI_ROOT/repo}
DATA_ROOT=${DATA_ROOT:-$BCI_ROOT/data}
RUNS_DIR=${RUNS_DIR:-$BCI_ROOT/runs}
PYTHON=${BCI_PYTHON:-python3}
CONFIG=${CONFIG:-$REPO_DIR/configs/experiments/atms_baseline.json}
SUBJECTS=${SUBJECTS:-sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08,sub-09,sub-10}
RUN_ID=${RUN_ID:-baseline-$(date -u +%Y%m%dT%H%M%SZ)}
STAGE=${STAGE:-both}
MAX_EPOCHS=${MAX_EPOCHS:-}
FINAL_EPOCHS=${FINAL_EPOCHS:-}

RUN_DIR="$RUNS_DIR/$RUN_ID"
LOG_DIR="$RUN_DIR/logs"
mkdir -p "$LOG_DIR" "$RUN_DIR"
cd "$REPO_DIR" || exit 1

export PYTHONPATH="$REPO_DIR/src"
export BCI_DATA_ROOT="$DATA_ROOT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
if [ "${ALLOW_CPU:-0}" != "1" ]; then
  if ! "$PYTHON" -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
    echo "FATAL: CUDA is not available; set ALLOW_CPU=1 only for a CPU smoke test" >&2
    exit 12
  fi
fi

{
  echo "run_id=$RUN_ID"
  echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname)"
  echo "repo=$REPO_DIR"
  echo "data_root=$DATA_ROOT"
  echo "config=$CONFIG"
  echo "subjects=$SUBJECTS"
  echo "stage=$STAGE"
  echo "git_commit=$(git -c safe.directory="$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status=$(git -c safe.directory="$REPO_DIR" status --porcelain 2>/dev/null | tr '\n' ';')"
  echo "python=$($PYTHON -c 'import sys; print(sys.version.replace(chr(10), " "))' 2>&1)"
  echo "torch=$($PYTHON -c 'import torch; print(torch.__version__)' 2>&1)"
  echo "cuda=$($PYTHON -c 'import torch; print(torch.version.cuda)' 2>&1)"
  echo "gpu_count=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
} > "$RUN_DIR/manifest.txt"
cp "$CONFIG" "$RUN_DIR/config.json"
if [ -f "$DATA_ROOT/things-eeg2/SHA256SUMS" ]; then
  sha256sum "$DATA_ROOT/things-eeg2/SHA256SUMS" > "$RUN_DIR/data_manifest.sha256"
fi

IFS=',' read -r -a SUBJECT_ARRAY <<< "$SUBJECTS"
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
  NUM_GPUS=1
fi

pids=()
for gpu in $(seq 0 $((NUM_GPUS - 1))); do
  list=""
  for ((index = gpu; index < ${#SUBJECT_ARRAY[@]}; index += NUM_GPUS)); do
    if [ -n "$list" ]; then list="$list,"; fi
    list="$list${SUBJECT_ARRAY[$index]}"
  done
  if [ -z "$list" ]; then
    continue
  fi
  extra=()
  if [ -n "$MAX_EPOCHS" ]; then extra+=(--max-epochs "$MAX_EPOCHS"); fi
  if [ -n "$FINAL_EPOCHS" ]; then extra+=(--final-epochs "$FINAL_EPOCHS"); fi
  echo "gpu=$gpu subjects=$list" | tee -a "$RUN_DIR/manifest.txt"
  if [ ${#extra[@]} -gt 0 ]; then
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u -m bci.train \
      --config "$CONFIG" \
      --subjects "$list" \
      --run-id "$RUN_ID" \
      --output-root "$RUNS_DIR" \
      --stage "$STAGE" \
      "${extra[@]}" \
      > "$LOG_DIR/gpu${gpu}.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u -m bci.train \
      --config "$CONFIG" \
      --subjects "$list" \
      --run-id "$RUN_ID" \
      --output-root "$RUNS_DIR" \
      --stage "$STAGE" \
      > "$LOG_DIR/gpu${gpu}.log" 2>&1 &
  fi
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

"$PYTHON" -m bci.aggregate --run-dir "$RUN_DIR" > "$LOG_DIR/aggregate.log" 2>&1 || status=1
echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$RUN_DIR/manifest.txt"
echo "exit_status=$status" >> "$RUN_DIR/manifest.txt"
exit "$status"
