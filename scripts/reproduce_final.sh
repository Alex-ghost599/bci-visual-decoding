#!/bin/bash
# Reproduce the final result (STACK-kP: new-user, single-trial visual decoding, 10-fold leave-one-subject-out on
# THINGS-EEG2) end to end. Resumable: every stage skips outputs that already exist, so rerun the same command after
# an interruption. Results go to $OUT (default /workspace/data/bci/repro), separate from the original runs.
#
#   0  environment + inputs: venv (scripts/setup_local_env.sh), EEG + images (fetch_things_eeg2_local.sh), vision
#      models (fetch_vision_models.sh), SESAME target features (vit_features.py, 4 models)
#   1  STACK-k per fold, posterior off, with the held-out user's embedding dump      ~40 min per fold per GPU
#   2  posterior hypernetworks, one per held-out user, meta-trained on the OTHER 9    ~7 min per user, CPU
#      users' dumps (each out-of-sample to its own fold's model)
#   3  STACK-kP per fold: zero / cal300 / cal300 without posterior, course-brief     ~45 min per fold per GPU
#      controls, realism ladder, saved model ($OUT/models)
#   4  tables + figures: scripts/final_tables.py --res $OUT (docs/experiments/final_results.md format)
#
# Fixed protocol (scripts/loso_confirm.py): concept split seed 20261205 (200 validation concepts), evaluation seed
# 20261208, training seed 20261208 + TRAIN_SEED. Model selection used validation concepts only; test is reported.
#
# Usage: GPUS="0 1" TRAIN_SEED=0 bash scripts/reproduce_final.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=${BCI_LOCAL_DATA:-/workspace/data/bci}
OUT=${OUT:-$DATA/repro}
GPUS=${GPUS:-0}
TRAIN_SEED=${TRAIN_SEED:-0}
FEAT=$DATA/things-eeg2-atm/features
SUBJ="sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10"
mkdir -p "$OUT/emb" "$OUT/nets" "$OUT/models" "$OUT/logs"
exec 9>"$OUT/.lock"
flock -n 9 || { echo "reproduce_final already running"; exit 0; }
cd "$REPO"
log() { echo "$(date -u +%FT%TZ) $*"; }

# ---- 0. environment and inputs
bash scripts/setup_local_env.sh
[ -f "$DATA/things-eeg2-atm/compact/sub-10/meta.json" ] || BCI_LOCAL_DATA=$DATA bash scripts/fetch_things_eeg2_local.sh
[ -d "$DATA/things-eeg2-atm/images/images_set" ] || { echo "missing $DATA/things-eeg2-atm/images/images_set (fetch_things_eeg2_local.sh unpacks images_set.tar.gz)"; exit 1; }
need=0
for f in internvit6b_l20 internvit6b_l28 internvit6b_l31 bigg14_l27 vith14_l10 dinov2g_l16; do
  [ -f "$FEAT/${f}_test.pt" ] || need=1
done
if [ "$need" = 1 ]; then
  DEST=$DATA/pretrained/hf bash scripts/fetch_vision_models.sh
  for m in internvit6b bigg14 vith14 dinov2g; do
    CUDA_VISIBLE_DEVICES=${GPUS%% *} "${BCI_VENV:-/workspace/envs/bci-local}/bin/python" scripts/vit_features.py \
      "$DATA/things-eeg2-atm/images/images_set" "$DATA/pretrained/hf" "$FEAT" "$m"
  done
fi

# run one loso_confirm job per fold, folds spread over $GPUS (one job per GPU at a time)
run_folds() {  # $1 = tag, rest = extra arguments
  local tag=$1; shift
  local gpus=($GPUS) i=0 pids=()
  for g in "${gpus[@]}"; do
    (
      j=0
      for s in $SUBJ; do
        if [ $((j % ${#gpus[@]})) -eq "$i" ] && [ ! -f "$OUT/loso-$tag-$s.json" ]; then
          log "$tag $s on gpu $g"
          CUDA_VISIBLE_DEVICES=$g TORCH_THREADS=3 OMP_NUM_THREADS=3 nice -n 10 python3 -W ignore scripts/loso_confirm.py \
            --heldout "$s" --out "$OUT/loso-$tag-$s.json" --train-seed "$TRAIN_SEED" "$@" >> "$OUT/logs/loso-$tag-$s.log" 2>&1
        fi
        j=$((j + 1))
      done
    ) &
    pids+=($!)
    i=$((i + 1))
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

# ---- 1. STACK-k with embedding dumps (posterior off)
BCI_POST=0 run_folds STACKkD --dump-emb "$OUT/emb"
for s in $SUBJ; do [ -f "$OUT/emb/$s.npz" ] || { echo "missing dump $s"; exit 1; }; done

# ---- 2. posterior hypernetworks
TORCH_THREADS=4 nice -n 10 python3 -W ignore scripts/posterior_adapt.py --emb "$OUT/emb" --save-nets "$OUT/nets" \
  --harness "$OUT/loso-STACKkD-{s}.json" >> "$OUT/logs/nets.log" 2>&1

# ---- 3. STACK-kP final runs
BCI_POST_NETS=$OUT/nets run_folds STACKkP --controls --ladder --save-model "$OUT/models"

# ---- 4. tables and figures
python3 scripts/final_tables.py --res "$OUT" --out "$OUT/final_results.md" --figs "$OUT/figures"
log "done: $OUT/final_results.md"
