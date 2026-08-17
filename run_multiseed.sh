#!/usr/bin/env bash
# =============================================================================
# run_multiseed.sh — statistical-rigor reruns of the headline configs.
#
# The existing paper results are single-seed (seed=42). This reruns the
# highest-leverage configs at seeds {0, 1, 2} so aggregate_seeds.py can
# report mean +/- std instead of a single number.
#
# Usage:
#   bash run_multiseed.sh                  # both model sizes
#   bash run_multiseed.sh --model=small
# =============================================================================
source "$(dirname "$0")/gpu_utils.sh"

MODEL="both"
STEPS=10000
BATCH=16
OUT=out_multiseed
SEEDS="0 1 2"

for arg in "$@"; do
  case $arg in
    --model=*) MODEL="${arg#*=}" ;;
    --steps=*) STEPS="${arg#*=}" ;;
    --out=*) OUT="${arg#*=}" ;;
    --seeds=*) SEEDS="${arg#*=}" ;;
  esac
done

mkdir -p "$OUT"
echo "=== Multi-seed reruns === model=$MODEL steps=$STEPS seeds=[$SEEDS] out=$OUT"

# No `set -e`: this is a multi-hour unattended sweep on a shared machine.
# One config failing (e.g. a transient OOM from another user's job that
# outlasts run_retry's 3 attempts) should not take down the rest of the
# sweep -- it's logged and skipped instead.
run() {
  run_on_best_gpu train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" --batch_size "$BATCH" \
    || echo "!!! SKIPPING (exhausted retries): $*"
}

run_small() {
  for SEED in $SEEDS; do
    run --variant baseline --model small --seed "$SEED" --run_name "baseline_small_seed${SEED}"
    run --variant soft --model small --lam 0.1 --seed "$SEED" --run_name "soft_small_lam0.1_seed${SEED}"
    run --variant soft --model small --lam 0.5 --seed "$SEED" --run_name "soft_small_lam0.5_seed${SEED}"
  done
}

run_medium() {
  for SEED in $SEEDS; do
    run --variant baseline --model medium --seed "$SEED" --run_name "baseline_medium_seed${SEED}"
    run --variant soft --model medium --lam 0.05 --seed "$SEED" --run_name "soft_medium_lam0.05_seed${SEED}"
    run --variant soft --model medium --lam 0.5 --seed "$SEED" --run_name "soft_medium_lam0.5_seed${SEED}"
  done
}

if [[ "$MODEL" == "small" || "$MODEL" == "both" ]]; then run_small; fi
if [[ "$MODEL" == "medium" || "$MODEL" == "both" ]]; then run_medium; fi

echo ""
echo "Done. Aggregate with:"
echo "  uv run python aggregate_seeds.py --out_dir $OUT"
