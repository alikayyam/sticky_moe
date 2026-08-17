#!/usr/bin/env bash
# Tier 5 — scale-up to the ~168.5M-parameter "large" config. Tests whether
# the medium model's "consistency loss improves PPL" finding holds at scale
# -- the paper's most novelty-bearing result.
#
# Usage: bash run_tier5_large.sh [--steps=15000]
source "$(dirname "$0")/gpu_utils.sh"

STEPS=15000
OUT=out_large

for arg in "$@"; do
  case $arg in
    --steps=*) STEPS="${arg#*=}" ;;
    --out=*) OUT="${arg#*=}" ;;
  esac
done

mkdir -p "$OUT"
echo "=== Tier 5: large-model (~168.5M) === steps=$STEPS out=$OUT"

run() {
  run_on_best_gpu train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" \
    || echo "!!! SKIPPING (exhausted retries): $*"
}

run --variant baseline --model large --run_name baseline_large
run --variant soft --lam 0.05 --model large --run_name soft_large_lam0.05
run --variant soft --lam 0.5 --model large --run_name soft_large_lam0.5

echo ""
echo "Done. Evaluate with:"
echo "  uv run python evaluate.py all --out_dir $OUT --model large"
