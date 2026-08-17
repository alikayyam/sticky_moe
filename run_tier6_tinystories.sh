#!/usr/bin/env bash
# Tier 6 — second dataset (TinyStories) for a generality check against
# WikiText-2's encyclopedic long-form text.
#
# Usage: bash run_tier6_tinystories.sh
source "$(dirname "$0")/gpu_utils.sh"

STEPS=10000
OUT=out_ext

for arg in "$@"; do
  case $arg in
    --steps=*) STEPS="${arg#*=}" ;;
    --out=*) OUT="${arg#*=}" ;;
  esac
done

mkdir -p "$OUT"
echo "=== Tier 6: TinyStories === steps=$STEPS out=$OUT"

if [[ ! -f tinystories_train.npy || ! -f tinystories_val.npy ]]; then
  echo ">>> Downloading + tokenising TinyStories..."
  uv run python download_tinystories.py || { echo "!!! TinyStories download failed, aborting Tier 6"; exit 1; }
fi

run() {
  run_on_best_gpu train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" --dataset tinystories \
    || echo "!!! SKIPPING (exhausted retries): $*"
}

run --variant baseline --model medium --run_name baseline_medium_tinystories
run --variant soft --lam 0.05 --model medium --run_name soft_medium_tinystories_lam0.05
run --variant soft --lam 0.5 --model medium --run_name soft_medium_tinystories_lam0.5

echo ""
echo "Done. Evaluate with:"
echo "  uv run python evaluate.py all --out_dir $OUT --model medium"
