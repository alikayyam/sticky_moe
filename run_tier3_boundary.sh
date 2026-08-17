#!/usr/bin/env bash
# Tier 3 — boundary-aware consistency loss sweep (rebuts the paper's stated
# Limitation: the soft loss currently penalises every switch uniformly, even
# ones at a sentence/line boundary where a switch is expected).
#
# Usage: bash run_tier3_boundary.sh [--model=small|medium|both]
source "$(dirname "$0")/gpu_utils.sh"

MODEL="both"
STEPS=10000
OUT=out_ext

for arg in "$@"; do
  case $arg in
    --model=*) MODEL="${arg#*=}" ;;
    --steps=*) STEPS="${arg#*=}" ;;
    --out=*) OUT="${arg#*=}" ;;
  esac
done

mkdir -p "$OUT"
echo "=== Tier 3: boundary-aware sweep === model=$MODEL steps=$STEPS out=$OUT"

run() {
  run_on_best_gpu train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" \
    || echo "!!! SKIPPING (exhausted retries): $*"
}

if [[ "$MODEL" == "small" || "$MODEL" == "both" ]]; then
  for LAM in 0.05 0.1 0.2 0.5; do
    run --variant soft --lam "$LAM" --boundary_aware --model small \
        --run_name "soft_boundary_small_lam${LAM}"
  done
fi

if [[ "$MODEL" == "medium" || "$MODEL" == "both" ]]; then
  for LAM in 0.05 0.1 0.2 0.5; do
    run --variant soft --lam "$LAM" --boundary_aware --model medium \
        --run_name "soft_boundary_medium_lam${LAM}"
  done
fi

echo ""
echo "Done. Evaluate with:"
echo "  uv run python evaluate.py all --out_dir $OUT --model small"
echo "  uv run python evaluate.py all --out_dir $OUT --model medium"
