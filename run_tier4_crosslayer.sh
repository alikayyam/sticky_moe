#!/usr/bin/env bash
# Tier 4 — cross-layer consistency loss (Appendix C -> real second
# contribution). Trains with a shared expert pool across layers so a
# same-token, cross-layer "non-switch" is a genuine avoided memory load.
#
# Usage: bash run_tier4_crosslayer.sh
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
echo "=== Tier 4: cross-layer sweep === steps=$STEPS out=$OUT"

run() {
  run_on_best_gpu train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" \
    || echo "!!! SKIPPING (exhausted retries): $*"
}

for GAMMA in 0.05 0.1 0.5 1.0; do
  run --variant cross_layer --gamma "$GAMMA" --model small \
      --run_name "cross_layer_small_g${GAMMA}"
done

# Two medium-model points (low and high gamma) rather than a dynamic
# "pick the best small-model gamma" step -- keeps this unattended script
# simple and avoids depending on the small sweep's results at run time.
for GAMMA in 0.1 1.0; do
  run --variant cross_layer --gamma "$GAMMA" --model medium \
      --run_name "cross_layer_medium_g${GAMMA}"
done

echo ""
echo "Done. Evaluate with:"
echo "  uv run python evaluate.py all --out_dir $OUT --model small"
echo "  uv run python evaluate.py all --out_dir $OUT --model medium"
echo "Then benchmark real latency on the best checkpoint, e.g.:"
echo "  uv run python benchmark_latency.py --checkpoint $OUT/cross_layer_small_g1.0.pt --model small --variant cross_layer"
