#!/usr/bin/env bash
# Run the medium model experiments that are not yet in out/.
# Already done: baseline_medium, soft_medium_lam0.1_lam0.1
# Remaining: soft_lam0.2, hard_w2, remoe, oracle

set -e
OUT=out
STEPS=10000
BATCH=16

run() {
  echo ">>> $*"
  uv run python train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" --batch_size "$BATCH"
}

echo "=== Medium model — remaining runs ==="

run --variant soft  --model medium --lam 0.2        --run_name soft_medium_lam0.2
run --variant hard  --model medium --hard_window 2   --run_name hard_medium_w2
run --variant remoe --model medium --lam 0.1         --run_name remoe_medium
run --variant oracle --model medium                   --run_name oracle_medium

echo ""
echo "=== Evaluation ==="
uv run python evaluate.py compare --out_dir "$OUT" --model medium
