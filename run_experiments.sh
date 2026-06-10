#!/usr/bin/env bash
# =============================================================================
# run_experiments.sh — full experiment pipeline for the sticky-routing paper
#
# Trains all five variants on both model sizes, runs the lambda sweep,
# then evaluates everything and prints the comparison table.
#
# Expected total runtime (single RTX 3090 / A100):
#   Small models : ~1.5 h
#   Medium models: ~4–5 h
#
# Usage:
#   bash run_experiments.sh                     # all experiments
#   bash run_experiments.sh --model small       # small model only
#   bash run_experiments.sh --skip_medium       # skip medium model
# =============================================================================

set -e

# ----------- parse args -------------------------------------------------------
MODEL="both"          # "small", "medium", or "both"
STEPS=10000
BATCH=16
OUT=out

for arg in "$@"; do
  case $arg in
    --model=*) MODEL="${arg#*=}" ;;
    --steps=*) STEPS="${arg#*=}" ;;
    --skip_medium) MODEL="small" ;;
    --out=*) OUT="${arg#*=}" ;;
  esac
done

mkdir -p "$OUT"
echo "=== Sticky Routing MoE Experiments ==="
echo "Model(s): $MODEL | Steps: $STEPS | Out: $OUT"
echo ""

# ----------- helper function --------------------------------------------------
run() {
  echo ">>> $*"
  uv run python train.py "$@" --out_dir "$OUT" --max_steps "$STEPS" --batch_size "$BATCH"
}

# --------------------------------------------------------------------------- #
# SMALL MODEL EXPERIMENTS                                                     #
# --------------------------------------------------------------------------- #
if [[ "$MODEL" == "small" || "$MODEL" == "both" ]]; then
  echo "======= SMALL MODEL ======="

  # 1. Baseline
  run --variant baseline --model small --run_name baseline_small

  # 2. Soft consistency — lambda sweep
  for LAM in 0.01 0.05 0.1 0.2 0.5; do
    run --variant soft --model small --lam "$LAM" --run_name "soft_small_lam${LAM}"
  done

  # 3. Hard window — window sweep
  for W in 2 4 8; do
    run --variant hard --model small --hard_window "$W" --run_name "hard_small_w${W}"
  done

  # 4. ReMoE simulation
  run --variant remoe --model small --lam 0.1 --run_name remoe_small

  # 5. Oracle-MoE (simplified attention routing)
  run --variant oracle --model small --run_name oracle_small

  echo ""
  echo "=== Small model lambda sweep table ==="
  uv run python evaluate.py sweep --out_dir "$OUT"
fi

# --------------------------------------------------------------------------- #
# MEDIUM MODEL EXPERIMENTS (main results table)                               #
# --------------------------------------------------------------------------- #
if [[ "$MODEL" == "medium" || "$MODEL" == "both" ]]; then
  echo "======= MEDIUM MODEL ======="

  # 1. Baseline
  run --variant baseline --model medium --run_name baseline_medium

  # 2. Soft — λ=0.1 (best PPL/locality trade-off) and λ=0.2 (highest CHR)
  run --variant soft --model medium --lam 0.1 --run_name soft_medium_lam0.1
  run --variant soft --model medium --lam 0.2 --run_name soft_medium_lam0.2

  # 3. Hard — W=2 (most restrictive, best locality from small sweep)
  run --variant hard --model medium --hard_window 2 --run_name hard_medium_w2

  # 4. ReMoE
  run --variant remoe --model medium --lam 0.1 --run_name remoe_medium

  # 5. Oracle
  run --variant oracle --model medium --run_name oracle_medium
fi

# --------------------------------------------------------------------------- #
# FULL EVALUATION AND TABLE                                                   #
# --------------------------------------------------------------------------- #
echo ""
echo "=== Running full evaluation pass ==="
uv run python evaluate.py all --out_dir "$OUT"

echo ""
echo "=== All done. Results in $OUT/all_results.json ==="
