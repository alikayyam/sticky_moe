# Sticky Routing for Memory-Efficient MoE Inference

Training-time auxiliary losses that reduce expert switching in Mixture-of-Experts
language models, improving cache hit rates during edge inference without any
architectural changes.

---

## Overview

Standard MoE models route each token independently, causing the active expert
to change frequently between consecutive tokens. On memory-constrained hardware
(edge devices, CPUs) this means constant expert weight swaps from DRAM —
the dominant inference bottleneck.

This repo trains a small MoE transformer with two complementary routing
consistency losses:

**Soft consistency loss** — penalises routing distribution drift between adjacent tokens:
```
L_consist = mean over (t, t+1) pairs of  ||g_t − g_{t-1}||²
```

**Anchor consistency loss** — partitions sequences into windows of W tokens and
penalises each token for drifting from its window anchor, with a linear ramp:
```
L_hard^(t) = (t − s) / W  ×  ||g_t − g_s||²,   t ∈ (s, s+W)
```

where `g_t` is the router's softmax probability vector for token `t` and `s` is
the window start.

Six variants are implemented and compared:

| Variant | Description |
|---------|-------------|
| `baseline` | Standard MoE + load-balance loss only |
| `soft` | + soft L2 chain consistency loss (tunable λ) |
| `hard` | Hard window: logit bias toward recently used experts |
| `soft_hard` | Soft chain loss + anchor window loss (tunable λ and α) |
| `remoe` | Train baseline, then fine-tune only router params with soft loss |
| `oracle` | Use attention output as router input (simplified Oracle-MoE) |

---

## Results

PPL = `train_ppl` = exp(loss) from the 50-batch training-time eval, consistent
across all variants. Switch rate and cache hit rate evaluated on the full
WikiText-2 validation set.

### Small model (~8.8M params)

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Baseline | 245.3 | — | 0.709 | 53.7% |
| Soft λ=0.01 | 244.0 | −0.5% | 0.670 | 57.3% |
| Soft λ=0.05 | 245.6 | +0.1% | 0.557 | 68.1% |
| Soft λ=0.1 | 247.6 | +0.9% | 0.476 | 74.5% |
| Soft λ=0.2 | 250.0 | +1.9% | 0.394 | 81.6% |
| Soft λ=0.5 | 254.8 | +3.9% | 0.295 | 86.9% |
| Hard W=2 | 259.0 | +5.6% | 0.499 | 75.8% |
| Hard W=4 | 254.5 | +3.7% | 0.609 | 67.8% |
| Hard W=8 | 248.1 | +1.1% | 0.663 | 60.4% |
| **Soft-Hard α=0.05** | **247.9** | **+1.1%** | **0.472** | **75.6%** |
| Soft-Hard α=0.1 | 248.1 | +1.2% | 0.448 | 77.3% |
| Soft-Hard α=0.5 | 251.3 | +2.4% | 0.340 | 84.3% |
| Soft-Hard α=1.0 | 254.0 | +3.5% | 0.334 | 85.8% |
| ReMoE | 245.0 | −0.1% | 0.705 | 54.0% |
| Oracle-MoE | 257.8 | +5.1% | 0.391 | 84.4% |

All soft-hard runs use λ=0.1, W=4. Bold row = best Pareto point within +2% PPL.

### Medium model (~22M params)

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Baseline | 274.7 | — | 0.713 | 53.8% |
| Soft λ=0.01 | 270.2 | −1.6% | 0.680 | 57.3% |
| Soft λ=0.05 | 263.5 | −4.1% | 0.538 | 70.4% |
| Soft λ=0.1 | 269.1 | −2.0% | 0.433 | 77.9% |
| Soft λ=0.2 | 268.8 | −2.1% | 0.368 | 83.2% |
| Soft λ=0.5 | 272.3 | −0.9% | 0.291 | 88.2% |
| Hard W=2 | 293.3 | +6.8% | 0.472 | 79.8% |
| Hard W=4 | 293.1 | +6.7% | 0.616 | 68.6% |
| Hard W=8 | 281.2 | +2.4% | 0.683 | 59.2% |
| ReMoE | 274.1 | −0.2% | 0.709 | 54.0% |
| Oracle-MoE | 278.6 | +1.4% | 0.316 | 88.6% |

Soft-hard medium results pending (runs in progress).

---

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the virtual environment and install all dependencies
uv sync
```

For CUDA-enabled PyTorch, uncomment the `extra-index-url` line in
`pyproject.toml` and set the correct CUDA version before running `uv sync`.

---

## Quick Start

**Run a single variant:**
```bash
uv run python train.py --variant baseline --model small
uv run python train.py --variant soft --lam 0.1 --model small
uv run python train.py --variant hard --hard_window 4 --model small
uv run python train.py --variant soft_hard --lam 0.1 --anchor_coef 0.1 --hard_window 4 --model small
uv run python train.py --variant remoe --lam 0.1 --model small
uv run python train.py --variant oracle --model small
```

**Run all experiments (full pipeline):**
```bash
bash run_experiments.sh                   # both model sizes
bash run_experiments.sh --model small     # small model only
```

**Run variants in parallel across GPUs:**
```bash
CUDA_VISIBLE_DEVICES=0 uv run python train.py --variant baseline --model medium &
CUDA_VISIBLE_DEVICES=1 uv run python train.py --variant soft --lam 0.1 --model medium &
CUDA_VISIBLE_DEVICES=2 uv run python train.py --variant soft_hard --lam 0.1 --anchor_coef 0.1 --model medium &
CUDA_VISIBLE_DEVICES=3 uv run python train.py --variant remoe --lam 0.1 --model medium &
wait
```

Results are written to `out/<run_name>_results.json` and checkpoints to
`out/<run_name>.pt`. **Each variant+config produces a unique name** (e.g.
`soft_small_lam0.1`, `soft_hard_small_lam0.1_a0.1_w4`) — running different
configs in parallel is safe.

---

## Model Sizes

| Size | n_embd | n_layer | n_head | n_experts | Params |
|------|--------|---------|--------|-----------|--------|
| small | 128 | 4 | 4 | 4 | ~8.8M |
| medium | 256 | 4 | 8 | 4 | ~22M |

Both use top-k=2 routing, block_size=256, WikiText-2 dataset.

---

## Evaluation

**Compare all results for a model size:**
```bash
uv run python evaluate.py compare --out_dir out --model small
uv run python evaluate.py compare --out_dir out --model small --expand   # all λ/W/α rows
uv run python evaluate.py compare --out_dir out --model small --per_layer
```

**Lambda sweep table:**
```bash
uv run python evaluate.py sweep --out_dir out --model small
```

**Hard window sweep table:**
```bash
uv run python evaluate.py hard_sweep --out_dir out --model small
```

**Re-evaluate a single checkpoint (full val set):**
```bash
uv run python evaluate.py single --checkpoint out/soft_small_lam0.1.pt \
    --model small --variant soft
```

**Re-evaluate all checkpoints (full val set):**
```bash
uv run python evaluate.py all --out_dir out --model small
uv run python evaluate.py all --out_dir out --model medium
```

### Metrics

| Metric | Description |
|--------|-------------|
| `train_ppl` | exp(loss) — 50-batch training-time eval PPL, used in all plots and tables |
| `switch_rate` | Fraction of consecutive token pairs where top-1 expert changes |
| `lru_cache_hit_rate` | Fraction of expert accesses that hit a 2-slot LRU cache |
| `utilisation_entropy` | Shannon entropy of expert usage distribution (bits), per-layer then averaged |
| `per_layer_switch_rate` | Switch rate broken down by layer |

---

## Key Hyperparameters

| Argument | Default | Variants | Description |
|----------|---------|----------|-------------|
| `--lam` | 0.1 | soft, soft_hard, remoe | Chain consistency loss coefficient λ |
| `--anchor_coef` | 0.1 | soft_hard | Anchor consistency loss coefficient α |
| `--hard_window` | 4 | hard, soft_hard | Window size W |
| `--load_balance_coef` | 0.01 | all | Load balance loss coefficient μ |
| `--max_steps` | 10000 | all | Training steps |
| `--batch_size` | 16 | all | Batch size |
| `--lr` | 3e-4 | all | Peak learning rate |

---

## Plots

```bash
# Default: save separate SR and CHR plots (used in paper)
uv run python plot_pareto.py --out_dir out --model small
uv run python plot_pareto.py --out_dir out --model medium

# Single metric plot
uv run python plot_pareto.py --out_dir out --model small --metric switch_rate
uv run python plot_pareto.py --out_dir out --model small --metric lru_cache_hit_rate

# Bubble chart: switch rate × PPL, bubble radius ∝ cache hit rate
uv run python plot_pareto.py --out_dir out --model small --style bubble
```

Figures are saved to `figures/` as `pareto_{model}_sr.png` and `pareto_{model}_chr.png`.

---

## Repository Structure

```
moe_temporal/
├── config.py                Model + training configs, SMALL/MEDIUM presets
├── model.py                 MoETransformer — attention, expert, routing layers
├── losses.py                load_balance_loss, soft_consistency_loss, anchor_consistency_loss
├── metrics.py               switch_rate, lru_cache_hit_rate, utilisation_entropy
├── utils.py                 load_results() — shared data loader for all scripts
├── data.py                  WikiText-2 DataLoader (reads .npy from project root)
├── download_data.py         One-time data download + tokenisation script
├── train.py                 Training CLI (all 6 variants)
├── evaluate.py              Evaluation CLI (single / all / sweep / compare)
├── plot_pareto.py           Pareto plots (PPL vs SR and PPL vs CHR, separate files)
├── run_experiments.sh       Full pipeline script
├── PLAN.md                  Step-by-step experiment plan with status
├── VARIANTS.md              Technical reference for all 6 variants
├── notes_remoe_vs_soft.md   Analysis notes for paper writing
├── experimental_setup.tex   LaTeX experiment description for paper
├── pyproject.toml           uv project + dependency spec
├── figures/                 Generated plots
└── out/                     Checkpoints + JSON results (created at runtime)
```

---

## Data

Run `download_data.py` once on any internet-connected machine:

```bash
uv run python download_data.py
```

This saves `wikitext2_train.npy` and `wikitext2_val.npy` directly in the
project root. Copy those two files to the training machine if needed — no
other data dependencies.

---

## Baselines

- **ReMoE** — post-hoc router fine-tuning. Simulated by training a standard MoE
  to convergence, then fine-tuning only the gate parameters with the soft
  consistency loss for 10% additional steps at a reduced learning rate.

- **Oracle-MoE** (simplified) — routes using the pre-projection attention
  output instead of the token hidden state, making the router input more
  temporally stable. Implemented via `router_type="oracle"` in `ModelConfig`.

---

## Citation

If you use this code, please cite the accompanying paper (arXiv link TBD).

---

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
