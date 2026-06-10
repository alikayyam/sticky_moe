# Sticky Routing for Memory-Efficient MoE Inference

Training-time auxiliary loss that reduces expert switching in Mixture-of-Experts
language models, improving cache hit rates during edge inference without any
architectural changes.

---

## Overview

Standard MoE models route each token independently, causing the active expert
to change frequently between consecutive tokens. On memory-constrained hardware
(edge devices, CPUs) this means constant expert weight swaps from DRAM —
the dominant inference bottleneck.

This repo trains a small MoE transformer with a **soft consistency loss** that
penalises routing distribution drift between adjacent tokens:

```
L_total = L_lm  +  α * L_balance  +  λ * L_consist

L_consist = mean over (t, t+1) pairs of  ||g_t − g_{t−1}||²
```

where `g_t` is the router's softmax probability vector for token `t`.

Five variants are implemented and compared:

| Variant | Description |
|---------|-------------|
| `baseline` | Standard MoE + load-balance loss only |
| `soft` | + soft L2 consistency loss (tunable λ) |
| `hard` | Hard window: logit bias toward recently used experts |
| `remoe` | Train baseline, then fine-tune only router params with soft loss |
| `oracle` | Use attention output as router input (simplified Oracle-MoE) |

---

## Results

PPL = perplexity on full WikiText-2 validation set (59 batches).

### Small model (~8.8M params)

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Baseline | 256.7 | — | 0.709 | 53.7% |
| Soft λ=0.01 | 255.1 | −0.6% | 0.670 | 57.3% |
| Soft λ=0.05 | 256.4 | −0.1% | 0.557 | 68.1% |
| Soft λ=0.1 | 258.6 | +0.7% | 0.476 | 74.5% |
| Soft λ=0.2 | 261.1 | +1.7% | 0.394 | 81.6% |
| Soft λ=0.5 | 265.9 | +3.6% | 0.295 | 86.9% |
| Hard W=2 | 269.6 | +5.0% | 0.499 | 75.8% |
| Hard W=4 | 266.0 | +3.6% | 0.609 | 67.8% |
| Hard W=8 | 259.5 | +1.1% | 0.663 | 60.4% |
| ReMoE | 256.5 | −0.1% | 0.705 | 54.0% |
| Oracle-MoE | 269.4 | +4.9% | 0.391 | 84.4% |

### Medium model (~22M params)

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Baseline | 289.6 | — | 0.713 | 53.8% |
| Soft λ=0.01 | 284.5 | −1.8% | 0.680 | 57.3% |
| Soft λ=0.05 | 277.9 | −4.0% | 0.538 | 70.4% |
| Soft λ=0.1 | 283.6 | −2.1% | 0.433 | 77.9% |
| Soft λ=0.2 | 282.9 | −2.3% | 0.368 | 83.2% |
| Soft λ=0.5 | 286.6 | −1.0% | 0.291 | 88.2% |
| Hard W=2 | 309.5 | +6.9% | 0.472 | 79.8% |
| Hard W=4 | 308.1 | +6.4% | 0.616 | 68.6% |
| Hard W=8 | 296.1 | +2.2% | 0.683 | 59.2% |
| ReMoE | 289.0 | −0.2% | 0.709 | 54.0% |
| Oracle-MoE | 293.2 | +1.2% | 0.316 | 88.6% |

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
uv run python train.py --variant hard --hard_window 2 --model small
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
CUDA_VISIBLE_DEVICES=2 uv run python train.py --variant hard --hard_window 2 --model medium &
CUDA_VISIBLE_DEVICES=3 uv run python train.py --variant remoe --lam 0.1 --model medium &
wait
```

Results are written to `out/<run_name>_results.json` and checkpoints to
`out/<run_name>.pt`. **Each variant+config produces a unique name** (e.g.
`soft_small_lam0.1`, `hard_medium_w2`) — running different configs in parallel
is safe. Re-running the same config overwrites the checkpoint.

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
uv run python evaluate.py compare --out_dir out --model medium
uv run python evaluate.py compare --out_dir out --model small --expand   # all λ/W rows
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
uv run python evaluate.py single --checkpoint out/soft_small_lam0.1_lam0.1.pt \
    --model small --variant soft
```

**Re-evaluate all checkpoints (full val set):**
```bash
uv run python evaluate.py all --out_dir out --model small
uv run python evaluate.py all --out_dir out --model medium
```
> Overwrites `perplexity`, `val_loss`, and routing metrics in each `*_results.json`.
> Only run on clean checkpoints (one training run per config).
> Plots and compare tables use `train_ppl = exp(loss)` from `utils.load_results()`
> which is set by train.py and unaffected by re-evaluation.

### Metrics

| Metric | Description |
|--------|-------------|
| `train_ppl` | exp(loss) — training-time eval PPL, consistent across all variants |
| `switch_rate` | Fraction of consecutive token pairs where top-1 expert changes |
| `lru_cache_hit_rate` | Fraction of expert accesses that hit a 2-slot LRU cache |
| `utilisation_entropy` | Shannon entropy of expert usage distribution (bits) |
| `per_layer_switch_rate` | Switch rate broken down by layer |

---

## Key Hyperparameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--lam` | 0.1 | Consistency loss coefficient λ |
| `--hard_window` | 4 | Window size W for hard variant |
| `--load_balance_coef` | 0.01 | Load balance loss coefficient α |
| `--max_steps` | 10000 | Training steps |
| `--batch_size` | 16 | Batch size |
| `--lr` | 3e-4 | Peak learning rate |

---

## Plots

```bash
# Single SR panel (default, used in paper)
uv run python plot_pareto.py --out_dir out --model small
uv run python plot_pareto.py --out_dir out --model medium

# Side-by-side panels (PPL vs SR  |  PPL vs CHR)
uv run python plot_pareto.py --out_dir out --model small --metric both
uv run python plot_pareto.py --out_dir out --model medium --metric both

# Bubble chart: switch rate × PPL, bubble radius ∝ cache hit rate
uv run python plot_pareto.py --out_dir out --model small --style bubble
uv run python plot_pareto.py --out_dir out --model medium --style bubble
```

Figures are saved to `figures/`.

---

## Repository Structure

```
moe_temporal/
├── config.py                Model + training configs, SMALL/MEDIUM presets
├── model.py                 MoETransformer — attention, expert, routing layers
├── losses.py                load_balance_loss, soft_consistency_loss
├── metrics.py               switch_rate, lru_cache_hit_rate, utilisation_entropy
├── utils.py                 load_results() — shared data loader for all scripts
├── data.py                  WikiText-2 DataLoader (reads .npy from project root)
├── download_data.py         One-time data download + tokenisation script
├── train.py                 Training CLI (all 5 variants)
├── evaluate.py              Evaluation CLI (single / all / sweep / compare)
├── plot_pareto.py           Pareto + bubble plots (PPL / SR / CHR)
├── run_experiments.sh       Full pipeline script
├── PLAN.md                  Step-by-step experiment plan with status
├── VARIANTS.md              Technical reference for all 5 variants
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

- **ReMoE** — post-hoc router fine-tuning. Simulated here by training a
  standard MoE to convergence, then fine-tuning only the gate parameters
  with the consistency loss for 10% additional steps.

- **Oracle-MoE** (simplified) — routes using the pre-projection attention
  output instead of the token hidden state, making the router input more
  temporally stable. Implemented via `router_type="oracle"` in `ModelConfig`.

---

## Citation

If you use this code, please cite the accompanying paper (arXiv link TBD).

---

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
