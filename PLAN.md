# Sticky Routing MoE — Experiment Plan

## Goal
Run all experiments needed to replace placeholder numbers in the paper draft
with real results, then submit to arXiv.

---

## Step 0 — Environment Setup ✅ DONE

```bash
cd moe_temporal
uv sync
```

Download the data and place in project root (data files live at `wikitext2_train.npy`
and `wikitext2_val.npy` directly in the project root, **not** in `.cache/`):
```bash
uv run python download_data.py
```

Verify the install works:
```bash
uv run python -c "from model import MoETransformer; print('OK')"
```

**Checkpoint:** no import errors, `wikitext2_train.npy` exists in project root.

---

## Step 1 — Lambda Sweep on Small Model ✅ DONE

All small-model runs completed and fully evaluated (`evaluate.py all`, full 59 val batches).
Authoritative results from `out_good_five_methods/`.

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Baseline | 245.3 | 0.0% | 0.709 | 53.7% |
| Soft λ=0.01 | 244.0 | −0.5% | 0.670 | 57.3% |
| Soft λ=0.05 | 245.6 | +0.1% | 0.557 | 68.1% |
| Soft λ=0.1 | 247.6 | +0.9% | 0.476 | 74.5% |
| Soft λ=0.2 | 250.0 | +1.9% | 0.394 | 81.6% |
| Soft λ=0.5 | 254.8 | +3.9% | 0.295 | 86.9% |
| Hard W=2 | 259.0 | +5.6% | 0.499 | 75.8% |
| Hard W=4 | 254.5 | +3.7% | 0.609 | 67.8% |
| Hard W=8 | 248.1 | +1.1% | 0.663 | 60.4% |
| ReMoE | 245.0 | −0.1% | 0.705 | 54.0% |
| Oracle | 257.8 | +5.1% | 0.391 | 84.4% |

**Key findings:**
- Soft λ=0.5: best locality (SR=0.295, CHR=86.9%) at only +3.9% PPL
- ReMoE SR ≈ baseline (0.705 vs 0.709) — no routing locality benefit at small scale
- Soft strictly dominates hard window on the Pareto frontier

---

## Step 1.5 — Soft-Hard Variant on Small Model ✅ DONE

Added `soft_hard` variant: combines soft chain consistency loss (λ) with anchor
consistency loss (α) using a linear ramp toward each window's anchor token.
All four α values swept with λ=0.1, W=4 on the small model.

Commands used:
```bash
uv run python train.py --variant soft_hard --lam 0.1 --anchor_coef 0.05 --hard_window 4 --model small
uv run python train.py --variant soft_hard --lam 0.1 --anchor_coef 0.1  --hard_window 4 --model small
uv run python train.py --variant soft_hard --lam 0.1 --anchor_coef 0.5  --hard_window 4 --model small
uv run python train.py --variant soft_hard --lam 0.1 --anchor_coef 1.0  --hard_window 4 --model small
```

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Soft-Hard α=0.05 | 247.9 | +1.1% | 0.472 | 75.6% |
| Soft-Hard α=0.1 | 248.1 | +1.2% | 0.448 | 77.3% |
| Soft-Hard α=0.5 | 251.3 | +2.4% | 0.340 | 84.3% |
| Soft-Hard α=1.0 | 254.0 | +3.5% | 0.334 | 85.8% |

**Key findings:**
- α=0.05 adds minimal overhead over soft λ=0.1 while pushing CHR from 74.5% → 75.6%
- α=0.5–1.0 approaches soft λ=0.5 CHR levels (84–86%) with lower PPL cost
- Soft-hard fills the Pareto gap between pure soft and oracle for high-locality operating points

---

## Step 2 — Medium Model Main Table ✅ DONE

All medium-model runs completed. Authoritative results from `out_good_five_methods/`.

| Variant | PPL | PPL Δ% | Switch Rate | Cache Hit |
|---------|-----|--------|-------------|-----------|
| Baseline | 274.7 | 0.0% | 0.713 | 53.8% |
| Soft λ=0.01 | 270.2 | −1.6% | 0.680 | 57.3% |
| Soft λ=0.05 | 263.5 | −4.1% | 0.538 | 70.4% |
| Soft λ=0.1 | 269.1 | −2.0% | 0.433 | 77.9% |
| Soft λ=0.2 | 268.8 | −2.1% | 0.368 | 83.2% |
| Soft λ=0.5 | 272.3 | −0.9% | 0.291 | 88.2% |
| Hard W=2 | 293.3 | +6.8% | 0.472 | 79.8% |
| Hard W=4 | 293.1 | +6.7% | 0.616 | 68.6% |
| Hard W=8 | 281.2 | +2.4% | 0.683 | 59.2% |
| ReMoE | 274.1 | −0.2% | 0.709 | 54.0% |
| Oracle | 278.6 | +1.4% | 0.316 | 88.6% |

**Key findings:**
- All soft variants improve PPL below baseline at medium scale (regularisation effect)
- ReMoE SR ≈ baseline (0.709 vs 0.713) — consistent with small model finding
- Soft λ=0.5: best locality (SR=0.291, CHR=88.2%) at only −0.9% PPL vs baseline

---

## Step 3 — Full Evaluation Pass ✅ DONE

`evaluate.py all` re-evaluates all checkpoints over the full 59 val batches and
overwrites each `*_results.json` with `val_loss`, `perplexity`, and routing metrics.

**Bug fixed:** `eval_all` was mutating the shared `MODEL_SIZES` config object when
setting `router_type="oracle"`, causing all models evaluated after oracle to be loaded
with the wrong architecture (catastrophic PPL). Fixed with `copy.copy(MODEL_SIZES[...])`.

```bash
uv run python evaluate.py all --out_dir out --model small
uv run python evaluate.py all --out_dir out --model medium
```

**Checkpoint:** perplexity values in `*_results.json` now reflect full val set.
`train_ppl = exp(loss)` (50-batch training eval) remains available via `utils.load_results()`
and is used as the PPL metric in plots and compare tables.

---

## Step 4 — Per-Layer Switch Rate Plot ⬜ TODO

`per_layer_switch_rate` is already in every results JSON (4 layers each).
Write `plot_layers.py`:
- Load all `*_results.json` for a given model size
- For each variant, plot layer index (0–3) vs switch rate — one line per variant
- Save as `figures/per_layer_{model}.png`

```bash
uv run python plot_layers.py --out_dir out --model small
uv run python plot_layers.py --out_dir out --model medium
```

Small-model preview of what the plot will show (from existing data):

| Layer | baseline | soft λ=0.1 | soft λ=0.2 | hard W=2 | oracle |
|-------|----------|------------|------------|----------|--------|
| 0 | 0.716 | 0.639 | 0.579 | 0.564 | 0.676 |
| 1 | 0.714 | 0.542 | 0.423 | 0.535 | 0.230 |
| 2 | 0.715 | 0.328 | 0.305 | 0.534 | 0.289 |
| 3 | 0.691 | 0.391 | 0.272 | 0.361 | 0.378 |

Notable: soft loss drives the deepest locality in layers 2–3; oracle achieves
near-zero switching in layer 1 specifically (attention output most stable there).

---

## Step 5 — Pareto Plots ✅ DONE

`plot_pareto.py` is complete. Uses `train_ppl` (not stored `perplexity`) for y-axis.
Soft λ points connected by dashed line sorted by λ; hard W points by dotted line sorted
by W; soft_hard α points connected by dash-dot line sorted by α.

`--metric both` (default) saves two separate files per model — one for switch rate and
one for LRU cache hit rate.

```bash
# Default: save separate SR and CHR plots (used in paper)
uv run python plot_pareto.py --out_dir out --model small
uv run python plot_pareto.py --out_dir out --model medium

# Single metric
uv run python plot_pareto.py --out_dir out --model small --metric switch_rate
uv run python plot_pareto.py --out_dir out --model small --metric lru_cache_hit_rate

# Bubble chart (radius ∝ cache hit rate)
uv run python plot_pareto.py --out_dir out --model small --style bubble
```

Outputs saved to `figures/`:
- `pareto_small_sr.png` ✅
- `pareto_small_chr.png` ✅
- `pareto_medium_sr.png` ✅
- `pareto_medium_chr.png` ✅

---

## Step 6 — Update the Paper

Open `stickymoe_main.tex` and replace placeholder values:

| Table | What to update |
|-------|---------------|
| Table 2 (main results) | PPL, switch rate, cache hit rate, entropy — all 6 variants × 2 sizes |
| Table 3 (lambda sweep) | PPL + switch rate for λ ∈ {0.01, 0.05, 0.1, 0.2, 0.5} |
| Table 4 (alpha sweep) | PPL + switch rate for soft_hard α ∈ {0.05, 0.1, 0.5, 1.0} |
| Figure 2 (Pareto plot) | Replace `\includegraphics{placeholder}` with `figures/pareto_small_sr.pdf` and `figures/pareto_small_chr.pdf` |
| Figure 3 (per-layer) | Replace placeholder with `figures/per_layer_switch_rate.pdf` |

Recompile:
```bash
pdflatex stickymoe_main.tex
bibtex stickymoe_main
pdflatex stickymoe_main.tex
pdflatex stickymoe_main.tex
```

**Checkpoint:** PDF compiles cleanly, no `??` citation markers.

---

## Step 7 — arXiv Submission

1. Zip source files: `tar -czf stickymoe_arxiv.tar.gz *.tex *.bib figures/`
2. Upload to arXiv at https://arxiv.org/submit
3. Select primary category: **cs.LG** (cross-list: cs.CL, cs.AR)
4. Abstract from the paper; no changes needed

**Checkpoint:** arXiv submission ID received — priority established.

---

## Optional Extensions (for colleagues / venue upgrade)

These are not needed for arXiv but would strengthen a venue submission:

| Extension | Expected effort | Impact |
|-----------|----------------|--------|
| Scale to 300M–1B param model | 1–2 GPU-days | Required for top venues |
| Real hardware latency (Jetson / RPi) | 1–2 days | Very compelling for MLSys |
| TinyStories as second dataset | 2–3 h | Easy second data point |
| Boundary-aware loss (skip penalty at doc boundaries) | half a day | Fixes a known limitation |
| Gradient analysis (how λ affects gate entropy) | 1 day | Strengthens theory section |
| Soft-hard medium model sweep | 2–3 h | Completes the variant story |

---

## File Reference

| File | Purpose |
|------|---------|
| `config.py` | Model + training configs, SMALL/MEDIUM presets |
| `model.py` | MoETransformer (standard + oracle router) |
| `losses.py` | load_balance_loss, soft_consistency_loss, anchor_consistency_loss |
| `metrics.py` | switch_rate, utilisation_entropy, LRU cache hit rate |
| `data.py` | WikiText-2 tokenise + DataLoader |
| `train.py` | Training CLI — all 6 variants |
| `evaluate.py` | Evaluation CLI — single / all / sweep / compare modes |
| `plot_pareto.py` | Pareto plots (PPL vs SR and PPL vs CHR, saved separately) |
| `run_experiments.sh` | Master pipeline script |
| `out/` | Checkpoints + results JSON (created at runtime) |
| `out_good_five_methods/` | Authoritative results archive (15 small + 15 medium runs) |
| `figures/` | Plots (created at Step 4–5) |
| `stickymoe_main.tex` | Paper source |
| `stickymoe_references.bib` | BibTeX references |
