# ICLR Extension Plan — exact commands for the other machine

Everything below is implemented and smoke-tested (CPU, tiny step counts) in
this repo already — `train.py`, `evaluate.py`, `losses.py`, `model.py`,
`metrics.py`, `config.py` all have the new code paths. Nothing here is a
design sketch; it's ready to run at full scale.

## 0. Get the code + data onto the target machine

```bash
# from this machine
git add -A && git status        # review, then commit however you normally do
# or, if you'd rather not commit yet:
rsync -avz --exclude '.venv' --exclude '__pycache__' \
    /home/akayyam/moe_temporal/ <user>@<target-host>:/path/to/moe_temporal/

# on the target machine
cd moe_temporal
uv sync
uv run python -c "from model import MoETransformer; print('OK')"
```

WikiText-2 (`wikitext2_train.npy`, `wikitext2_val.npy`) is already tokenised
and sitting in the project root — copy those two files over with rsync above,
or regenerate with `uv run python download_data.py` if the target machine has
internet access (it downloads + tokenises WikiText-2, ~1 min).

`boundary_table_v50257.pt` (the boundary-aware token lookup table) will also
copy over as-is; if it doesn't, it rebuilds automatically on first
`--boundary_aware` run (~30s, one-time).

---

## Priority order and why

| Tier | What | New training needed? | Est. time* |
|------|------|----------------------|------------|
| 1 | Real hardware latency numbers on **existing** checkpoints | No | ~10 min |
| 2 | Multi-seed reruns (statistical rigor) | Yes, cheap | ~5 h |
| 3 | Boundary-aware sweep (rebuts stated limitation) | Yes, cheap | ~2 h |
| 4 | Cross-layer variant (second real contribution) | Yes, moderate | ~2.5 h |
| 5 | Scale-up (~168M model) | Yes, heavy | 3–8 h depending on GPU |
| 6 | Second dataset (TinyStories) | Yes, moderate | ~1 h |

*Estimated from this repo's own throughput (small model ≈ 6 min / 10k-step
run, medium ≈ 27 min / 10k-step run on the RTX 2080 Ti class GPUs used to
develop this). Scale up/down for the target machine's GPU.

Do tiers in order — 1 is free (no training), 2–4 are the "cheap wins"
discussed earlier, 5–6 are the heavier lift that most directly moves the
ICLR odds. If you're short on time, stop after tier 4 and you already have a
materially stronger paper than the current draft.

---

## Tier 1 — Real hardware latency (no training required)

Converts the switch-rate / simulated-CHR proxy into **measured milliseconds**
on real PCIe/NVLink hardware by replaying each checkpoint's actual routing
trace through an LRU policy and timing genuine host↔device transfers.
Directly answers the "this problem sounds expensive but is unmeasured" gap.
Uses the checkpoints already sitting in `out_paper/` and
`out_good_five_methods/` — no new training.

```bash
# Small model: baseline vs best-locality soft config
uv run python benchmark_latency.py \
  --compare out_good_five_methods/baseline_small.pt:baseline \
            "out_good_five_methods/soft_small_lam0.5_lam0.5.pt:soft" \
  --model small --max_sequences 200 --out_path figures_data/latency_small.json

# Medium model: baseline vs best-locality soft config
uv run python benchmark_latency.py \
  --compare out_good_five_methods/baseline_medium.pt:baseline \
            out_good_five_methods/soft_medium_lam0.5.pt:soft \
  --model medium --max_sequences 200 --out_path figures_data/latency_medium.json

# Also worth including: ReMoE and Oracle-MoE at the same operating point,
# to show the real-latency story matches the CHR story for those too
uv run python benchmark_latency.py \
  --compare out_good_five_methods/remoe_small.pt:remoe \
            out_good_five_methods/oracle_small.pt:oracle \
  --model small --max_sequences 200 --out_path figures_data/latency_small_baselines.json
```

Each call reports `avg_transfer_ms_per_token` and `total_transfer_ms` per
checkpoint — put these numbers directly next to the existing CHR numbers in
the results tables (e.g. a new "measured ms/token" column). In the smoke
test on this machine, small-model baseline vs. soft (λ=0.5) measured
**0.0295 → 0.0072 ms/token** of PCIe transfer overhead — a ~4x real
measured reduction, consistent with the CHR-implied direction. Re-run with
the full `--max_sequences 2000`+ on the target machine for a tighter number
(smoke test used 5 sequences).

**Caveat to state explicitly in the paper:** this measures the raw transfer
cost implied by each model's own routing trace; it does not model
engine-level prefetching or compute/IO overlap, so treat it as an upper bound
comparable across variants trained on the same hardware — not an
end-to-end production decode benchmark.

---

## Tier 2 — Multi-seed reruns (statistical rigor)

```bash
bash run_multiseed.sh --model=small   # ~9 runs, ~55 min
bash run_multiseed.sh --model=medium  # ~9 runs, ~4 h

uv run python aggregate_seeds.py --out_dir out_multiseed
```

Produces mean ± std for baseline and the two headline soft configs per model
size, seeds {0, 1, 2} in addition to the existing seed 42. Replace the
single-number rows in Tables 2/3 with `mean ± std`, or at minimum add a
footnote confirming the deltas exceed seed noise.

---

## Tier 3 — Boundary-aware sweep (rebuts the stated Limitation)

Mirrors the existing soft λ sweep, with `--boundary_aware` set so the
consistency penalty exempts transitions right after sentence/line-ending
tokens (`.`, `!`, `?`, newline).

```bash
for LAM in 0.05 0.1 0.2 0.5; do
  uv run python train.py --variant soft --lam $LAM --boundary_aware \
    --model small --run_name "soft_boundary_small_lam${LAM}" --out_dir out_ext
done

for LAM in 0.05 0.1 0.2 0.5; do
  uv run python train.py --variant soft --lam $LAM --boundary_aware \
    --model medium --run_name "soft_boundary_medium_lam${LAM}" --out_dir out_ext
done

uv run python evaluate.py all --out_dir out_ext --model small
uv run python evaluate.py all --out_dir out_ext --model medium
uv run python evaluate.py compare --out_dir out_ext --model small --expand
uv run python evaluate.py compare --out_dir out_ext --model medium --expand
```

Compare each `soft_boundary_*_lam{X}` row against the matching plain
`soft_*_lam{X}` row from `out_good_five_methods/`. The paper's own prediction
(Discussion, Limitations paragraph) is that this should improve the PPL cost
at a given switch rate, especially at higher λ — check whether it holds.

---

## Tier 4 — Cross-layer consistency (Appendix C → real second contribution)

Trains with a **shared expert pool across all layers** (so a "non-switch"
across layers is a genuine avoided memory load) plus the cross-layer
consistency loss (`γ`). Also reports `cross_layer_switch_rate`, a new metric
already wired into every eval (fraction of consecutive-layer, same-token
pairs where the top-1 expert changes — the decode-time analogue of the
paper's existing `switch_rate`).

```bash
for GAMMA in 0.05 0.1 0.5 1.0; do
  uv run python train.py --variant cross_layer --gamma $GAMMA \
    --model small --run_name "cross_layer_small_g${GAMMA}" --out_dir out_ext
done

# carry the best small-model gamma to medium
uv run python train.py --variant cross_layer --gamma <best_gamma> \
  --model medium --run_name "cross_layer_medium_best" --out_dir out_ext

uv run python evaluate.py all --out_dir out_ext --model small
uv run python evaluate.py all --out_dir out_ext --model medium
```

Also run the Tier-1 latency benchmark against these checkpoints — this is
the one variant where `cross_layer_switch_rate` (not the token-level
`switch_rate`) predicts real decode-time savings, so it's worth confirming
the real-transfer numbers move the way the metric predicts:

```bash
uv run python benchmark_latency.py --checkpoint out_ext/cross_layer_small_g1.0.pt \
  --model small --variant cross_layer --max_sequences 500
```

This turns Appendix C from an unvalidated forward-looking argument into a
second real empirical result — worth its own subsection or table in the main
paper rather than staying in the appendix.

---

## Tier 5 — Scale-up (~168M parameter model)

New `--model large` preset (n_embd=512, n_layer=8, n_experts=8, d_ff=2048,
~168.5M params, confirmed by smoke test). Given time/compute constraints,
run a reduced sweep rather than the full grid — baseline plus the two most
informative soft λ values is enough to test whether the medium model's
"consistency improves PPL" finding holds at scale, which is the paper's most
novelty-bearing claim.

```bash
uv run python train.py --variant baseline --model large --max_steps 15000 \
  --run_name baseline_large --out_dir out_large

uv run python train.py --variant soft --lam 0.05 --model large --max_steps 15000 \
  --run_name soft_large_lam0.05 --out_dir out_large

uv run python train.py --variant soft --lam 0.5 --model large --max_steps 15000 \
  --run_name soft_large_lam0.5 --out_dir out_large

uv run python evaluate.py all --out_dir out_large --model large
```

If the target GPU has room (24GB+) and time allows, consider a further
`d_ff=3072, n_layer=12, n_embd=768` ("xlarge", ~520M) config for a stronger
scale claim — add it to `config.py`'s `MODEL_SIZES` the same way `LARGE` is
defined, following the parameter-count comment pattern already there.

**Watch for:** at 15k steps this is a materially longer run than the
10k-step small/medium runs; increase `--max_steps` further if the loss curve
hasn't plateaued (check the training log's `ppl` trend).

---

## Tier 6 — Second dataset (TinyStories)

```bash
uv run python download_tinystories.py   # ~5M train / 250k val tokens, needs internet

uv run python train.py --variant baseline --model medium --dataset tinystories \
  --run_name baseline_medium_tinystories --out_dir out_ext

uv run python train.py --variant soft --lam 0.05 --model medium --dataset tinystories \
  --run_name soft_medium_tinystories_lam0.05 --out_dir out_ext

uv run python evaluate.py all --out_dir out_ext --model medium
```

TinyStories is simple narrative text vs. WikiText-2's encyclopedic long-form
text — a useful contrast for the "natural local coherence" argument in the
Discussion section. If the effect (PPL improvement + switch-rate reduction)
holds on both, that's a stronger generality claim than WikiText-2 alone.

Note: `download_tinystories.py` downloads via direct HTTP rather than the
`datasets` library, because `datasets` currently fails to import in this
repo's environment (pyarrow/datasets version mismatch — `PyExtensionType` was
removed from recent pyarrow). If `datasets` works cleanly on the target
machine, feel free to swap in `load_dataset("roneneldan/TinyStories")`
instead; the HTTP route was chosen only to route around that dependency
conflict, not because it's otherwise preferable.

---

## After the runs — updating the paper

1. **Tables 2/3 (main results):** add a `measured ms/token` column from Tier
   1, and swap single numbers for `mean ± std` from Tier 2 where available.
2. **New table:** boundary-aware vs. plain soft, same λ grid, both model
   sizes (Tier 3).
3. **New table or subsection:** cross-layer results — PPL,
   `cross_layer_switch_rate`, and measured latency (Tier 4). Consider
   promoting this out of "future work" framing into a real second
   contribution given it's now validated.
4. **New table:** large-model results, framed around whether the
   "consistency improves PPL" finding from the medium model holds at ~168M+
   (Tier 5) — this is the single most reviewer-persuasive result if it
   replicates.
5. **New table:** TinyStories baseline vs. best soft config (Tier 6),
   next to the existing WikiText-2 numbers, as the generality argument.
6. Update the Limitations paragraph: it currently states the boundary-aware
   idea as unaddressed future work — once Tier 3 has numbers, either soften
   that claim or (if the result is clean) move it into the main results.
7. Update Appendix C: once Tier 4 has real numbers, most of the appendix's
   hedged language ("we leave empirical validation... to future work") can
   be replaced with actual results, and the appendix likely gets promoted
   into the main results section.

---

## File reference (new in this extension)

| File | Purpose |
|------|---------|
| `boundary.py` | Builds/caches the per-vocab sentence/line-boundary token table |
| `losses.py` | + `soft_consistency_loss_boundary_aware`, `cross_layer_consistency_loss` |
| `model.py` | + shared expert pool (`ModelConfig.share_experts_across_layers`) |
| `metrics.py` | + `cross_layer_switch_rate` |
| `config.py` | + `LARGE` preset, `cross_layer_coef`/`boundary_aware` fields |
| `train.py` | + `--boundary_aware`, `--gamma`, `--dataset`, `--model large`, `cross_layer` variant |
| `evaluate.py` | + handles `cross_layer` variant and `--dataset` in eval/eval_all |
| `download_tinystories.py` | Downloads + tokenises a TinyStories sample (HTTP, no `datasets` dep) |
| `benchmark_latency.py` | Real host↔device transfer-latency benchmark (Tier 1) |
| `run_multiseed.sh` | Multi-seed reruns of headline configs (Tier 2) |
| `aggregate_seeds.py` | mean ± std tables from multi-seed runs |
