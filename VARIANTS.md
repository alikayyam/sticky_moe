# Model Variants — Technical Reference

Detailed description of each training variant, including the motivation,
mechanism, loss formulation, and implementation notes.

---

## Shared Foundation

All variants build on the same base architecture: a causal transformer where
every FFN layer is replaced by a Mixture-of-Experts (MoE) layer.

**Router:** a single linear projection `gate: R^C → R^E` maps the token hidden
state to unnormalised logits, which are softmaxed to get the routing
distribution `g_t ∈ Δ^{E-1}`.

**Top-k dispatch:** the top-2 experts by gate probability are activated per
token. Their outputs are weighted by renormalised gate values and summed.

**Base training objective:**

```
L_total = L_lm  +  α · L_balance
```

### L_lm — Language Model Loss

Standard cross-entropy loss. For each token position, the model predicts the
next token and is penalised for getting it wrong:

```
L_lm = -1/(B·T) · Σ_{b,t} log P( token_{t+1} | token_{1..t} )
```

This is the core training signal — it is what makes the model learn language.
Every transformer LM trains with this regardless of architecture.

### L_balance — Load Balancing Loss

Without this term, MoE models collapse: all tokens route to 1–2 popular
experts and the rest are never used, wasting model capacity.

It penalises two things happening together — a high fraction of tokens going
to an expert AND that expert having high mean gate probability:

```
L_balance = E · Σ_i ( f_i · p_i )

f_i = fraction of tokens whose argmax gate is expert i
p_i = mean softmax gate probability assigned to expert i
```

The product `f_i · p_i` is minimised when all experts receive roughly equal
traffic. Multiplying by `E` keeps the scale consistent regardless of the
number of experts.

`α = 0.01` keeps it small relative to `L_lm` — it is a regulariser, not the
main objective. Too large and it overrides language learning just to enforce
balanced routing.

---

## Variant 1 — `baseline`

**What it is:** Standard MoE training. No routing constraints. Serves as the
control condition for all comparisons.

**Loss:**
```
L = L_lm  +  α · L_balance
```

**When to use:** Always run this first. Its checkpoint is also the starting
point for the `remoe` variant (Phase 1).

**CLI:**
```bash
uv run python train.py --variant baseline --model small
```

**Expected behaviour:** Switch rate ~0.70–0.75 (most token transitions pick a
different top-1 expert). LRU cache hit rate ~0.45–0.50.

---

## Variant 2 — `soft`

**What it is:** The primary proposed method. Adds a differentiable consistency
loss that penalises the L2 distance between the routing distributions of
consecutive tokens.

**Loss:**
```
L = L_lm  +  α · L_balance  +  λ · L_consist

L_consist = (1 / B(T-1)L) · Σ_{b,t,l}  ‖ g_{b,t}^l − g_{b,t-1}^l ‖²
```

- `g_{b,t}^l` is the softmax gate probability vector for batch `b`, position
  `t`, layer `l`.
- The loss is averaged over all consecutive pairs, all layers, and all batch
  elements.
- Penalises the **distribution**, not just the argmax — so the gradient
  pushes the full routing distribution toward temporal stability, not just
  the top-1 expert.
- No architectural change required — drops into any standard MoE.

**Key hyperparameter:** `λ` (consistency coefficient).
- Too small (λ < 0.01): negligible effect on switch rate.
- Too large (λ > 0.5): routing collapses toward a single expert, perplexity
  degrades significantly.
- Recommended range: λ ∈ {0.05, 0.1, 0.2}. Run the lambda sweep on the small
  model first (Step 1 in PLAN.md).

**CLI:**
```bash
uv run python train.py --variant soft --lam 0.1 --model small
```

**Expected behaviour:** Switch rate drops to ~0.30–0.45. LRU cache hit rate
rises to ~0.65–0.75. Perplexity increase < 3% at λ = 0.1.

---

## Variant 3 — `hard`

**What it is:** Instead of a loss term, routing is constrained at the logit
level. Experts that were used in the last `W` tokens receive a logit bonus,
making the router strongly prefer recently active experts.

**Mechanism:**

For each token `t` and layer `l`, after computing the raw router logits:
```
logits_biased[b, t, e] = logits[b, t, e] + β · 1[ e ∈ window(b, t, W) ]
```

where `window(b, t, W)` is the set of experts that appeared in top-k routing
for positions `[t-W, …, t-1]`, and `β` is the bias strength (default 10.0).

The bias is computed from a **detached** copy of the current-step routing
assignments (shifted by one position in the sequence), so it does not flow
gradients through the constraint — only through the expert computation itself.

**Implementation detail:** The window computation is vectorised using a
cumulative sum over the one-hot expert assignment tensor, avoiding any Python
loop over the time dimension. See `model.py: hard_window_bias`.

**Key hyperparameters:**
- `--hard_window W` — window size in tokens (sweep: 2, 4, 8).
- `--hard_bias β` — logit bonus (default 10.0; large enough to dominate but
  not hard-mask).

**CLI:**
```bash
uv run python train.py --variant hard --hard_window 4 --model small
```

**Expected behaviour:** Aggressive switch rate reduction (can reach < 0.20
at W=8), but perplexity cost is higher than soft at equivalent locality.
The hard constraint does not allow the router to override locality even when
the language structure demands a genuine expert change.

**Difference from soft:** Soft learns a preference for locality; hard enforces
it mechanically. Soft is more flexible and typically achieves a better
PPL/switch-rate trade-off.

---

## Variant 4 — `remoe`

**What it is:** A simulation of the ReMoE baseline. Trains the full model as
a standard MoE (Phase 1), then freezes all parameters except the gate
(router) linear layers and fine-tunes those with the soft consistency loss
(Phase 2).

This isolates how much locality improvement is achievable when intervening
post-hoc on a converged model, as opposed to baking it in from the start
(the `soft` variant).

**Phase 1 — Baseline training:**
```
L = L_lm  +  α · L_balance        (all parameters, full max_steps)
```

**Phase 2 — Gate fine-tuning:**
```
L = L_lm  +  α · L_balance  +  λ · L_consist
```
Only `gate.weight` in each MoE layer has `requires_grad = True`. All
attention, embedding, expert FFN, and LayerNorm parameters are frozen.

Fine-tune duration: 10% of `max_steps` (controlled by
`remoe_finetune_ratio`, default 0.10). Learning rate is reduced to 1e-4.

**CLI:**
```bash
uv run python train.py --variant remoe --lam 0.1 --model small
```

**What it tells you:** If `remoe` matches `soft` on switch rate and PPL, then
there is no benefit to training-time integration — post-hoc fine-tuning is
sufficient. If `soft` wins, that is the paper's core claim.

**Expected behaviour:** Phase 2 reduces switch rate from baseline levels but
does not reach the same locality as `soft` at equal λ, because the expert
weights have already learned to ignore routing locality.

---

## Variant 5 — `oracle`

**What it is:** A simplified reimplementation of Oracle-MoE (ICML 2025).
Instead of using the token's hidden state `h_t` as the router input, it uses
the pre-projection attended values `a_t` from the preceding attention layer.

**Router input change:**
```
Standard:  logits_t = gate( h_t )         h_t ∈ R^C  (FFN input)
Oracle:    logits_t = gate( a_t )         a_t ∈ R^C  (pre-projection attn output)
```

`a_t` is the weighted sum of value vectors from multi-head attention, before
the output projection. It is more temporally stable than `h_t` because it
aggregates information over the entire context via the attention mechanism,
smoothing out token-level fluctuations.

**No auxiliary loss change:** Oracle uses the same `L_balance`-only objective
as the baseline. Locality is an emergent property of the more stable routing
input, not an explicit penalty.

**Implementation:** `CausalSelfAttention` stores `self._attn_output` (the
pre-projection values, detached) after each forward pass. `MoELayer` reads
this via the `oracle_input` argument. Enabled by setting
`router_type="oracle"` in `ModelConfig`.

**CLI:**
```bash
uv run python train.py --variant oracle --model small
```

**What it tells you:** Oracle is the architectural comparator. If `soft`
matches Oracle on switch rate without any architectural change, that is the
paper's second key claim. If Oracle wins significantly, it motivates combining
both approaches (future work).

**Caveat:** This is a simplification. The original Oracle-MoE uses a learned
projection into a compact "oracle space" and a more complex routing
architecture. Our version demonstrates the principle without a full
reimplementation.

---

## Comparison Summary

| Variant | Training phase | Arch change | Extra loss | Locality mechanism |
|---------|---------------|------------|------------|-------------------|
| `baseline` | from scratch | no | — | none |
| `soft` | from scratch | no | L_consist (L2) | penalise distribution drift |
| `hard` | from scratch | no | — | logit bias toward recent experts |
| `remoe` | post-hoc fine-tune | no | L_consist (L2) | gate-only fine-tuning |
| `oracle` | from scratch | yes (router input) | — | stable routing input space |

---

## Ablation Checklist

Before finalising paper numbers, verify:

- [ ] Lambda sweep done on small model (5 values of λ)
- [ ] Hard window sweep done on small model (W ∈ {2, 4, 8})
- [ ] Best λ and W confirmed before running medium model
- [ ] Per-layer switch rates logged for all variants (in results JSON)
- [ ] LRU cache hit rate reported at cache_size=2 for all variants
- [ ] ReMoE Phase 1 checkpoint saved separately for inspection
- [ ] Oracle router type confirmed via `model.cfg.router_type == "oracle"` in results
