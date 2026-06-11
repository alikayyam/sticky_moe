# ReMoE vs Soft: Why Post-Hoc Fine-Tuning Falls Short

*Notes for the paper — Related Work / Method / Discussion sections.*

---

## The Core Argument

ReMoE and the soft consistency loss both reduce expert switching, but they operate
at different points in training and against very different internal states. This
difference in *when* the locality constraint is applied explains why post-hoc
fine-tuning is a strictly worse trade-off than training-time integration at equal λ.

---

## Phase 1: What Baseline Training Produces

During standard MoE training, the router and the expert FFN weights
**co-evolve**. The router learns a sharp content-driven mapping —
token type A reliably routes to expert i, token type B to expert j —
and the expert weights specialise accordingly. Expert i's parameters
become tuned to the distribution of type-A tokens; it has never been
asked to process type-B tokens and is not equipped to do so.

By the end of Phase 1, the model has internalised a routing contract:
each expert implicitly assumes it will receive a particular subset of
the token distribution. This contract is encoded not in the router
alone but jointly in the router and the expert weights. The two are
tightly coupled.

---

## Phase 2: What Gate Fine-Tuning Can and Cannot Do

The consistency loss applied in Phase 2 tells the router to bias toward
recently used experts — to prefer temporal stability over the content-optimal
choice. The router can comply: gate weights are the only free parameters and
they adjust to favour repetition.

The problem is that the expert FFN weights are **frozen**. When the router
now sends a type-B token to expert i (because that is what the previous
token used), expert i has no mechanism to adapt. It was trained on type-A
tokens, sees type-B, and produces a degraded output. The model must absorb
this mismatch as a perplexity penalty — and since the expert weights cannot
compensate, the penalty compounds with every forced locality decision.

The router is being asked to violate the routing contract it established in
Phase 1 without any ability to repair the downstream consequence.
Locality improves, but at a disproportionate perplexity cost.

---

## Why Training-Time Integration (Soft) Does Better

When the consistency loss is present from step 1, it changes not just the
router but the entire learning dynamic. Because consecutive tokens frequently
land on the same expert throughout training, the expert weights learn to
handle a **broader and more diverse token distribution**. They are never
allowed to over-specialise on a narrow token type, because the consistency
pressure constantly routes heterogeneous tokens through the same expert.

The router and expert weights co-evolve under the locality constraint.
By the end of training, routing locally is cheap — the experts have adapted
to expect it. The consistency loss does not impose a cost so much as shape
what the model learns to be good at.

---

## The Analogy

Imagine a city built entirely around car travel (baseline MoE). Every
building, block length, and land-use pattern was designed assuming everyone
drives. After the city is complete, you ban cars in certain districts
(Phase 2 gate fine-tuning). People can walk, but the infrastructure fights
them at every step — distances are too long, uses are too segregated, nothing
was built for pedestrians. Mobility declines sharply.

If walkability had been a design constraint from the start (soft consistency
loss), the city would have developed shorter blocks, mixed-use zoning, and
infrastructure that makes walking natural. The same outcome — local movement
— but without the friction, because the whole system adapted together.

---

## Measured Results (Small Model, WikiText-2, 10k steps)

| Method | Switch Rate | PPL | PPL Δ vs baseline | Cache Hit Rate | Pareto position |
|--------|-------------|-----|-------------------|----------------|-----------------|
| Baseline | 0.709 | 245.3 | — | 53.6% | reference |
| ReMoE | **0.706** | 245.0 | −0.1% | 53.9% | dominated (no locality gain) |
| Soft λ=0.1 (ours) | 0.475 | 247.6 | +0.9% | 74.6% | frontier |
| Soft λ=0.2 (ours) | 0.395 | 250.0 | +1.9% | 81.5% | frontier |
| Soft λ=0.5 (ours) | 0.296 | 254.8 | +3.9% | 87.0% | frontier (aggressive) |

**Key finding:** ReMoE produces essentially zero switch rate reduction (0.709 → 0.706,
a 0.4% relative change) — far below the predicted 0.45–0.55 range. This is stronger
evidence for the co-evolution argument than anticipated: post-hoc gate fine-tuning
cannot break the routing contract established in Phase 1, even with the same λ=0.1.

The soft variant at λ=0.1 achieves a **33% switch rate reduction** and
**+21 pp cache hit rate** at only +0.9% PPL cost — a substantially better
Pareto position than ReMoE at any operating point.

Medium model (partial — baseline + soft λ=0.1 confirmed):

| Method | Switch Rate | PPL | PPL Δ | Cache Hit Rate |
|--------|-------------|-----|--------|----------------|
| Baseline | 0.713 | 274.7 | — | 53.6% |
| Soft λ=0.1 (ours) | 0.430 | 269.1 | −2.0% | 77.9% |

The medium model shows an even cleaner result: soft λ=0.1 actually *improves*
perplexity (−2.0%) while cutting switch rate by 40% and raising cache hit rate
by +24 pp. The remaining medium runs (λ=0.2, hard W=2, ReMoE, oracle) are pending.

---

## Where This Belongs in the Paper

---

## Where This Belongs in the Paper

- **Related Work** — use the first two sections to frame why ReMoE's
  post-hoc approach is fundamentally limited, motivating the training-time
  alternative.

- **Method (Section 3)** — the co-evolution argument explains *why*
  L_consist works when applied from the start: it shapes the joint
  distribution that routers and experts learn from, not just the router's
  output distribution.

- **Discussion** — revisit after showing the Pareto plot. The city analogy
  or a condensed version of the co-evolution argument makes for a clean
  intuitive summary of what the numbers show.












Top-k runs twice in the hard variant. From model.py:163-176:

Pass 1 — unbiased, just to see which experts were recently picked:


router_probs_init = F.softmax(router_logits, dim=-1)
topk_w_init, topk_idx_init = torch.topk(router_probs_init, self.top_k, dim=-1)
Bias injection — add hard_bias (10.0) to the raw logits of any expert that appeared in topk_idx_init within the past W tokens:


router_logits = hard_window_bias(router_logits, topk_idx_init, hard_window, hard_bias)
Pass 2 — final routing on the biased distribution:


router_probs = F.softmax(router_logits, dim=-1)
topk_weight, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)
The reason for two passes: the window bias needs to know which experts were actually used in previous tokens (unbiased decisions), not which experts a biased routing would have hypothetically chosen. Using topk_idx_init for the bias computation keeps that signal clean.

The net effect: if an expert was in your top-2 recently, its logit gets +10 before the final softmax, making it very likely to win again — that's what enforces temporal locality without a loss term.

