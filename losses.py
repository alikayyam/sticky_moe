"""
Loss functions for sticky-routing MoE training.

Three terms combine into the total training objective:

    L_total = L_lm  +  alpha * L_balance  +  lambda * L_consist

L_lm      — standard cross-entropy language model loss
L_balance — Switch-Transformer load-balancing auxiliary loss
L_consist — soft L2 consistency loss penalising expert switching (Eq. 2 in paper)

The hard-window variant modifies router logits inside the model forward pass
(see model.py: hard_window_bias) so it contributes no separate loss term here.
"""
import torch
import torch.nn.functional as F
from typing import List, Optional


def load_balance_loss(
    router_logits_list: List[torch.Tensor],
    n_experts: int,
) -> torch.Tensor:
    """
    Switch Transformer auxiliary loss.  For each layer:

        L_balance = E * sum_i ( f_i * p_i )

    where
        f_i  = fraction of tokens whose argmax gate is expert i
        p_i  = mean gate probability assigned to expert i

    Averaged over layers.

    router_logits_list : list of [B, T, E] raw gate logits, one per layer
    """
    device = router_logits_list[0].device
    total = torch.zeros(1, device=device)

    for logits in router_logits_list:
        B, T, E = logits.shape
        probs = F.softmax(logits, dim=-1)           # [B, T, E]

        # f_i: token fraction routed to each expert by argmax
        assignments = probs.argmax(dim=-1).view(-1)  # [B*T]
        f = torch.zeros(E, device=device)
        for e in range(E):
            f[e] = (assignments == e).float().mean()

        # p_i: mean probability
        p = probs.mean(dim=(0, 1))                   # [E]

        total = total + E * (f * p).sum()

    return total / len(router_logits_list)


def soft_consistency_loss(
    router_probs_list: List[torch.Tensor],
) -> torch.Tensor:
    """
    Soft L2 consistency loss (Eq. 2):

        L_consist = (1 / (B*(T-1)*L)) * sum_{b,t,l} || g_{b,t}^l - g_{b,t-1}^l ||_2^2

    Penalises routing-distribution drift between consecutive tokens within a
    sequence.  Does NOT penalise across sequence boundaries because each batch
    element is an independent fixed-length chunk.

    router_probs_list : list of [B, T, E] softmax gate probs, one per layer
    """
    device = router_probs_list[0].device
    total = torch.zeros(1, device=device)

    for probs in router_probs_list:
        # probs : [B, T, E]
        diff = probs[:, 1:, :] - probs[:, :-1, :]   # [B, T-1, E]
        # Sum squared diff over expert dim, mean over batch and time
        total = total + (diff ** 2).sum(dim=-1).mean()

    return total / len(router_probs_list)


def soft_consistency_loss_boundary_aware(
    router_probs_list: List[torch.Tensor],
    boundary_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Boundary-aware variant of soft_consistency_loss (paper Limitations):
    exempts transitions that cross a sentence/line boundary from the penalty,
    since a routing change right after a semantic boundary is expected rather
    than a locality failure.

    router_probs_list : list of [B, T, E] softmax gate probs, one per layer
    boundary_mask      : [B, T-1] bool, True where the transition t->t+1
                         should be EXEMPT from the penalty (see boundary.py)
    """
    device = router_probs_list[0].device
    keep = (~boundary_mask).float()               # [B, T-1]: 1 where still penalised
    denom = keep.sum().clamp(min=1.0)
    total = torch.zeros(1, device=device)

    for probs in router_probs_list:
        diff = probs[:, 1:, :] - probs[:, :-1, :]  # [B, T-1, E]
        sq = (diff ** 2).sum(dim=-1)               # [B, T-1]
        total = total + (sq * keep).sum() / denom

    return total / len(router_probs_list)


def cross_layer_consistency_loss(
    router_probs_list: List[torch.Tensor],
) -> torch.Tensor:
    """
    Cross-layer consistency loss (Appendix C, Eq. L_cross): penalises routing
    drift between consecutive layers for the SAME token, targeting the
    single-token decode access pattern rather than the prefill/batched-decode
    pattern that L_consist targets.

    This loss is well-defined for any MoE, but only translates into a real
    cache benefit when experts are shared across layers
    (ModelConfig.share_experts_across_layers=True) -- see model.py.

    router_probs_list : list of [B, T, E] softmax gate probs, one per layer
    """
    device = router_probs_list[0].device
    total = torch.zeros(1, device=device)
    n_pairs = len(router_probs_list) - 1
    if n_pairs <= 0:
        return total

    for l in range(n_pairs):
        diff = router_probs_list[l + 1] - router_probs_list[l]  # [B, T, E]
        total = total + (diff ** 2).sum(dim=-1).mean()

    return total / n_pairs


def anchor_consistency_loss(
    router_probs_list: List[torch.Tensor],
    window: int,
) -> torch.Tensor:
    """
    Anchor constraint loss (Eq. hard_loss in paper).

    Partition [0, T) into non-overlapping windows of W tokens.
    The first token of each window (s = floor(t/W)*W) is the anchor.
    Every subsequent token t in the window is penalised:

        L_hard^(t) = (t - s) / W * || g_t - g_s ||_2^2

    The linear ramp preserves flexibility early in the window and enforces
    commitment by the end.  Anchor tokens contribute zero via ramp = 0.

    Averaged over all tokens, batch elements, and layers.
    """
    device = router_probs_list[0].device
    total = torch.zeros(1, device=device)

    for probs in router_probs_list:
        B, T, E = probs.shape
        t_idx = torch.arange(T, device=device)
        pos_in_window = t_idx % window           # [T]  0 at anchors
        anchor_idx = t_idx - pos_in_window       # [T]  floor(t/W)*W

        anchor_probs = probs[:, anchor_idx, :]   # [B, T, E]

        # ramp: 0 at anchor, (W-1)/W at last token of window
        ramp = (pos_in_window.float() / window)  # [T]

        diff_sq = (probs - anchor_probs).pow(2).sum(dim=-1)  # [B, T]
        total = total + (ramp * diff_sq).mean()

    return total / len(router_probs_list)


def compute_total_loss(
    lm_loss: torch.Tensor,
    router_probs_list: List[torch.Tensor],
    router_logits_list: List[torch.Tensor],
    n_experts: int,
    load_balance_coef: float,
    consistency_coef: float,
    anchor_coef: float = 0.0,
    anchor_window: int = 4,
    boundary_mask: Optional[torch.Tensor] = None,
    cross_layer_coef: float = 0.0,
) -> torch.Tensor:
    """
    Combine LM loss with auxiliary terms.

    consistency_coef == 0  →  no soft chain-consistency term
    anchor_coef == 0       →  no anchor-window term
    load_balance_coef == 0 →  no load balance term (not recommended)
    boundary_mask is not None → soft chain-consistency term exempts
        boundary transitions (see boundary.py)
    cross_layer_coef > 0    →  + cross-layer consistency term (Appendix C)
    """
    loss = lm_loss

    if load_balance_coef > 0:
        loss = loss + load_balance_coef * load_balance_loss(router_logits_list, n_experts)

    if consistency_coef > 0:
        if boundary_mask is not None:
            loss = loss + consistency_coef * soft_consistency_loss_boundary_aware(
                router_probs_list, boundary_mask
            )
        else:
            loss = loss + consistency_coef * soft_consistency_loss(router_probs_list)

    if anchor_coef > 0:
        loss = loss + anchor_coef * anchor_consistency_loss(router_probs_list, anchor_window)

    if cross_layer_coef > 0:
        loss = loss + cross_layer_coef * cross_layer_consistency_loss(router_probs_list)

    return loss
