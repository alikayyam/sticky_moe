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
from typing import List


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


def compute_total_loss(
    lm_loss: torch.Tensor,
    router_probs_list: List[torch.Tensor],
    router_logits_list: List[torch.Tensor],
    n_experts: int,
    load_balance_coef: float,
    consistency_coef: float,
) -> torch.Tensor:
    """
    Combine LM loss with auxiliary terms.

    consistency_coef == 0  →  no consistency term (baseline / oracle / hard variants)
    load_balance_coef == 0 →  no load balance term (not recommended)
    """
    loss = lm_loss

    if load_balance_coef > 0:
        loss = loss + load_balance_coef * load_balance_loss(router_logits_list, n_experts)

    if consistency_coef > 0:
        loss = loss + consistency_coef * soft_consistency_loss(router_probs_list)

    return loss
