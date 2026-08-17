"""
MoE Transformer — supports standard and oracle (attention-space) routing.

Notation matching the paper:
  g_t  — router probability vector for token t  [E]
  e_t  — top-k expert index vector for token t  [top_k]
  h_t  — token hidden state                     [C]
  a_t  — attention output (pre-projection)      [C]  (Oracle-MoE input)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Optional, Tuple

from config import ModelConfig


# --------------------------------------------------------------------------- #
# Building blocks                                                              #
# --------------------------------------------------------------------------- #

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head

        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size))
            .view(1, 1, cfg.block_size, cfg.block_size),
        )
        # Stored after each forward; used as Oracle-MoE router input
        self._attn_output: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # [B,H,T,D]
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale              # [B,H,T,T]
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)

        # Weighted sum of values — shape [B,H,T,D] → [B,T,C]
        y_heads = att @ v                                     # [B,H,T,D]
        y = y_heads.transpose(1, 2).contiguous().view(B, T, C)

        # Store pre-projection attended values for Oracle-MoE (detached; no grad)
        self._attn_output = y.detach()

        y = self.resid_drop(self.c_proj(y))
        return y


class Expert(nn.Module):
    def __init__(self, n_embd: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# Hard-window logit bias (vectorised over batch)                               #
# --------------------------------------------------------------------------- #

def hard_window_bias(
    logits: torch.Tensor,
    topk_idx: torch.Tensor,
    window: int,
    bias: float,
) -> torch.Tensor:
    """
    For each token t, add `bias` to experts that appeared in top-k routing
    of tokens [t-W, …, t-1].  Computed purely from detached assignments
    so it does not interfere with the router's gradient.

    logits   : [B, T, E]
    topk_idx : [B, T, top_k]   (detached)
    Returns  : [B, T, E]
    """
    B, T, E = logits.shape

    # One-hot over experts: [B, T, E]  (1 if that expert is in top-k for token t)
    oh = torch.zeros(B, T, E, device=logits.device, dtype=logits.dtype)
    oh.scatter_(2, topk_idx.detach().long(), 1.0)

    # Shift right by 1: position t now contains what was at t-1
    # F.pad pads dimension 1 (time) on the left with `window` zeros, take first T
    oh_shifted = F.pad(oh, (0, 0, 1, 0))[:, :T, :]          # [B, T, E]

    # Cumulative sum over time
    cum = oh_shifted.cumsum(dim=1)                           # [B, T, E]

    # Window sum = cum[t] - cum[t-W]
    cum_delayed = F.pad(cum, (0, 0, window, 0))[:, :T, :]   # [B, T, E]
    win_sum = cum - cum_delayed                              # [B, T, E]

    # Binary mask: was this expert used in the past W tokens?
    recently_used = (win_sum > 0).to(logits.dtype)           # [B, T, E]

    return logits + recently_used * bias


# --------------------------------------------------------------------------- #
# MoE layer                                                                   #
# --------------------------------------------------------------------------- #

class MoELayer(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_experts: Optional[nn.ModuleList] = None):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router_type = cfg.router_type

        # shared_experts is not None  ->  universal expert pool (Appendix C):
        # every layer draws from the SAME expert weight tensors, so routing
        # consistently to expert i at consecutive layers avoids a real
        # memory reload. Each layer still has its own gate below, since the
        # routing *decision* is layer-specific even when the expert pool is
        # shared.
        if shared_experts is not None:
            self.experts = shared_experts
        else:
            self.experts = nn.ModuleList([
                Expert(cfg.n_embd, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_experts)
            ])
        # Router gate: maps [B, T, C] → [B, T, E]
        self.gate = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        oracle_input: Optional[torch.Tensor] = None,
        hard_window: int = 0,
        hard_bias: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            out          : [B, T, C]   MoE output
            router_probs : [B, T, E]   softmax gate probabilities (used for L_consist)
            router_logits: [B, T, E]   raw logits (used for L_balance)
            topk_idx     : [B, T, top_k] expert assignments (used for metrics)
        """
        B, T, C = x.shape

        # --- router input ---
        router_in = oracle_input if (self.router_type == "oracle" and oracle_input is not None) else x

        # --- logits → soft probabilities ---
        router_logits = self.gate(router_in)                 # [B, T, E]

        # Initial top-k (unbiased) for computing hard window bias
        router_probs_init = F.softmax(router_logits, dim=-1)
        topk_w_init, topk_idx_init = torch.topk(router_probs_init, self.top_k, dim=-1)

        # --- optional hard window bias ---
        if hard_window > 0 and hard_bias > 0.0:
            router_logits = hard_window_bias(router_logits, topk_idx_init, hard_window, hard_bias)

        router_probs = F.softmax(router_logits, dim=-1)      # [B, T, E]

        # --- top-k routing ---
        topk_weight, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)
        # Renormalise so weights within a token sum to 1
        topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True)  # [B, T, top_k]

        # --- expert computation ---
        x_flat = x.view(B * T, C)
        out_flat = torch.zeros_like(x_flat)

        topk_idx_flat = topk_idx.view(B * T, self.top_k)    # [B*T, top_k]
        topk_w_flat = topk_weight.view(B * T, self.top_k)   # [B*T, top_k]

        for e in range(self.n_experts):
            slot_mask = (topk_idx_flat == e)                 # [B*T, top_k]
            token_mask = slot_mask.any(dim=-1)               # [B*T]
            if not token_mask.any():
                continue
            # Weight for this expert per token (sum of matching slots)
            w = (topk_w_flat * slot_mask.float()).sum(dim=-1)  # [B*T]
            expert_out = self.experts[e](x_flat[token_mask])
            out_flat[token_mask] += w[token_mask].unsqueeze(-1) * expert_out

        out = out_flat.view(B, T, C)
        return out, router_probs, router_logits, topk_idx


# --------------------------------------------------------------------------- #
# Transformer block                                                            #
# --------------------------------------------------------------------------- #

class MoEBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_experts: Optional[nn.ModuleList] = None):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.moe = MoELayer(cfg, shared_experts=shared_experts)

    def forward(
        self,
        x: torch.Tensor,
        hard_window: int = 0,
        hard_bias: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x))
        oracle_in = self.attn._attn_output          # pre-projection attended values
        moe_out, r_probs, r_logits, topk_idx = self.moe(
            self.ln2(x), oracle_input=oracle_in,
            hard_window=hard_window, hard_bias=hard_bias,
        )
        x = x + moe_out
        return x, r_probs, r_logits, topk_idx


# --------------------------------------------------------------------------- #
# Full model                                                                   #
# --------------------------------------------------------------------------- #

class MoETransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # Universal expert pool (Appendix C, "cross_layer" variant): all
        # layers share one set of N expert weight tensors instead of each
        # layer owning its own. Built once here so it is registered exactly
        # once in the parameter tree.
        shared_experts = None
        if cfg.share_experts_across_layers:
            shared_experts = nn.ModuleList([
                Expert(cfg.n_embd, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_experts)
            ])

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([
                MoEBlock(cfg, shared_experts=shared_experts) for _ in range(cfg.n_layer)
            ]),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: share token embedding and output projection
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*n_layer) (GPT-2 style)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        hard_window: int = 0,
        hard_bias: float = 0.0,
    ):
        """
        Returns:
            logits        : [B, T, vocab]
            lm_loss       : scalar (None if targets is None)
            router_probs  : list of [B, T, E], one per layer
            router_logits : list of [B, T, E], one per layer
            topk_idx      : list of [B, T, top_k], one per layer
        """
        B, T = idx.shape
        device = idx.device
        assert T <= self.cfg.block_size, f"Sequence length {T} > block_size {self.cfg.block_size}"

        pos = torch.arange(T, device=device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        all_r_probs, all_r_logits, all_topk_idx = [], [], []
        for block in self.transformer.h:
            x, r_probs, r_logits, topk_idx = block(x, hard_window=hard_window, hard_bias=hard_bias)
            all_r_probs.append(r_probs)
            all_r_logits.append(r_logits)
            all_topk_idx.append(topk_idx)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        lm_loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, lm_loss, all_r_probs, all_r_logits, all_topk_idx

    # --- utility ----------------------------------------------------------- #

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def gate_parameters(self) -> List[nn.Parameter]:
        """Return only the router/gate parameters (for ReMoE fine-tuning)."""
        params = []
        for block in self.transformer.h:
            params.extend(block.moe.gate.parameters())
        return params
