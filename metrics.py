"""
Evaluation metrics for sticky-routing MoE experiments.

All functions accept raw topk_idx tensors collected during a full evaluation
pass over the validation set and return scalar Python floats.

Metrics:
    switch_rate        — fraction of consecutive token pairs that differ in
                         their top-1 expert assignment
    utilisation_entropy — Shannon entropy of the aggregate expert usage
                          distribution (higher = more uniform)
    lru_cache_hit_rate  — fraction of expert lookups that hit a simulated
                          LRU cache of capacity C (default 2)
    per_layer_switch_rate — dict mapping layer index → switch rate
"""
import math
from collections import deque
from typing import Dict, List, Tuple

import torch


# --------------------------------------------------------------------------- #
# Core metrics                                                                 #
# --------------------------------------------------------------------------- #

def switch_rate(topk_idx_list: List[torch.Tensor]) -> float:
    """
    Mean fraction of consecutive (t, t+1) token pairs where the top-1 expert
    assignment changes.

    topk_idx_list : list of [B, T, top_k] tensors, one per layer
    Returns       : float in [0, 1]
    """
    total_switches = 0.0
    total_pairs = 0.0

    for topk in topk_idx_list:
        # top-1 expert assignment
        top1 = topk[:, :, 0]                        # [B, T]
        switches = (top1[:, 1:] != top1[:, :-1]).float()  # [B, T-1]
        total_switches += switches.sum().item()
        total_pairs += switches.numel()

    return total_switches / total_pairs if total_pairs > 0 else 0.0


def per_layer_switch_rate(topk_idx_list: List[torch.Tensor]) -> Dict[int, float]:
    """Switch rate computed separately for each MoE layer."""
    result = {}
    for layer_idx, topk in enumerate(topk_idx_list):
        top1 = topk[:, :, 0]
        switches = (top1[:, 1:] != top1[:, :-1]).float()
        result[layer_idx] = switches.mean().item()
    return result


def cross_layer_switch_rate(topk_idx_list: List[torch.Tensor]) -> float:
    """
    Fraction of consecutive-layer, same-token pairs where the top-1 expert
    index changes -- the decode-time analogue of switch_rate (Appendix C).

    Only a meaningful cache-cost proxy when experts are shared across layers
    (ModelConfig.share_experts_across_layers=True): otherwise expert index i
    at layer l and layer l+1 are different weight tensors regardless of
    whether the index matches, so a "non-switch" would not avoid a real load.

    topk_idx_list : list of [B, T, top_k] tensors, one per layer
    Returns       : float in [0, 1]
    """
    if len(topk_idx_list) < 2:
        return 0.0

    total_switches = 0.0
    total_pairs = 0.0
    for l in range(len(topk_idx_list) - 1):
        top1_l = topk_idx_list[l][:, :, 0]
        top1_l1 = topk_idx_list[l + 1][:, :, 0]
        switches = (top1_l != top1_l1).float()
        total_switches += switches.sum().item()
        total_pairs += switches.numel()

    return total_switches / total_pairs if total_pairs > 0 else 0.0


def utilisation_entropy(topk_idx_list: List[torch.Tensor], n_experts: int) -> float:
    """
    Shannon entropy of the empirical expert usage distribution (averaged over layers).

    A uniform distribution yields log2(n_experts) bits (maximum entropy).
    Expert collapse yields 0 bits.

    Returns entropy in bits.
    """
    total_entropy = 0.0

    for topk in topk_idx_list:
        # Flatten all expert assignments (top-k slots)
        flat = topk.reshape(-1).cpu()
        counts = torch.bincount(flat, minlength=n_experts).float()
        probs = counts / counts.sum()
        # Avoid log(0)
        probs_clamped = probs.clamp(min=1e-10)
        entropy = -(probs_clamped * torch.log2(probs_clamped)).sum().item()
        total_entropy += entropy

    return total_entropy / len(topk_idx_list)


def lru_cache_hit_rate(
    topk_idx_list: List[torch.Tensor],
    cache_size: int = 2,
) -> float:
    """
    Simulate a per-sequence LRU cache of `cache_size` expert slots.
    Counts a hit when the top-1 expert for token t is already in the cache.

    This converts switch_rate (a relative measure) into an absolute latency
    proxy: each miss represents an expert weight load from DRAM.

    topk_idx_list : list of [B, T, top_k] tensors, one per layer
    cache_size    : number of expert weight sets that fit in fast memory
    Returns       : float in [0, 1]
    """
    total_hits = 0
    total_accesses = 0

    for topk in topk_idx_list:
        B, T, _ = topk.shape
        top1 = topk[:, :, 0].cpu().tolist()  # [B][T]

        for b in range(B):
            cache: deque = deque(maxlen=cache_size)
            for t in range(T):
                expert = top1[b][t]
                if expert in cache:
                    total_hits += 1
                    # Move to most-recently-used position
                    cache.remove(expert)
                    cache.append(expert)
                else:
                    cache.append(expert)
                total_accesses += 1

    return total_hits / total_accesses if total_accesses > 0 else 0.0


# --------------------------------------------------------------------------- #
# Accumulator for multi-batch evaluation                                       #
# --------------------------------------------------------------------------- #

class MetricsAccumulator:
    """
    Collects topk_idx tensors from multiple evaluation batches then computes
    all metrics at once.  Keeps data on CPU to avoid OOM on long eval sets.

    Usage:
        acc = MetricsAccumulator(n_experts, n_layers)
        for batch in eval_loader:
            _, _, _, _, topk_idx_list = model(batch)
            acc.update(topk_idx_list)
        results = acc.compute()
    """

    def __init__(self, n_experts: int, n_layers: int):
        self.n_experts = n_experts
        self.n_layers = n_layers
        # Each element: list of [B, T, top_k] on CPU, one per batch
        self._batches: List[List[torch.Tensor]] = []

    def update(self, topk_idx_list: List[torch.Tensor]):
        self._batches.append([t.cpu() for t in topk_idx_list])

    def compute(self) -> Dict:
        """Returns a dict of all metrics."""
        if not self._batches:
            return {}

        # Merge batches along the batch dimension per layer
        merged: List[torch.Tensor] = []
        for layer_idx in range(self.n_layers):
            layer_batches = [b[layer_idx] for b in self._batches]
            merged.append(torch.cat(layer_batches, dim=0))  # [total_B, T, top_k]

        sr = switch_rate(merged)
        ue = utilisation_entropy(merged, self.n_experts)
        chr_ = lru_cache_hit_rate(merged, cache_size=2)
        per_layer = per_layer_switch_rate(merged)
        cross_sr = cross_layer_switch_rate(merged)

        return {
            "switch_rate": sr,
            "utilisation_entropy": ue,
            "lru_cache_hit_rate": chr_,
            "per_layer_switch_rate": per_layer,
            "cross_layer_switch_rate": cross_sr,
        }
