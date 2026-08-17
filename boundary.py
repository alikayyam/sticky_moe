"""
Boundary-token detection for the boundary-aware consistency loss.

Motivation (paper Discussion / Limitations): the soft consistency loss
penalises every expert switch uniformly, including switches that occur at a
natural semantic boundary (sentence end, paragraph break) where a routing
change is expected and should not be discouraged. This module builds a
per-vocabulary lookup table flagging which GPT-2 BPE token ids, once decoded,
end a sentence or line -- so the training loop can exempt those transitions
from the consistency penalty.
"""
from pathlib import Path

import torch

_BOUNDARY_ENDINGS = (".", "!", "?")


def build_boundary_mask_table(tokenizer, vocab_size: int) -> torch.Tensor:
    """Decode every token id once and flag sentence/line-ending tokens."""
    flags = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        text = tokenizer.decode([tid])
        if "\n" in text:
            flags[tid] = True
            continue
        stripped = text.strip()
        if stripped and stripped.endswith(_BOUNDARY_ENDINGS):
            flags[tid] = True
    return flags


def get_boundary_mask_table(vocab_size: int, cache_dir: str = ".") -> torch.Tensor:
    """Load the cached per-vocab boundary flag table, building it if absent."""
    cache_path = Path(cache_dir) / f"boundary_table_v{vocab_size}.pt"
    if cache_path.exists():
        return torch.load(cache_path, weights_only=True)

    from transformers import GPT2Tokenizer
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    table = build_boundary_mask_table(tok, vocab_size)
    torch.save(table, cache_path)
    return table


def token_ids_to_boundary_mask(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """
    x     : [B, T] input token ids
    table : [vocab_size] bool, from get_boundary_mask_table

    Returns [B, T-1] bool. Entry i is True when token x[:, i] ends a sentence
    or line, meaning the transition from position i to i+1 should be exempt
    from the consistency penalty.
    """
    table = table.to(x.device)
    is_boundary = table[x]      # [B, T]
    return is_boundary[:, :-1]  # transition i is anchored at token i
