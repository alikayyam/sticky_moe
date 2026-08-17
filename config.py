"""
Model and training configuration dataclasses.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int = 50257       # GPT-2 BPE vocabulary
    block_size: int = 256         # sequence length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    d_ff: int = 512               # hidden dim inside each expert FFN
    n_experts: int = 4
    top_k: int = 2
    dropout: float = 0.0
    # "standard" uses token hidden state as router input
    # "oracle"   uses attention output (pre-projection) as router input
    router_type: str = "standard"
    # Universal expert pool (Appendix C / "cross_layer" variant): every layer
    # draws from the same N expert weight tensors instead of owning its own.
    share_experts_across_layers: bool = False


@dataclass
class TrainingConfig:
    # --- variant ---
    # "baseline"  : load-balance loss only
    # "soft"      : + soft L2 consistency loss (lambda * L_consist)
    # "hard"      : hard window logit bias (no extra loss term)
    # "soft_hard" : soft chain loss + anchor window loss (alpha * L_hard)
    # "remoe"     : train baseline, then fine-tune only gate params with soft loss
    # "oracle"    : baseline training but model uses oracle router type
    variant: str = "baseline"

    # --- data ---
    # "wikitext2" or "tinystories" (see data.py / download_tinystories.py)
    dataset: str = "wikitext2"

    # --- optimiser ---
    max_steps: int = 10_000
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 500
    betas: tuple = (0.9, 0.95)

    # --- loss coefficients ---
    load_balance_coef: float = 0.01   # mu     (load-balance auxiliary loss)
    consistency_coef: float = 0.1     # lambda (soft chain consistency loss)
    hard_window: int = 4              # W      (hard window size in tokens)
    hard_bias: float = 10.0           # logit bonus for recently used experts (hard variant)
    anchor_coef: float = 0.1          # alpha  (anchor consistency loss, soft_hard variant)
    cross_layer_coef: float = 0.1     # gamma  (cross-layer consistency loss, cross_layer variant)
    boundary_aware: bool = False      # exempt sentence/line-boundary transitions from L_consist

    # --- ReMoE fine-tune phase ---
    # Applied after main training; fine-tunes only gate (router) params
    remoe_finetune_ratio: float = 0.10   # fraction of max_steps to fine-tune
    remoe_lr: float = 1e-4

    # --- logging / checkpointing ---
    eval_interval: int = 500
    log_interval: int = 50
    out_dir: str = "out"
    run_name: str = ""              # auto-set from variant + model_size if empty
    seed: int = 42

    # --- device ---
    device: str = "cuda"            # falls back to cpu if cuda unavailable


# --------------------------------------------------------------------------- #
# Preset model sizes                                                           #
# --------------------------------------------------------------------------- #

SMALL = ModelConfig(
    n_embd=128, n_layer=4, n_head=4,
    n_experts=4, d_ff=512, block_size=256,
)
# Approx params (with weight tying):
#   embed: 50257*128 = 6.4M   attn: 4*(4*128^2) = 0.26M
#   MoE:   4 layers * 4 experts * 2*(128*512) = 2.1M
#   Total ~ 8.8M (embedding-dominated)

MEDIUM = ModelConfig(
    n_embd=256, n_layer=4, n_head=8,
    n_experts=4, d_ff=1024, block_size=256,
)
# Approx params (with weight tying):
#   embed: 50257*256 = 12.9M  attn: 4*(4*256^2) = 1.05M
#   MoE:   4 layers * 4 experts * 2*(256*1024) = 8.4M
#   Total ~ 22.3M

LARGE = ModelConfig(
    n_embd=512, n_layer=8, n_head=8,
    n_experts=8, d_ff=2048, block_size=256,
)
# Approx params (with weight tying):
#   embed: 50257*512  = 25.7M   attn: 8*(4*512^2)        = 8.4M
#   MoE:   8 layers * 8 experts * 2*(512*2048)           = 134M
#   Total ~ 168M -- fits a single 16-24GB GPU; scale d_ff/n_layer up further
#   for a ~300M-500M "xlarge" run if more VRAM/time is available.

XLARGE = ModelConfig(
    n_embd=768, n_layer=8, n_head=12,
    n_experts=8, d_ff=2560, block_size=256,
)
# Approx params (with weight tying):
#   embed: 50257*768 = 38.6M   attn: 8*(4*768^2) = 18.9M
#   MoE:   8 layers * 8 experts * 2*(768*2560)   = 251.9M
#   Total ~ 309.4M

MODEL_SIZES = {"small": SMALL, "medium": MEDIUM, "large": LARGE, "xlarge": XLARGE}
