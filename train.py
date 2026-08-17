"""
Training script for sticky-routing MoE experiments.

Supports six variants via --variant:
  baseline  — standard MoE with load-balance loss only
  soft      — + soft L2 consistency loss (lambda controlled by --lam)
  hard      — hard-window logit bias (window W, no extra loss term)
  soft_hard — soft chain loss + anchor window loss (alpha controlled by --anchor_coef)
  remoe     — train baseline, then fine-tune only gate params with soft loss
  oracle    — architecture uses attention output as router input (no extra loss)

Usage examples:
  python train.py --variant baseline --model small --run_name bl_small
  python train.py --variant soft --lam 0.1 --model small
  python train.py --variant hard --hard_window 4 --model small
  python train.py --variant soft_hard --lam 0.1 --anchor_coef 0.1 --hard_window 4 --model small
  python train.py --variant remoe --lam 0.1 --model small
  python train.py --variant oracle --model small
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

import copy

from boundary import get_boundary_mask_table, token_ids_to_boundary_mask
from config import ModelConfig, TrainingConfig, MODEL_SIZES
from data import get_dataloaders
from losses import compute_total_loss
from metrics import MetricsAccumulator
from model import MoETransformer


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, lr: float, warmup_steps: int, max_steps: int) -> float:
    """Cosine decay with linear warmup."""
    if step < warmup_steps:
        return lr * step / warmup_steps
    if step >= max_steps:
        return lr * 0.1
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return lr * 0.1 + (lr - lr * 0.1) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: MoETransformer,
    val_loader,
    device: torch.device,
    tcfg: TrainingConfig,
    max_batches: int = 50,
) -> dict:
    """Run eval on up to max_batches batches; return loss, perplexity, and routing metrics."""
    model.eval()
    acc = MetricsAccumulator(model.cfg.n_experts, model.cfg.n_layer)
    total_loss = 0.0
    n_batches = 0

    for x, y in val_loader:
        if n_batches >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, lm_loss, _, _, topk_idx_list = model(
            x, y,
            hard_window=tcfg.hard_window if tcfg.variant == "hard" else 0,
            hard_bias=tcfg.hard_bias if tcfg.variant == "hard" else 0.0,
        )
        total_loss += lm_loss.item()
        acc.update(topk_idx_list)
        n_batches += 1

    model.train()
    mean_loss = total_loss / n_batches
    routing_metrics = acc.compute()
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss), **routing_metrics}


def save_checkpoint(model: MoETransformer, optimizer, step: int, out_dir: str, name: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ckpt = {"model": model.state_dict(), "step": step}
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    torch.save(ckpt, os.path.join(out_dir, f"{name}.pt"))


# --------------------------------------------------------------------------- #
# Training loop                                                                #
# --------------------------------------------------------------------------- #

def train_phase(
    model: MoETransformer,
    train_loader,
    val_loader,
    tcfg: TrainingConfig,
    device: torch.device,
    max_steps: int,
    lr: float,
    params,        # iterable of parameters to optimise
    consistency_coef: float,
    anchor_coef: float = 0.0,
    cross_layer_coef: float = 0.0,
    boundary_table=None,   # torch.Tensor[vocab_size] bool, or None to disable
    log_prefix: str = "",
    step_offset: int = 0,
    use_amp: bool = False,
    resume_step: int = 0,
    initial_optimizer_state: dict = None,
    ckpt_interval: int = 0,
    ckpt_path: str = None,
) -> dict:
    """
    Generic training loop used for both the main training phase and the
    ReMoE fine-tune phase.

    resume_step / initial_optimizer_state: continue an interrupted run from a
    saved (model already loaded by the caller, optimizer state passed here).
    ckpt_interval / ckpt_path: if ckpt_interval > 0, overwrite ckpt_path every
    ckpt_interval steps with {model, optimizer, step} so a crashed multi-day
    run can be resumed with --resume instead of losing all progress.

    Returns the final evaluation dict.
    """
    optimizer = torch.optim.AdamW(
        params,
        lr=lr,
        betas=tcfg.betas,
        weight_decay=tcfg.weight_decay,
    )
    if initial_optimizer_state is not None:
        optimizer.load_state_dict(initial_optimizer_state)

    amp_enabled = use_amp and device.type == "cuda"
    scaler = GradScaler(enabled=amp_enabled)

    train_iter = iter(train_loader)
    best_eval = {}
    log_loss_accum = 0.0
    t0 = time.time()

    if resume_step > 0:
        print(f"{log_prefix}resuming from step {resume_step}/{max_steps}")

    for step in range(resume_step, max_steps):
        global_step = step + step_offset

        # --- learning rate schedule ---
        current_lr = get_lr(step, lr, tcfg.warmup_steps, max_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # --- get batch (cycle through loader) ---
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        x, y = x.to(device), y.to(device)

        # --- forward ---
        hard_w = tcfg.hard_window if tcfg.variant == "hard" else 0
        hard_b = tcfg.hard_bias if tcfg.variant == "hard" else 0.0

        boundary_mask = None
        if boundary_table is not None:
            boundary_mask = token_ids_to_boundary_mask(x, boundary_table)

        with autocast(enabled=amp_enabled, dtype=torch.float16):
            _, lm_loss, r_probs, r_logits, _ = model(x, y, hard_window=hard_w, hard_bias=hard_b)

            loss = compute_total_loss(
                lm_loss=lm_loss,
                router_probs_list=r_probs,
                router_logits_list=r_logits,
                n_experts=model.cfg.n_experts,
                load_balance_coef=tcfg.load_balance_coef,
                consistency_coef=consistency_coef,
                anchor_coef=anchor_coef,
                anchor_window=tcfg.hard_window,
                boundary_mask=boundary_mask,
                cross_layer_coef=cross_layer_coef,
            )

        # --- backward ---
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        log_loss_accum += lm_loss.item()

        # --- logging ---
        if (step + 1) % tcfg.log_interval == 0:
            elapsed = time.time() - t0
            avg_loss = log_loss_accum / tcfg.log_interval
            print(
                f"{log_prefix}step {global_step:6d} | "
                f"loss {avg_loss:.4f} | ppl {math.exp(avg_loss):.2f} | "
                f"lr {current_lr:.2e} | {elapsed:.1f}s"
            )
            log_loss_accum = 0.0
            t0 = time.time()

        # --- evaluation ---
        if (step + 1) % tcfg.eval_interval == 0 or (step + 1) == max_steps:
            eval_result = evaluate(model, val_loader, device, tcfg)
            print(
                f"{log_prefix}[EVAL] step {global_step:6d} | "
                f"ppl {eval_result['perplexity']:.3f} | "
                f"switch_rate {eval_result.get('switch_rate', 0):.4f} | "
                f"cache_hit {eval_result.get('lru_cache_hit_rate', 0):.4f}"
            )
            best_eval = eval_result

        # --- periodic checkpoint (crash recovery for long unattended runs) ---
        if ckpt_interval > 0 and ckpt_path and (step + 1) % ckpt_interval == 0:
            Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1},
                ckpt_path,
            )
            print(f"{log_prefix}[CKPT] saved step {step + 1} -> {ckpt_path}")

    return best_eval


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="baseline",
                        choices=["baseline", "soft", "hard", "soft_hard", "remoe", "oracle", "cross_layer"])
    parser.add_argument("--model", type=str, default="small", choices=["small", "medium", "large", "xlarge"])
    parser.add_argument("--dataset", type=str, default="wikitext2", choices=["wikitext2", "tinystories", "slimpajama"])
    parser.add_argument("--lam", type=float, default=0.1, help="Soft chain consistency loss coefficient (lambda)")
    parser.add_argument("--anchor_coef", type=float, default=0.1, help="Anchor consistency loss coefficient (alpha)")
    parser.add_argument("--gamma", type=float, default=0.1, help="Cross-layer consistency loss coefficient (cross_layer variant)")
    parser.add_argument("--boundary_aware", action="store_true",
                        help="Exempt sentence/line-boundary transitions from the soft consistency penalty")
    parser.add_argument("--hard_window", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=10_000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--amp", action="store_true",
                        help="Enable fp16 mixed-precision training (CUDA only; no-op on CPU)")
    parser.add_argument("--eval_interval", type=int, default=None,
                        help="Override TrainingConfig.eval_interval (default 500); use a larger value for long runs")
    parser.add_argument("--log_interval", type=int, default=None,
                        help="Override TrainingConfig.log_interval (default 50)")
    parser.add_argument("--ckpt_interval", type=int, default=0,
                        help="Save a resumable checkpoint every N steps (0 = disabled, only save at the end)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from {out_dir}/{run_name}_latest.pt if it exists (single-phase variants only)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--load_balance_coef", type=float, default=0.01)
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    # --- device ---
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        try:
            torch.zeros(1).cuda()
            device = torch.device("cuda")
        except Exception:
            cc = torch.cuda.get_device_capability()
            print(
                f"WARNING: GPU SM {cc[0]}.{cc[1]} is not usable with this PyTorch build.\n"
                f"Falling back to CPU.  To fix, install a compatible wheel:\n"
                f"  uv pip install torch --index-url https://download.pytorch.org/whl/cu126"
            )
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    set_seed(args.seed)

    # --- build configs ---
    # copy.copy: MODEL_SIZES holds shared preset instances; mutating fields
    # like router_type / share_experts_across_layers below must not leak
    # into the global SMALL/MEDIUM/LARGE presets (see evaluate.py's eval_all
    # for the same precaution).
    mcfg = copy.copy(MODEL_SIZES[args.model])
    if args.variant == "oracle":
        mcfg.router_type = "oracle"
    if args.variant == "cross_layer":
        mcfg.share_experts_across_layers = True

    run_name = args.run_name or f"{args.variant}_{args.model}"
    if args.variant == "soft":
        run_name += f"_lam{args.lam}"
    if args.variant == "hard":
        run_name += f"_w{args.hard_window}"
    if args.variant == "soft_hard":
        run_name += f"_lam{args.lam}_a{args.anchor_coef}_w{args.hard_window}"
    if args.variant == "cross_layer":
        run_name += f"_gamma{args.gamma}"
    if args.boundary_aware:
        run_name += "_boundary"
    if args.dataset != "wikitext2":
        run_name += f"_{args.dataset}"

    tcfg = TrainingConfig(
        variant=args.variant,
        dataset=args.dataset,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        load_balance_coef=args.load_balance_coef,
        consistency_coef=args.lam,
        hard_window=args.hard_window,
        anchor_coef=args.anchor_coef,
        cross_layer_coef=args.gamma,
        boundary_aware=args.boundary_aware,
        out_dir=args.out_dir,
        run_name=run_name,
        seed=args.seed,
    )
    if args.eval_interval is not None:
        tcfg.eval_interval = args.eval_interval
    if args.log_interval is not None:
        tcfg.log_interval = args.log_interval

    # --- data ---
    print("Loading data...")
    train_loader, val_loader = get_dataloaders(
        block_size=mcfg.block_size,
        batch_size=tcfg.batch_size,
        dataset=tcfg.dataset,
    )

    # --- boundary-aware consistency loss lookup table (built once, cached to disk) ---
    boundary_table = None
    if args.boundary_aware and args.variant in ("soft", "soft_hard"):
        print("Building/loading boundary-token table...")
        boundary_table = get_boundary_mask_table(mcfg.vocab_size)

    # --- model ---
    model = MoETransformer(mcfg).to(device)
    n_params = model.num_parameters()
    print(f"Model: {args.model}  |  Parameters: {n_params:,}")

    # --- resume (single-phase variants only) ---
    resume_step = 0
    resume_optimizer_state = None
    ckpt_latest_path = os.path.join(args.out_dir, f"{run_name}_latest.pt")
    if args.resume and args.variant != "remoe" and os.path.exists(ckpt_latest_path):
        print(f"Resuming from {ckpt_latest_path}")
        resume_ckpt = torch.load(ckpt_latest_path, map_location=device)
        model.load_state_dict(resume_ckpt["model"])
        resume_optimizer_state = resume_ckpt.get("optimizer")
        resume_step = resume_ckpt.get("step", 0)

    # --- training ---
    consistency_coef = tcfg.consistency_coef if args.variant in ("soft", "remoe", "soft_hard") else 0.0
    anchor_coef = tcfg.anchor_coef if args.variant == "soft_hard" else 0.0
    cross_layer_coef = tcfg.cross_layer_coef if args.variant == "cross_layer" else 0.0

    if args.variant != "remoe":
        # Single-phase training (baseline / soft / hard / soft_hard / oracle / cross_layer)
        final_eval = train_phase(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tcfg=tcfg,
            device=device,
            max_steps=tcfg.max_steps,
            lr=tcfg.learning_rate,
            params=model.parameters(),
            consistency_coef=consistency_coef,
            anchor_coef=anchor_coef,
            cross_layer_coef=cross_layer_coef,
            boundary_table=boundary_table,
            log_prefix=f"[{run_name}] ",
            use_amp=args.amp,
            resume_step=resume_step,
            initial_optimizer_state=resume_optimizer_state,
            ckpt_interval=args.ckpt_interval,
            ckpt_path=ckpt_latest_path,
        )
    else:
        # ReMoE: two-phase training
        # Phase 1: train full model as baseline (no consistency loss)
        print(f"\n--- ReMoE Phase 1: baseline training ({tcfg.max_steps} steps) ---")
        train_phase(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tcfg=tcfg,
            device=device,
            max_steps=tcfg.max_steps,
            lr=tcfg.learning_rate,
            params=model.parameters(),
            consistency_coef=0.0,
            anchor_coef=0.0,
            log_prefix=f"[{run_name}/ph1] ",
            use_amp=args.amp,
        )
        save_checkpoint(model, None, tcfg.max_steps, tcfg.out_dir, f"{run_name}_phase1")

        # Phase 2: fine-tune only gate (router) params with consistency loss
        finetune_steps = max(100, int(tcfg.max_steps * tcfg.remoe_finetune_ratio))
        remoe_lr = tcfg.remoe_lr
        print(f"\n--- ReMoE Phase 2: gate fine-tune ({finetune_steps} steps, lr={remoe_lr}) ---")

        # Freeze all non-gate params
        for p in model.parameters():
            p.requires_grad = False
        for p in model.gate_parameters():
            p.requires_grad = True

        final_eval = train_phase(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tcfg=tcfg,
            device=device,
            max_steps=finetune_steps,
            lr=remoe_lr,
            params=model.gate_parameters(),
            consistency_coef=tcfg.consistency_coef,
            anchor_coef=0.0,
            log_prefix=f"[{run_name}/ph2] ",
            step_offset=tcfg.max_steps,
            use_amp=args.amp,
        )

    # --- save checkpoint and results ---
    save_checkpoint(model, None, tcfg.max_steps, tcfg.out_dir, run_name)

    results = {
        "run_name": run_name,
        "variant": args.variant,
        "model": args.model,
        "dataset": args.dataset,
        "n_params": n_params,
        "lam": args.lam,
        "anchor_coef": args.anchor_coef,
        "gamma": args.gamma,
        "boundary_aware": args.boundary_aware,
        "hard_window": args.hard_window,
        "seed": args.seed,
        **final_eval,
    }

    results_path = os.path.join(tcfg.out_dir, f"{run_name}_results.json")
    Path(tcfg.out_dir).mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
