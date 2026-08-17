"""
Stand-alone evaluation script.

Loads a checkpoint, runs a full pass over the WikiText-2 validation set,
and writes a JSON results file.  Also prints a summary table suitable for
copy-pasting into the paper.

Usage:
  python evaluate.py --checkpoint out/baseline_small.pt --model small --variant baseline
  python evaluate.py --checkpoint out/soft_small_lam0.1.pt --model small --variant soft --lam 0.1

To evaluate ALL checkpoints in a directory and merge into one table:
  python evaluate.py --eval_all --out_dir out --model small
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
from typing import Dict, List

import torch

from config import ModelConfig, TrainingConfig, MODEL_SIZES
from utils import load_results
from data import get_dataloaders
from metrics import MetricsAccumulator
from model import MoETransformer


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def full_eval(
    model: MoETransformer,
    val_loader,
    device: torch.device,
    hard_window: int = 0,
    hard_bias: float = 0.0,
) -> Dict:
    model.eval()
    acc = MetricsAccumulator(model.cfg.n_experts, model.cfg.n_layer)
    total_loss = 0.0
    n_batches = 0

    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        _, lm_loss, _, _, topk_idx_list = model(
            x, y, hard_window=hard_window, hard_bias=hard_bias
        )
        total_loss += lm_loss.item()
        acc.update(topk_idx_list)
        n_batches += 1

    mean_loss = total_loss / n_batches
    routing = acc.compute()

    return {
        "val_loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        **routing,
    }


def load_model(checkpoint_path: str, mcfg: ModelConfig, device: torch.device) -> MoETransformer:
    model = MoETransformer(mcfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    return model


def print_table(rows: List[Dict]):
    """Print a compact comparison table."""
    cols = ["run_name", "perplexity", "switch_rate", "lru_cache_hit_rate", "utilisation_entropy"]
    col_widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}

    header = " | ".join(c.ljust(col_widths[c]) for c in cols)
    sep = "-+-".join("-" * col_widths[c] for c in cols)
    print("\n" + header)
    print(sep)
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = f"{v:.4f}"
            vals.append(str(v).ljust(col_widths[c]))
        print(" | ".join(vals))
    print()


# --------------------------------------------------------------------------- #
# Single checkpoint evaluation                                                #
# --------------------------------------------------------------------------- #

def eval_single(args):
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    mcfg = copy.copy(MODEL_SIZES[args.model])
    if args.variant == "oracle":
        mcfg.router_type = "oracle"
    if args.variant == "cross_layer":
        mcfg.share_experts_across_layers = True

    _, val_loader = get_dataloaders(mcfg.block_size, batch_size=args.batch_size, dataset=args.dataset)

    model = load_model(args.checkpoint, mcfg, device)
    print(f"Loaded {args.checkpoint}  ({model.num_parameters():,} params)")

    hard_window = args.hard_window if args.variant == "hard" else 0
    hard_bias = 10.0 if args.variant == "hard" else 0.0

    result = full_eval(model, val_loader, device, hard_window=hard_window, hard_bias=hard_bias)
    result["run_name"] = Path(args.checkpoint).stem
    result["variant"] = args.variant
    result["model"] = args.model

    out_path = args.out_path or str(Path(args.checkpoint).with_suffix("")) + "_eval.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\nResults saved to {out_path}")
    print_table([result])
    return result


# --------------------------------------------------------------------------- #
# Batch evaluation — all checkpoints in a directory                           #
# --------------------------------------------------------------------------- #

def eval_all(args):
    """
    Scan `args.out_dir` for *.pt checkpoints that have a matching *_results.json
    (written by train.py).  Load each, run full eval, update the JSON.
    """
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    out_dir = Path(args.out_dir)
    result_files = [f for f in sorted(out_dir.glob("*_results.json"))
                    if f.name != "all_results.json"]

    if not result_files:
        print(f"No *_results.json found in {out_dir}")
        return

    rows = []
    for rf in result_files:
        with open(rf) as f:
            meta = json.load(f)

        ckpt = out_dir / f"{meta['run_name']}.pt"
        if not ckpt.exists():
            print(f"Checkpoint missing: {ckpt}, skipping.")
            continue

        variant = meta.get("variant", "baseline")
        model_size = meta.get("model", args.model)
        mcfg = copy.copy(MODEL_SIZES[model_size])
        if variant == "oracle":
            mcfg.router_type = "oracle"
        if variant == "cross_layer":
            mcfg.share_experts_across_layers = True

        dataset = meta.get("dataset", "wikitext2")
        _, val_loader = get_dataloaders(mcfg.block_size, batch_size=args.batch_size, dataset=dataset)
        model = load_model(str(ckpt), mcfg, device)

        hard_window = meta.get("hard_window", 0) if variant == "hard" else 0
        hard_bias = 10.0 if variant == "hard" else 0.0

        result = full_eval(model, val_loader, device, hard_window=hard_window, hard_bias=hard_bias)
        meta.update(result)

        with open(rf, "w") as f:
            json.dump(meta, f, indent=2, default=str)

        rows.append(meta)
        print(f"Evaluated: {meta['run_name']}")

    # Sort by variant for a clean table
    rows.sort(key=lambda r: (r.get("model", ""), r.get("variant", ""), r.get("lam", 0)))
    print_table(rows)

    # Write merged table
    merged_path = out_dir / "all_results.json"
    with open(merged_path, "w") as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"Merged table saved to {merged_path}")


# --------------------------------------------------------------------------- #
# Lambda sweep table                                                          #
# --------------------------------------------------------------------------- #

def lambda_sweep_table(args):
    """
    Print a formatted lambda sweep table (perplexity + switch_rate vs lambda)
    from existing *_results.json files in out_dir matching variant=soft.
    """
    out_dir = Path(args.out_dir)

    if not out_dir.exists():
        print(f"Directory '{out_dir}' does not exist. Run experiments first:")
        print("  bash run_experiments.sh --model small")
        return

    rows = [d for d in load_results(out_dir, args.model) if d.get("variant") == "soft"]

    if not rows:
        print(f"No soft results found for model={args.model} in '{out_dir}'.")
        return

    rows.sort(key=lambda r: r.get("lam", 0))

    print(f"\nLambda sweep (soft consistency loss) — {args.model} model:")
    print(f"{'lambda':>8} | {'PPL':>8} | {'switch_rate':>12} | {'cache_hit':>10} | {'ent(bits)':>10}")
    print("-" * 60)
    for r in rows:
        print(
            f"{r.get('lam', 0):>8.4f} | "
            f"{r.get('train_ppl', 0):>8.3f} | "
            f"{r.get('switch_rate', 0):>12.4f} | "
            f"{r.get('lru_cache_hit_rate', 0):>10.4f} | "
            f"{r.get('utilisation_entropy', 0):>10.4f}"
        )
    print(f"\n{len(rows)} run(s) shown. Best trade-off is typically lowest PPL"
          " with switch_rate < 0.40.")


# --------------------------------------------------------------------------- #
# Hard window sweep table                                                     #
# --------------------------------------------------------------------------- #

def hard_sweep_table(args):
    """
    Print a formatted window sweep table (perplexity + switch_rate vs W)
    from existing *_results.json files in out_dir matching variant=hard.
    """
    out_dir = Path(args.out_dir)

    if not out_dir.exists():
        print(f"Directory '{out_dir}' does not exist. Run experiments first:")
        print("  bash run_experiments.sh --model small")
        return

    rows = [d for d in load_results(out_dir, args.model) if d.get("variant") == "hard"]

    if not rows:
        print(f"No hard results found for model={args.model} in '{out_dir}'.")
        return

    rows.sort(key=lambda r: r.get("hard_window", 0))

    print(f"\nWindow sweep (hard window logit bias) — {args.model} model:")
    print(f"{'window W':>8} | {'PPL':>8} | {'switch_rate':>12} | {'cache_hit':>10} | {'ent(bits)':>10}")
    print("-" * 60)
    for r in rows:
        print(
            f"{r.get('hard_window', 0):>8d} | "
            f"{r.get('train_ppl', 0):>8.3f} | "
            f"{r.get('switch_rate', 0):>12.4f} | "
            f"{r.get('lru_cache_hit_rate', 0):>10.4f} | "
            f"{r.get('utilisation_entropy', 0):>10.4f}"
        )
    print(f"\n{len(rows)} run(s) shown. Best trade-off is typically smallest W"
          " that keeps switch_rate comparable to soft at λ=0.1.")


# --------------------------------------------------------------------------- #
# Full comparison table (paper main results)                                  #
# --------------------------------------------------------------------------- #

def compare_table(args):
    """
    Print one row per variant for a given model size, showing the best
    result for multi-run variants (soft, hard) and the single result for
    single-run variants (baseline, remoe, oracle).

    'Best' for soft  = lowest switch_rate with PPL increase < 5% over baseline.
    'Best' for hard  = lowest switch_rate with PPL increase < 8% over baseline.
    """
    out_dir = Path(args.out_dir)
    model = args.model

    if not out_dir.exists():
        print(f"Directory '{out_dir}' does not exist.")
        return

    # Load all results for this model size (shared loader — identical to plot_pareto.py)
    all_results = {}
    for d in load_results(out_dir, model):
        variant = d.get("variant", "")
        if variant not in all_results:
            all_results[variant] = []
        all_results[variant].append(d)

    if not all_results:
        print(f"No results found for model='{model}' in '{out_dir}'.")
        print("Run experiments first: bash run_experiments.sh")
        return

    # Get baseline PPL for relative comparison
    baseline_ppl = None
    if "baseline" in all_results:
        baseline_ppl = all_results["baseline"][0].get("train_ppl", None)

    def best_row(rows, key="switch_rate", ppl_threshold=None):
        """Pick row with lowest switch_rate within PPL threshold."""
        if ppl_threshold and baseline_ppl:
            cutoff = baseline_ppl * (1 + ppl_threshold)
            filtered = [r for r in rows if r.get("train_ppl", 999) <= cutoff]
            if filtered:
                return min(filtered, key=lambda r: r.get(key, 1.0))
        return min(rows, key=lambda r: r.get(key, 1.0))

    def fmt_label(d):
        v = d.get("variant", "")
        if v == "soft":
            return f"Soft (λ={d.get('lam', 0)})"
        if v == "hard":
            return f"Hard (W={d.get('hard_window', 0)})"
        if v == "soft_hard":
            return f"Soft-Hard (λ={d.get('lam', 0)}, α={d.get('anchor_coef', 0)}, W={d.get('hard_window', 0)})"
        if v == "remoe":
            return f"ReMoE (λ={d.get('lam', 0)})"
        if v == "oracle":
            return "Oracle-MoE"
        return "Baseline"

    # Select rows to display
    display_order = ["baseline", "soft", "hard", "soft_hard", "remoe", "oracle"]
    selected = []
    expand = getattr(args, "expand", False)

    for variant in display_order:
        if variant not in all_results:
            continue
        rows = all_results[variant]
        if expand and variant in ("soft", "hard", "soft_hard"):
            # Sort soft by λ, hard by W
            if variant == "soft":
                rows = sorted(rows, key=lambda r: r.get("lam", 0))
            elif variant == "soft_hard":
                rows = sorted(rows, key=lambda r: (r.get("hard_window", 0), r.get("lam", 0), r.get("anchor_coef", 0)))
            else:
                rows = sorted(rows, key=lambda r: r.get("hard_window", 0))
            for row in rows:
                selected.append((fmt_label(row), row))
        else:
            if variant == "soft":
                row = best_row(rows, ppl_threshold=0.05)
            elif variant == "hard":
                row = best_row(rows, ppl_threshold=0.08)
            elif variant == "soft_hard":
                row = best_row(rows, ppl_threshold=0.05)
            else:
                row = rows[0]
            selected.append((fmt_label(row), row))

    if not selected:
        print("No results to display.")
        return

    # Print table
    col_w = 20
    print(f"\nComparison table — {model} model")
    if baseline_ppl:
        print(f"(Baseline PPL = {baseline_ppl:.3f}; PPL Δ% is relative to baseline)")
    print()
    print(f"{'Method':<{col_w}} | {'PPL':>8} | {'PPL Δ%':>7} | {'switch_rate':>12} | {'cache_hit':>10} | {'ent(bits)':>10}")
    print("-" * (col_w + 58))
    for label, r in selected:
        ppl = r.get("train_ppl", 0)
        delta = f"+{100*(ppl/baseline_ppl - 1):.1f}%" if baseline_ppl else "—"
        print(
            f"{label:<{col_w}} | "
            f"{ppl:>8.3f} | "
            f"{delta:>7} | "
            f"{r.get('switch_rate', 0):>12.4f} | "
            f"{r.get('lru_cache_hit_rate', 0):>10.4f} | "
            f"{r.get('utilisation_entropy', 0):>10.4f}"
        )
    print()

    # Per-layer switch rates
    if args.per_layer:
        print("Per-layer switch rates:")
        header = f"{'Method':<{col_w}}"
        for label, r in selected:
            per_layer = r.get("per_layer_switch_rate", {})
            if not per_layer:
                continue
            if header:
                n_layers = len(per_layer)
                print(header + " | " + " | ".join(f"L{i}" for i in range(n_layers)))
                print("-" * (col_w + 5 * n_layers + 10))
                header = None
            vals = " | ".join(f"{per_layer.get(str(i), 0):.3f}" for i in range(len(per_layer)))
            print(f"{label:<{col_w}} | {vals}")


# --------------------------------------------------------------------------- #
# Entry point                                                                 #
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode")

    # Single checkpoint mode
    sp = subparsers.add_parser("single")
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--model", default="small", choices=["small", "medium", "large", "xlarge"])
    sp.add_argument("--variant", default="baseline")
    sp.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "tinystories", "slimpajama"])
    sp.add_argument("--hard_window", type=int, default=4)
    sp.add_argument("--batch_size", type=int, default=16)
    sp.add_argument("--out_path", type=str, default="")
    sp.add_argument("--cpu", action="store_true")

    # Batch mode
    ap = subparsers.add_parser("all")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--model", default="small", choices=["small", "medium", "large", "xlarge"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--cpu", action="store_true")

    # Lambda sweep table
    lp = subparsers.add_parser("sweep")
    lp.add_argument("--out_dir", default="out")
    lp.add_argument("--model", default="small", choices=["small", "medium", "large", "xlarge"])

    # Hard window sweep table
    hp = subparsers.add_parser("hard_sweep")
    hp.add_argument("--out_dir", default="out")
    hp.add_argument("--model", default="small", choices=["small", "medium", "large", "xlarge"])

    # Full comparison table
    cp = subparsers.add_parser("compare")
    cp.add_argument("--out_dir", default="out")
    cp.add_argument("--model", default="small", choices=["small", "medium", "large", "xlarge"])
    cp.add_argument("--expand", action="store_true",
                    help="Show every soft λ and hard W row individually")
    cp.add_argument("--per_layer", action="store_true",
                    help="Also print per-layer switch rates")

    args = parser.parse_args()

    if args.mode == "single":
        eval_single(args)
    elif args.mode == "all":
        eval_all(args)
    elif args.mode == "sweep":
        lambda_sweep_table(args)
    elif args.mode == "hard_sweep":
        hard_sweep_table(args)
    elif args.mode == "compare":
        compare_table(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
