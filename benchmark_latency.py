"""
Real-hardware latency benchmark.

The paper's cache-hit-rate argument rests on an assumed cost model
(tau_load >> tau_compute) and a *simulated* LRU cache -- switch_rate and
lru_cache_hit_rate (metrics.py) are algorithmic proxies, not measured
milliseconds. This script converts the proxy into a measured number on real
hardware:

  1. Run a normal forward pass over the validation set to obtain each
     checkpoint's actual top-1 expert index at every (layer, token) position
     -- exactly the trace metrics.py uses to compute switch_rate / CHR.
  2. Replay that trace, per layer, through an LRU cache of `--cache_size`
     GPU-resident slots, in the sequence's natural (decode) order. On every
     cache miss, perform a REAL pinned-host -> device copy of a tensor sized
     to match one expert's actual parameter footprint, timed with
     cuda synchronize + perf_counter.

This isolates the genuine PCIe/NVLink transfer cost implied by each model's
own routing decisions, using the real bandwidth of the machine it runs on --
replacing the assumed tau_load constant with a measured one. It does not
model engine-level effects such as prefetching or compute/IO overlap, so
treat the result as an upper bound on the transfer cost, comparable across
variants trained on the same hardware.

Usage:
  uv run python benchmark_latency.py --checkpoint out_paper/baseline_small.pt --model small --variant baseline
  uv run python benchmark_latency.py --checkpoint out_paper/soft_small_lam0.5_lam0.5.pt --model small --variant soft

Compare multiple checkpoints in one table:
  uv run python benchmark_latency.py --compare out_paper/baseline_small.pt:baseline out_paper/soft_small_lam0.5_lam0.5.pt:soft --model small
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch

from config import MODEL_SIZES
from data import get_dataloaders
from model import MoETransformer


@torch.no_grad()
def collect_top1_traces(model, val_loader, device, max_sequences: int):
    """Returns a list (one per layer) of 1-D CPU tensors, one per sequence, of top-1 expert ids."""
    model.eval()
    n_layers = model.cfg.n_layer
    traces = [[] for _ in range(n_layers)]
    n_seq = 0
    for x, y in val_loader:
        x = x.to(device)
        _, _, _, _, topk_idx_list = model(x, y.to(device))
        B = x.shape[0]
        for l in range(n_layers):
            top1 = topk_idx_list[l][:, :, 0]      # [B, T]
            for b in range(B):
                traces[l].append(top1[b].cpu())
        n_seq += B
        if n_seq >= max_sequences:
            break
    return traces


def expert_param_bytes(model: MoETransformer) -> int:
    """Byte footprint of a single expert's parameters (float32)."""
    expert = model.transformer.h[0].moe.experts[0]
    n_params = sum(p.numel() for p in expert.parameters())
    return n_params * 4


def benchmark_swap_cost(traces_per_layer, n_bytes: int, cache_size: int, device: torch.device) -> dict:
    """Replay each layer's per-sequence top-1 trace through an LRU(cache_size) policy,
    performing one real host->device copy of an n_bytes tensor per miss."""
    n_floats = max(1, n_bytes // 4)
    cpu_buf = torch.empty(n_floats, dtype=torch.float32, pin_memory=True)
    gpu_buf = torch.empty(n_floats, dtype=torch.float32, device=device)

    # Warm up the transfer path once so the first real measurement isn't
    # skewed by CUDA context / allocator warm-up cost.
    gpu_buf.copy_(cpu_buf, non_blocking=False)
    torch.cuda.synchronize()

    total_tokens = 0
    total_misses = 0
    total_transfer_s = 0.0

    for layer_traces in traces_per_layer:
        for seq in layer_traces:
            cache = []
            for e in seq.tolist():
                total_tokens += 1
                if e in cache:
                    cache.remove(e)
                    cache.append(e)
                    continue
                if len(cache) >= cache_size:
                    cache.pop(0)
                cache.append(e)
                total_misses += 1

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                gpu_buf.copy_(cpu_buf, non_blocking=False)
                torch.cuda.synchronize()
                total_transfer_s += time.perf_counter() - t0

    return {
        "total_tokens": total_tokens,
        "total_misses": total_misses,
        "measured_miss_rate": total_misses / total_tokens if total_tokens else 0.0,
        "total_transfer_ms": total_transfer_s * 1000,
        "avg_transfer_ms_per_token": (total_transfer_s * 1000 / total_tokens) if total_tokens else 0.0,
        "avg_transfer_ms_per_miss": (total_transfer_s * 1000 / total_misses) if total_misses else 0.0,
        "expert_param_bytes": n_bytes,
        "cache_size": cache_size,
    }


def run_one(checkpoint: str, model_size: str, variant: str, dataset: str,
            cache_size: int, max_sequences: int, device: torch.device,
            batch_size: int = 16) -> dict:
    mcfg = copy.copy(MODEL_SIZES[model_size])
    if variant == "oracle":
        mcfg.router_type = "oracle"
    if variant == "cross_layer":
        mcfg.share_experts_across_layers = True

    _, val_loader = get_dataloaders(mcfg.block_size, batch_size=batch_size, dataset=dataset)

    model = MoETransformer(mcfg).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    print(f"[{checkpoint}] {model.num_parameters():,} params, collecting routing trace over "
          f"{max_sequences} sequences...")
    traces = collect_top1_traces(model, val_loader, device, max_sequences=max_sequences)

    n_bytes = expert_param_bytes(model)
    result = benchmark_swap_cost(traces, n_bytes, cache_size, device)
    result.update({"checkpoint": checkpoint, "model": model_size, "variant": variant})
    return result


def print_table(rows):
    cols = ["checkpoint", "variant", "measured_miss_rate", "avg_transfer_ms_per_token", "total_transfer_ms"]
    widths = {c: max(len(c), *(len(f'{r.get(c, "")}') for r in rows)) for c in cols}
    print("\n" + " | ".join(c.ljust(widths[c]) for c in cols))
    print("-+-".join("-" * widths[c] for c in cols))
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            v = f"{v:.5f}" if isinstance(v, float) else str(v)
            vals.append(v.ljust(widths[c]))
        print(" | ".join(vals))
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--compare", nargs="+", default=None,
                         help="One or more 'path:variant' pairs to benchmark and tabulate together")
    parser.add_argument("--model", default="small", choices=list(MODEL_SIZES.keys()))
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "tinystories"])
    parser.add_argument("--cache_size", type=int, default=2)
    parser.add_argument("--max_sequences", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_path", default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("benchmark_latency.py requires a CUDA GPU to measure real transfer latency.")
    device = torch.device("cuda")

    if args.compare:
        rows = []
        for spec in args.compare:
            path, _, variant = spec.partition(":")
            variant = variant or "baseline"
            rows.append(run_one(path, args.model, variant, args.dataset,
                                 args.cache_size, args.max_sequences, device, args.batch_size))
        print_table(rows)
        out_path = args.out_path or "latency_comparison.json"
        with open(out_path, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"Saved to {out_path}")
        return

    if not args.checkpoint:
        raise SystemExit("Pass --checkpoint <path> or --compare path:variant [path:variant ...]")

    result = run_one(args.checkpoint, args.model, args.variant, args.dataset,
                      args.cache_size, args.max_sequences, device, args.batch_size)
    print(json.dumps(result, indent=2))
    out_path = args.out_path or str(Path(args.checkpoint).with_suffix("")) + "_latency.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
