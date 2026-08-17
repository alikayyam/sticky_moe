"""
Aggregate multi-seed results into mean +/- std tables.

Groups *_results.json files in --out_dir by their run_name with the
"_seed<N>" suffix stripped, then reports mean/std of perplexity, switch_rate,
and lru_cache_hit_rate across seeds for each group.

Usage:
  uv run python aggregate_seeds.py --out_dir out_multiseed
  uv run python aggregate_seeds.py --out_dir out_multiseed --metric train_ppl
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path


SEED_RE = re.compile(r"_seed\d+")


def base_name(run_name: str) -> str:
    return SEED_RE.sub("", run_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="out_multiseed")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    groups = defaultdict(list)

    for rf in sorted(out_dir.glob("*_results.json")):
        if rf.name == "all_results.json":
            continue
        with open(rf) as f:
            d = json.load(f)
        groups[base_name(d.get("run_name", rf.stem))].append(d)

    if not groups:
        print(f"No *_results.json found in {out_dir}")
        return

    metrics = ["train_ppl", "perplexity", "switch_rate", "lru_cache_hit_rate", "utilisation_entropy"]
    cols = [m for m in metrics if any(m in rows[0] for rows in groups.values())]

    print(f"\nMulti-seed aggregate — {out_dir} ({len(groups)} configs)\n")
    header = f"{'config':<32} | {'n':>2}" + "".join(f" | {c:>22}" for c in cols)
    print(header)
    print("-" * len(header))

    summary = {}
    for name, rows in sorted(groups.items()):
        n = len(rows)
        cells = []
        stats = {}
        for c in cols:
            vals = [r[c] for r in rows if c in r]
            if not vals:
                cells.append(f"{'—':>22}")
                continue
            mean = st.mean(vals)
            std = st.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{mean:>10.4f} +/- {std:<7.4f}")
            stats[c] = {"mean": mean, "std": std, "n": len(vals)}
        print(f"{name:<32} | {n:>2}" + "".join(f" | {c}" for c in cells))
        summary[name] = {"n": n, **stats}

    summary_path = out_dir / "seed_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {summary_path}")
    if any(v["n"] < 3 for v in summary.values()):
        print("\nNote: some configs have fewer than 3 seeds — run_multiseed.sh may still be in progress.")


if __name__ == "__main__":
    main()
