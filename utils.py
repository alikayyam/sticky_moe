import json
import math
from pathlib import Path


def load_results(out_dir, model):
    """
    Load all per-run result dicts for a given model size from out_dir.
    Skips all_results.json and any file whose top-level value is not a dict.
    Returns a list sorted by filename (deterministic order).

    Adds 'train_ppl' = exp(loss) — training-time eval PPL (50 batches,
    consistent across all variants). Prefer this over the stored 'perplexity'
    field which may be stale if checkpoints were overwritten after
    evaluate.py all was run.
    """
    runs = []
    for rf in sorted(Path(out_dir).glob("*_results.json")):
        if rf.name == "all_results.json":
            continue
        with open(rf) as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("model") == model:
            if "loss" in d:
                d["train_ppl"] = math.exp(d["loss"])
            runs.append(d)
    return runs
