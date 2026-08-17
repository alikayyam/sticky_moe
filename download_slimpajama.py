"""
Download and tokenise a slice of SlimPajama-6B for the scale-up run.

Uses `DKYoon/SlimPajama-6B` on the HuggingFace Hub directly via
`huggingface_hub` + `pyarrow.parquet`, bypassing the `datasets` library
(broken in this environment: `datasets` imports fail with
`AttributeError: module 'pyarrow' has no attribute 'PyExtensionType'`,
a version mismatch between the installed `datasets` and `pyarrow`).
`huggingface_hub` and `pyarrow.parquet` both work fine independently.

Measured: ~121.7M GPT-2-BPE tokens/shard, 48 train shards (~5.84B tokens
total, consistent with the dataset's "6B" label), tokenised at ~2.3M
tokens/sec with the fast tokenizer -- tokenisation is not the bottleneck,
network download is.

Run once on a machine with internet access:
    uv run python download_slimpajama.py                      # default: 24 shards (~2.9B tokens)
    uv run python download_slimpajama.py --n_shards 10

Saves (project root, matching data.py's convention):
    slimpajama_train.npy
    slimpajama_val.npy
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "DKYoon/SlimPajama-6B"
RAW_DIR = Path(".cache_raw_slimpajama")
TRAIN_FILE = Path("slimpajama_train.npy")
VAL_FILE = Path("slimpajama_val.npy")

VAL_SHARD = "data/validation-00000-of-00001-4fb685c22a3f91ef.parquet"


def train_shard_name(i: int) -> str:
    # Shard filenames embed a content hash we can't predict; resolve via the
    # repo file listing instead of guessing the suffix.
    from huggingface_hub import HfApi
    api = HfApi()
    files = api.list_repo_files(REPO, repo_type="dataset")
    train_files = sorted(f for f in files if f.startswith("data/train"))
    return train_files[i]


def tokenise_shard(path: Path, tok) -> np.ndarray:
    table = pq.read_table(path)
    texts = table.column("text").to_pylist()
    enc = tok(texts, add_special_tokens=False)
    ids = [tid for doc in enc["input_ids"] for tid in doc]
    return np.array(ids, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_shards", type=int, default=24,
                        help="Number of the 48 train shards to use (~121.7M tokens/shard)")
    args = parser.parse_args()

    if TRAIN_FILE.exists() and VAL_FILE.exists():
        train = np.load(TRAIN_FILE)
        val = np.load(VAL_FILE)
        print(f"Already cached: train={len(train):,} tokens, val={len(val):,} tokens")
        return

    RAW_DIR.mkdir(exist_ok=True)
    print("Loading GPT-2 fast tokeniser...")
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    from huggingface_hub import HfApi
    api = HfApi()
    all_files = api.list_repo_files(REPO, repo_type="dataset")
    train_files = sorted(f for f in all_files if f.startswith("data/train"))[: args.n_shards]

    print(f"Downloading + tokenising {len(train_files)} train shards...")
    chunks = []
    total_tokens = 0
    for i, fname in enumerate(train_files):
        t0 = time.time()
        local_path = hf_hub_download(REPO, fname, repo_type="dataset", local_dir=str(RAW_DIR))
        ids = tokenise_shard(Path(local_path), tok)
        chunks.append(ids)
        total_tokens += len(ids)
        print(f"  [{i+1}/{len(train_files)}] {fname}: {len(ids):,} tokens "
              f"(running total {total_tokens:,}) in {time.time()-t0:.1f}s")

    train_ids = np.concatenate(chunks)
    np.save(TRAIN_FILE, train_ids)
    print(f"Train: {len(train_ids):,} tokens saved to {TRAIN_FILE}")

    print("Downloading + tokenising validation shard...")
    val_path = hf_hub_download(REPO, VAL_SHARD, repo_type="dataset", local_dir=str(RAW_DIR))
    val_ids = tokenise_shard(Path(val_path), tok)
    np.save(VAL_FILE, val_ids)
    print(f"Val: {len(val_ids):,} tokens saved to {VAL_FILE}")


if __name__ == "__main__":
    main()
