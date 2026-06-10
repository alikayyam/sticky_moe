"""
Download and tokenise WikiText-2 for offline training.

Run this ONCE on any machine with internet access:

    uv run python download_data.py

Then copy .cache/ to your training machine:

    scp -r .cache/ <training-machine>:/path/to/moe_temporal/

The script saves two files:
    .cache/wikitext2_train.npy   (~2M tokens, int32)
    .cache/wikitext2_val.npy     (~220k tokens, int32)

Tokeniser: GPT-2 BPE (vocab size 50257), loaded from the local HuggingFace
cache (~/.cache/huggingface/hub/models--gpt2).  Must be downloaded once if
not already cached; run on the internet machine.
"""
import os
from pathlib import Path

import numpy as np

CACHE_DIR = Path(".cache")
TRAIN_FILE = CACHE_DIR / "wikitext2_train.npy"
VAL_FILE = CACHE_DIR / "wikitext2_val.npy"


def main():
    CACHE_DIR.mkdir(exist_ok=True)

    if TRAIN_FILE.exists() and VAL_FILE.exists():
        train = np.load(TRAIN_FILE)
        val = np.load(VAL_FILE)
        print(f"Already cached: train={len(train):,} tokens, val={len(val):,} tokens")
        return

    # --- tokeniser ---
    print("Loading GPT-2 tokeniser...")
    try:
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer.from_pretrained("gpt2")
        encode = lambda text: tok.encode(text, add_special_tokens=False)
    except Exception as e:
        raise RuntimeError("Could not load GPT-2 tokeniser. Make sure transformers is installed "
                           "and you have internet access (or the tokeniser is cached).") from e

    # --- dataset ---
    print("Downloading WikiText-2...")
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    except Exception:
        # Older datasets versions use different path
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        except Exception as e:
            raise RuntimeError("Could not download WikiText-2. Check internet access and that "
                               "'datasets' is installed.") from e

    # --- tokenise ---
    def tokenise_split(split_name: str) -> np.ndarray:
        texts = ds[split_name]["text"]
        ids = []
        for i, text in enumerate(texts):
            text = text.strip()
            if text:
                ids.extend(encode(text))
            if (i + 1) % 1000 == 0:
                print(f"  {split_name}: {i+1}/{len(texts)} docs, {len(ids):,} tokens so far")
        return np.array(ids, dtype=np.int32)

    print("Tokenising train split...")
    train_ids = tokenise_split("train")
    print(f"Train: {len(train_ids):,} tokens")

    print("Tokenising validation split...")
    val_ids = tokenise_split("validation")
    print(f"Val:   {len(val_ids):,} tokens")

    # --- save ---
    np.save(TRAIN_FILE, train_ids)
    np.save(VAL_FILE, val_ids)
    print(f"\nSaved to {CACHE_DIR}/")
    print(f"  {TRAIN_FILE}  ({TRAIN_FILE.stat().st_size / 1e6:.1f} MB)")
    print(f"  {VAL_FILE}  ({VAL_FILE.stat().st_size / 1e6:.1f} MB)")
    print("\nCopy to training machine with:")
    print(f"  scp -r {CACHE_DIR}/ <user>@<training-host>:/path/to/moe_temporal/")


if __name__ == "__main__":
    main()
