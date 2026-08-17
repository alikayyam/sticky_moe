"""
Download and tokenise a fixed-size sample of TinyStories for offline training.

Run once on any machine with internet access:
    uv run python download_tinystories.py
    uv run python download_tinystories.py --max_train_tokens 5000000 --max_val_tokens 250000

Saves (directly in the project root, matching data.py's convention for
wikitext2_train.npy / wikitext2_val.npy):
    tinystories_train.npy
    tinystories_val.npy

Uses a direct HTTP download of the raw TinyStories text files rather than the
`datasets` library -- in this project's environment `datasets` currently
fails to import (pyarrow/datasets version mismatch: `PyExtensionType` was
removed from recent pyarrow). If `datasets` works on your machine, you can
swap this for `load_dataset("roneneldan/TinyStories")` instead; the raw-text
route is kept because it has no such dependency risk.
"""
import argparse
from pathlib import Path

import numpy as np

TRAIN_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
VAL_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"

RAW_DIR = Path(".cache_raw")
TRAIN_FILE = Path("tinystories_train.npy")
VAL_FILE = Path("tinystories_val.npy")


def download_text(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    import urllib.request
    print(f"Downloading {url} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def tokenise(text_path: Path, tok, max_tokens: int) -> np.ndarray:
    """Stream the file in chunks of lines so we never load it fully into memory."""
    ids = []
    buf = []
    with open(text_path, "r", encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) >= 2000:
                ids.extend(tok.encode("".join(buf), add_special_tokens=False))
                buf = []
                if len(ids) >= max_tokens:
                    break
        if buf and len(ids) < max_tokens:
            ids.extend(tok.encode("".join(buf), add_special_tokens=False))
    return np.array(ids[:max_tokens], dtype=np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_train_tokens", type=int, default=5_000_000)
    parser.add_argument("--max_val_tokens", type=int, default=250_000)
    args = parser.parse_args()

    if TRAIN_FILE.exists() and VAL_FILE.exists():
        train = np.load(TRAIN_FILE)
        val = np.load(VAL_FILE)
        print(f"Already cached: train={len(train):,} tokens, val={len(val):,} tokens")
        return

    print("Loading GPT-2 tokeniser...")
    from transformers import GPT2Tokenizer
    tok = GPT2Tokenizer.from_pretrained("gpt2")

    train_txt = download_text(TRAIN_URL, RAW_DIR / "tinystories_train.txt")
    val_txt = download_text(VAL_URL, RAW_DIR / "tinystories_valid.txt")

    print(f"Tokenising train split (cap {args.max_train_tokens:,} tokens)...")
    train_ids = tokenise(train_txt, tok, args.max_train_tokens)
    print(f"Train: {len(train_ids):,} tokens")

    print(f"Tokenising validation split (cap {args.max_val_tokens:,} tokens)...")
    val_ids = tokenise(val_txt, tok, args.max_val_tokens)
    print(f"Val:   {len(val_ids):,} tokens")

    np.save(TRAIN_FILE, train_ids)
    np.save(VAL_FILE, val_ids)
    print(f"\nSaved {TRAIN_FILE} ({TRAIN_FILE.stat().st_size / 1e6:.1f} MB)")
    print(f"Saved {VAL_FILE} ({VAL_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
