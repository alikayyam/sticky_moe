"""
WikiText-2 data loading and batching.

Expects pre-tokenised numpy arrays in .cache/:
    .cache/wikitext2_train.npy
    .cache/wikitext2_val.npy

Generate them once (on any machine with internet) by running:
    uv run python download_data.py

Then copy the .cache/ directory to your training machine.
"""
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

CACHE_DIR = Path(".")
TRAIN_FILE = CACHE_DIR / "wikitext2_train.npy"
VAL_FILE = CACHE_DIR / "wikitext2_val.npy"
TINYSTORIES_TRAIN_FILE = CACHE_DIR / "tinystories_train.npy"
TINYSTORIES_VAL_FILE = CACHE_DIR / "tinystories_val.npy"
SLIMPAJAMA_TRAIN_FILE = CACHE_DIR / "slimpajama_train.npy"
SLIMPAJAMA_VAL_FILE = CACHE_DIR / "slimpajama_val.npy"

_MISSING_MSG = """
Data files not found. Expected:
    wikitext2_train.npy
    wikitext2_val.npy

Place them in the project directory, or generate them with:
    uv run python download_data.py
"""

_MISSING_TINYSTORIES_MSG = """
TinyStories data files not found. Expected:
    tinystories_train.npy
    tinystories_val.npy

Generate them with:
    uv run python download_tinystories.py
"""

_MISSING_SLIMPAJAMA_MSG = """
SlimPajama data files not found. Expected:
    slimpajama_train.npy
    slimpajama_val.npy

Generate them with:
    uv run python download_slimpajama.py
"""


def load_wikitext2() -> Tuple[np.ndarray, np.ndarray]:
    """Load pre-tokenised WikiText-2 arrays."""
    if not TRAIN_FILE.exists() or not VAL_FILE.exists():
        raise FileNotFoundError(_MISSING_MSG)
    train_ids = np.load(TRAIN_FILE, mmap_mode="r")
    val_ids = np.load(VAL_FILE, mmap_mode="r")
    return train_ids, val_ids


def load_tinystories() -> Tuple[np.ndarray, np.ndarray]:
    """Load pre-tokenised TinyStories arrays."""
    if not TINYSTORIES_TRAIN_FILE.exists() or not TINYSTORIES_VAL_FILE.exists():
        raise FileNotFoundError(_MISSING_TINYSTORIES_MSG)
    train_ids = np.load(TINYSTORIES_TRAIN_FILE, mmap_mode="r")
    val_ids = np.load(TINYSTORIES_VAL_FILE, mmap_mode="r")
    return train_ids, val_ids


def load_slimpajama() -> Tuple[np.ndarray, np.ndarray]:
    """
    Load pre-tokenised SlimPajama-6B slice.

    mmap_mode="r": the 2.9B-token (~11.65GB) train array is memory-mapped
    rather than read fully into RAM. This matters when running several
    configs against the same file in parallel (the OS page cache shares one
    copy across processes instead of each process holding a private
    resident copy) -- without it, N parallel processes each pull the full
    array into RAM, which is exactly what OOM-killed all three processes of
    the first launch attempt on this 62GB machine.
    """
    if not SLIMPAJAMA_TRAIN_FILE.exists() or not SLIMPAJAMA_VAL_FILE.exists():
        raise FileNotFoundError(_MISSING_SLIMPAJAMA_MSG)
    train_ids = np.load(SLIMPAJAMA_TRAIN_FILE, mmap_mode="r")
    val_ids = np.load(SLIMPAJAMA_VAL_FILE, mmap_mode="r")
    return train_ids, val_ids


def load_tokens(dataset: str = "wikitext2") -> Tuple[np.ndarray, np.ndarray]:
    if dataset == "wikitext2":
        return load_wikitext2()
    if dataset == "tinystories":
        return load_tinystories()
    if dataset == "slimpajama":
        return load_slimpajama()
    raise ValueError(
        f"Unknown dataset: {dataset!r} (expected 'wikitext2', 'tinystories', or 'slimpajama')"
    )


class TokenDataset(Dataset):
    """
    Dataset of non-overlapping fixed-length token chunks.
    Each item is (x, y) where y is x shifted by one position.
    """

    def __init__(self, token_ids: np.ndarray, block_size: int):
        # Keep the reshape as a view over the original (int32, possibly
        # memory-mapped) array rather than copying + upcasting the whole
        # thing to int64 here -- for a multi-billion-token corpus that
        # upcast alone is an extra ~2x-the-file-size RAM allocation per
        # process, which is what OOM-killed 3 parallel large-corpus runs on
        # this machine. Each __getitem__ call below converts only the small
        # per-example slice to int64 (required by embedding/cross-entropy),
        # which is cheap done a few million times over but ruinous done
        # once over the entire corpus per process.
        n_blocks = len(token_ids) // block_size
        self.data = token_ids[: n_blocks * block_size].reshape(n_blocks, block_size)

    def __len__(self) -> int:
        return len(self.data) - 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = torch.from_numpy(np.asarray(self.data[idx], dtype=np.int64))
        if idx + 1 < len(self.data):
            next_ids = np.concatenate([self.data[idx][1:], self.data[idx + 1][:1]])
        else:
            next_ids = np.concatenate([self.data[idx][1:], self.data[idx][:1]])
        target = torch.from_numpy(next_ids.astype(np.int64))
        return chunk, target


def get_dataloaders(
    block_size: int,
    batch_size: int,
    num_workers: int = 0,
    dataset: str = "wikitext2",
) -> Tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader) for the given dataset ('wikitext2' or 'tinystories')."""
    train_ids, val_ids = load_tokens(dataset)

    train_ds = TokenDataset(train_ids, block_size)
    val_ds = TokenDataset(val_ids, block_size)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    return train_loader, val_loader
