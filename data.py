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

_MISSING_MSG = """
Data files not found. Expected:
    wikitext2_train.npy
    wikitext2_val.npy

Place them in the project directory, or generate them with:
    uv run python download_data.py
"""


def load_wikitext2() -> Tuple[np.ndarray, np.ndarray]:
    """Load pre-tokenised WikiText-2 arrays from .cache/."""
    if not TRAIN_FILE.exists() or not VAL_FILE.exists():
        raise FileNotFoundError(_MISSING_MSG)
    train_ids = np.load(TRAIN_FILE)
    val_ids = np.load(VAL_FILE)
    return train_ids, val_ids


class TokenDataset(Dataset):
    """
    Dataset of non-overlapping fixed-length token chunks.
    Each item is (x, y) where y is x shifted by one position.
    """

    def __init__(self, token_ids: np.ndarray, block_size: int):
        n_blocks = len(token_ids) // block_size
        self.data = torch.from_numpy(
            token_ids[: n_blocks * block_size].reshape(n_blocks, block_size).astype(np.int64)
        )

    def __len__(self) -> int:
        return len(self.data) - 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx]
        if idx + 1 < len(self.data):
            next_chunk = self.data[idx + 1]
            target = torch.cat([chunk[1:], next_chunk[:1]])
        else:
            target = torch.cat([chunk[1:], chunk[:1]])
        return chunk, target


def get_dataloaders(
    block_size: int,
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader) for WikiText-2."""
    train_ids, val_ids = load_wikitext2()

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
