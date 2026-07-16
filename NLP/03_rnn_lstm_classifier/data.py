"""IMDB data pipeline for the RNN/LSTM classifier: tokenize, build vocab, pad, batch.

Sequence models need integer token IDs (not TF-IDF vectors), a fixed maximum length, and
padding so a batch is a rectangular tensor. Crucially we also track each review's *real*
length so `pack_padded_sequence` can skip the pad steps (see model.py).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
MAX_LEN = 256          # truncate/pad every review to this many tokens
MIN_FREQ = 5           # words seen < 5 times collapse to <unk> (keeps vocab small)
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1

_TOKEN = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, alphabetic tokens only (same scheme as example 02, so vocab aligns)."""
    return _TOKEN.findall(text.lower())


class Vocab:
    """Maps tokens <-> integer ids, with reserved <pad>=0 and <unk>=1."""

    def __init__(self, itos: list[str]) -> None:
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        """Token strings -> ids, unknown words -> <unk>."""
        return [self.stoi.get(t, UNK_IDX) for t in tokens]

    @classmethod
    def build(cls, tokenized: list[list[str]], min_freq: int = MIN_FREQ) -> "Vocab":
        """Build a vocabulary from tokenized corpus, dropping rare words."""
        counter: Counter[str] = Counter()
        for toks in tokenized:
            counter.update(toks)
        itos = [PAD_TOKEN, UNK_TOKEN]
        itos += [tok for tok, c in counter.most_common() if c >= min_freq]
        return cls(itos)


class IMDBDataset(Dataset):
    """Holds pre-encoded (truncated) id sequences and labels."""

    def __init__(self, encoded: list[list[int]], labels: list[int]) -> None:
        self.encoded = encoded
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.encoded[idx], self.labels[idx]


def collate_batch(
    batch: list[tuple[list[int], int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch to its longest sequence and return (ids, lengths, labels).

    Returning real `lengths` lets the model pack the sequence so the RNN never wastes
    computation on <pad> steps and the "last hidden state" is the last *real* token, not pad.
    """
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max())
    padded = torch.full((len(seqs), max_len), PAD_IDX, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return padded, lengths, torch.tensor(labels, dtype=torch.float32)


def load_imdb_dataloaders(
    train_size: int,
    test_size: int,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, Vocab]:
    """Load IMDB, build vocab from train only, return train/test DataLoaders + vocab.

    `train_size`/`test_size` allow the CPU-fallback subset; pass the full 25k for GPU runs.
    Vocab is built on the training split only — the test set must stay unseen.
    """
    ds = load_dataset("stanfordnlp/imdb")
    train = ds["train"].shuffle(seed=seed).select(range(train_size))
    test = ds["test"].shuffle(seed=seed).select(range(test_size))

    train_tok = [tokenize(t)[:MAX_LEN] for t in train["text"]]
    test_tok = [tokenize(t)[:MAX_LEN] for t in test["text"]]

    vocab = Vocab.build(train_tok)

    train_ds = IMDBDataset([vocab.encode(t) for t in train_tok], list(train["label"]))
    test_ds = IMDBDataset([vocab.encode(t) for t in test_tok], list(test["label"]))

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          collate_fn=collate_batch)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                         collate_fn=collate_batch)
    return train_dl, test_dl, vocab
