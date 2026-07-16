"""Data pipeline for the from-scratch transformer (Part A).

Same tokenize/vocab/pad design as examples 03-04, with one addition: a reserved [CLS]
token prepended to every sequence. The transformer pools sentiment from the final hidden
state at the [CLS] position (BERT-style), so it needs a dedicated slot that can attend over
the whole review.
"""

from __future__ import annotations

import re
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset

MAX_LEN = 256
MIN_FREQ = 5
PAD_IDX, UNK_IDX, CLS_IDX = 0, 1, 2
PAD_TOKEN, UNK_TOKEN, CLS_TOKEN = "<pad>", "<unk>", "<cls>"

_TOKEN = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, alphabetic tokens only."""
    return _TOKEN.findall(text.lower())


class Vocab:
    """Token <-> id map with reserved <pad>=0, <unk>=1, <cls>=2."""

    def __init__(self, itos: list[str]) -> None:
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        """Prepend <cls>, then map tokens -> ids (unknown -> <unk>)."""
        return [CLS_IDX] + [self.stoi.get(t, UNK_IDX) for t in tokens]

    @classmethod
    def build(cls, tokenized: list[list[str]], min_freq: int = MIN_FREQ) -> "Vocab":
        counter: Counter[str] = Counter()
        for toks in tokenized:
            counter.update(toks)
        itos = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN]
        itos += [tok for tok, c in counter.most_common() if c >= min_freq]
        return cls(itos)


class IMDBDataset(Dataset):
    def __init__(self, encoded: list[list[int]], labels: list[int]) -> None:
        self.encoded = encoded
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.encoded[idx], self.labels[idx]


def collate_batch(batch):
    """Pad to the longest sequence; return (ids (B,T), pad_mask (B,T), labels (B,)).

    pad_mask is True on PAD positions — the transformer uses it to mask attention scores.
    """
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), PAD_IDX, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    pad_mask = ids == PAD_IDX
    return ids, pad_mask, torch.tensor(labels, dtype=torch.float32)


def load_dataloaders(train_size: int, test_size: int, batch_size: int, seed: int):
    """Load IMDB, build vocab on train, return (train_dl, test_dl, vocab)."""
    ds = load_dataset("stanfordnlp/imdb")
    train = ds["train"].shuffle(seed=seed).select(range(train_size))
    test = ds["test"].shuffle(seed=seed).select(range(test_size))

    train_tok = [tokenize(t)[:MAX_LEN - 1] for t in train["text"]]  # -1 leaves room for <cls>
    test_tok = [tokenize(t)[:MAX_LEN - 1] for t in test["text"]]
    vocab = Vocab.build(train_tok)

    train_ds = IMDBDataset([vocab.encode(t) for t in train_tok], list(train["label"]))
    test_ds = IMDBDataset([vocab.encode(t) for t in test_tok], list(test["label"]))

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    return train_dl, test_dl, vocab
