"""Part A — a Transformer encoder implemented from scratch in plain PyTorch.

PEDAGOGICAL CORE of the whole NLP track. Every building block is its own small class with
shape-annotated comments. We deliberately do NOT use nn.Transformer or nn.MultiheadAttention
— the point is to show the math.

Why self-attention beats recurrence (examples 03-04):
  - PARALLELISM: an RNN must process token t only after t-1 (sequential, O(T) depth). Self-
    attention computes all positions at once as matrix multiplies — fully parallel on GPU.
  - PATH LENGTH: in an RNN, information from token i reaches token j through |i-j| steps, so
    gradients decay over distance. In self-attention every token attends directly to every
    other token: the path length between any two positions is O(1). Long-range dependencies
    become as easy to learn as short-range ones.

Core formula (scaled dot-product attention):
    Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ScaledDotProductAttention(nn.Module):
    """Attention(Q,K,V) = softmax(QKᵀ / sqrt(d_k)) V."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # q,k,v: (B, heads, T, d_k)
        d_k = q.size(-1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)      # (B, heads, T, T)
        if pad_mask is not None:
            # pad_mask: (B, 1, 1, T) True on PAD keys -> set their score to -inf.
            scores = scores.masked_fill(pad_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)                # (B, heads, T, T)
        return weights @ v                                     # (B, heads, T, d_k)


class MultiHeadAttention(nn.Module):
    """Split d_model into `heads` subspaces, attend in each, concat, project.

    Multiple heads let the model attend to different relations in parallel (e.g. one head
    for negation, one for topic) instead of averaging everything into one attention pattern.
    """

    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        assert d_model % heads == 0
        self.heads = heads
        self.d_k = d_model // heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention()

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, d_model) -> (B, heads, T, d_k)
        b, t, _ = x.shape
        return x.view(b, t, self.heads, self.d_k).transpose(1, 2)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        # x: (B, T, d_model)
        q, k, v = self._split(self.q_proj(x)), self._split(self.k_proj(x)), self._split(self.v_proj(x))
        ctx = self.attn(q, k, v, pad_mask)                     # (B, heads, T, d_k)
        b, _, t, _ = ctx.shape
        ctx = ctx.transpose(1, 2).contiguous().view(b, t, self.heads * self.d_k)  # (B, T, d_model)
        return self.out_proj(ctx)


class PositionalEncoding(nn.Module):
    """Sinusoidal position signal added to embeddings.

    Self-attention is permutation-invariant — it has no built-in sense of order. We inject
    order with fixed sine/cosine waves of different frequencies, so each position gets a
    unique, smoothly-varying code the model can use to reason about "before/after".
    """

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)                     # (max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()       # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))            # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]                     # (B, T, d_model)


class FeedForward(nn.Module):
    """Position-wise FFN: two linear layers with a GELU in between, applied per token."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    """One encoder block: residual + LayerNorm around attention, then around the FFN.

    Residual connections give gradients a shortcut path (like the LSTM cell state); LayerNorm
    keeps activations well-scaled. We use pre-norm (norm before the sublayer), which trains
    more stably than the original post-norm.
    """

    def __init__(self, d_model: int, heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), pad_mask))   # residual around attention
        x = x + self.dropout(self.ff(self.norm2(x)))               # residual around FFN
        return x


class TransformerClassifier(nn.Module):
    """Embedding + positional encoding -> N encoder blocks -> [CLS] pooling -> linear."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_len: int = 256,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 1)
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # ids: (B, T), pad_mask: (B, T) True on PAD.
        x = self.pos(self.embed(ids) * self.scale)                 # (B, T, d_model)
        attn_mask = pad_mask[:, None, None, :]                      # (B, 1, 1, T) for broadcast
        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.norm(x)
        cls = x[:, 0]                                              # (B, d_model) [CLS] position
        return self.fc(self.dropout(cls)).squeeze(1)               # (B,)
