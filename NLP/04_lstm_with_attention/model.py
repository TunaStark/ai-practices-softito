"""BiLSTM + additive (Bahdanau-style) attention for sentiment classification.

INTUITION — why attention beats last-hidden-state pooling
---------------------------------------------------------
The plain BiLSTM in example 03 compressed the *entire* review into a single vector: the
last hidden state. That forces one fixed-size summary to carry everything, and the words
that actually decide sentiment ("wonderful", "awful") get diluted among hundreds of neutral
tokens. Attention instead keeps ALL hidden states and lets the model *learn which words to
look at*: it computes a relevance score for every time step, softmaxes them into weights
that sum to 1, and returns the weighted sum. So the classifier reads a summary that is
biased toward the informative words — and, as a bonus, those weights are interpretable
(example 04's visualize.py renders them as a heatmap).

Attention here is additive (Bahdanau): score_t = v^T tanh(W h_t), a small learned MLP over
each hidden state.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention pooling over all time steps."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)   # project each hidden state
        self.v = nn.Linear(hidden_dim, 1, bias=False)  # score each projected state

    def forward(
        self, hiddens: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """hiddens: (B, T, H), mask: (B, T) True on real tokens.

        Returns (context (B, H), weights (B, T)).
        """
        scores = self.v(torch.tanh(self.W(hiddens))).squeeze(-1)   # (B, T) raw relevance
        scores = scores.masked_fill(~mask, float("-inf"))          # pad -> 0 after softmax
        weights = torch.softmax(scores, dim=1)                     # (B, T) sum to 1 over time
        context = torch.bmm(weights.unsqueeze(1), hiddens).squeeze(1)  # (B, H) weighted sum
        return context, weights


class AttnBiLSTM(nn.Module):
    """Embedding -> BiLSTM -> attention pooling (or last-hidden) -> dropout -> linear."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 128,
        use_attention: bool = True,
        dropout: float = 0.5,
        pad_idx: int = 0,
        pretrained: torch.Tensor | None = None,
        freeze_embed: bool = False,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if pretrained is not None:
            self.embedding.weight.data.copy_(pretrained)
            self.embedding.weight.requires_grad = not freeze_embed

        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        out_dim = hidden_dim * 2  # bidirectional
        self.attention = AdditiveAttention(out_dim) if use_attention else None
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, 1)

    def forward(
        self, ids: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """ids: (B, T), lengths: (B,). Returns (logits (B,), attn_weights (B, T) or None)."""
        embedded = self.embedding(ids)                              # (B, T, E)
        packed = pack_padded_sequence(embedded, lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        packed_out, (hidden, _) = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True)  # (B, T, 2H)

        if self.use_attention:
            mask = ids[:, : outputs.size(1)] != self.pad_idx           # (B, T) real tokens
            pooled, weights = self.attention(outputs, mask)            # (B, 2H), (B, T)
        else:
            # Plain BiLSTM baseline: concatenate final forward + backward hidden states.
            pooled = torch.cat([hidden[-2], hidden[-1]], dim=1)        # (B, 2H)
            weights = None

        return self.fc(self.dropout(pooled)).squeeze(1), weights       # (B,), (B, T)|None
