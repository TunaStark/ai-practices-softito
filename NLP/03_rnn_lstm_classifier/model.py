"""RNN / LSTM sentiment classifier — one configurable module for both.

PEDAGOGICAL CORE — why LSTM beats vanilla RNN
---------------------------------------------
A vanilla RNN updates its hidden state as h_t = tanh(W_x x_t + W_h h_{t-1}). To learn a
dependency across T steps, gradients must flow back through T repeated multiplications by
W_h. If W_h's eigenvalues are < 1 the gradient shrinks geometrically toward zero (the
"vanishing gradient" problem) and the network cannot learn long-range dependencies; if > 1
it explodes. On a 256-token review, an early word ("not") can no longer influence the
prediction — fatal for sentiment.

The LSTM fixes this with a separate **cell state** c_t and three **gates**:
  - forget gate f_t : how much of the old cell state to keep,
  - input gate  i_t : how much new candidate info to write,
  - output gate o_t : how much of the cell state to expose as the hidden state.
The cell update c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t is *additive*, so gradients flow back
along the cell state with only element-wise gate multiplications — no repeated W_h matmul.
This "constant error carousel" is what lets LSTMs remember hundreds of steps back.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNNClassifier(nn.Module):
    """Embedding -> (bi)RNN/LSTM -> last hidden state -> dropout -> linear.

    One class covers vanilla RNN, LSTM, and their bidirectional variants via flags.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 128,
        rnn_type: str = "lstm",       # "rnn" or "lstm"
        bidirectional: bool = False,
        dropout: float = 0.5,
        pad_idx: int = 0,
        pretrained: torch.Tensor | None = None,
        freeze_embed: bool = False,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if pretrained is not None:
            # Load Word2Vec vectors from example 02; freeze to use as-is or fine-tune.
            self.embedding.weight.data.copy_(pretrained)
            self.embedding.weight.requires_grad = not freeze_embed

        if rnn_type == "lstm":
            self.rnn: nn.Module = nn.LSTM(
                embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional,
            )
        elif rnn_type == "rnn":
            self.rnn = nn.RNN(
                embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional,
                nonlinearity="tanh",
            )
        else:
            raise ValueError(f"rnn_type must be 'rnn' or 'lstm', got {rnn_type!r}")

        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, 1)  # single logit for binary sentiment

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """ids: (B, T) padded token ids, lengths: (B,) real lengths. Returns (B,) logits."""
        embedded = self.embedding(ids)                      # (B, T, E)
        # Pack so the RNN skips <pad> steps; lengths must be on CPU for pack_padded_sequence.
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        if self.rnn_type == "lstm":
            _, (hidden, _) = self.rnn(packed)               # hidden: (num_dirs, B, H)
        else:
            _, hidden = self.rnn(packed)

        if self.bidirectional:
            # Concatenate the last forward and backward hidden states.
            last = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (B, 2H)
        else:
            last = hidden[-1]                                  # (B, H)

        return self.fc(self.dropout(last)).squeeze(1)          # (B,)
