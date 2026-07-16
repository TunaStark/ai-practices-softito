# 05 — Transformer Finale (from scratch + DistilBERT fine-tune)

The capstone of the NLP track, in two parts:

- **Part A** (`transformer_from_scratch.py`) — a Transformer encoder built by hand in plain
  PyTorch to show the math.
- **Part B** (`finetune_pretrained.py`) — fine-tune pretrained **DistilBERT**, the modern
  workflow that beats everything else in this repo.

`main.py` runs both, then prints the **final table of the whole NLP track** and saves it as
a bar chart — the portfolio's headline figure.

## What it demonstrates

- Scaled dot-product attention `softmax(QKᵀ/√d_k)V`, multi-head attention, sinusoidal
  positional encoding, position-wise FFN, residual + LayerNorm, and a 2-block encoder —
  each its own small class with shape-annotated comments (**no** `nn.Transformer` /
  `nn.MultiheadAttention`).
- `[CLS]`-style pooling for classification.
- Fine-tuning DistilBERT with a transparent manual loop + fp16 autocast.
- The complete progression: TF-IDF → avg-embeddings → RNN → LSTM → BiLSTM → BiLSTM+attn →
  scratch transformer → DistilBERT.

## The theory (5-10 sentences)

A transformer replaces recurrence with **self-attention**: every token computes a query,
key, and value, and attends to every other token via `softmax(QKᵀ/√d_k)V`. The `√d_k`
scaling keeps dot products from growing large and saturating the softmax. **Multiple heads**
attend in different subspaces at once, capturing different relations (negation, topic, …).
Because attention has no inherent notion of order, we add **sinusoidal positional
encodings** so the model knows token positions. Each encoder block wraps attention and a
position-wise feed-forward network in **residual connections + LayerNorm**, giving gradients
a clean path and stable activations. Self-attention wins over RNNs on two axes:
**parallelism** (all positions computed at once, not step-by-step) and **O(1) path length**
between any two tokens (vs O(distance) in an RNN), so long-range dependencies are easy to
learn. **Pretraining** then changes everything: DistilBERT already learned language from
billions of words, so a couple of fine-tuning epochs on our labels beats any model trained
from scratch here — the "pretrain then fine-tune" paradigm that defines modern NLP.

## Install & run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py
```

Auto-detects CUDA and prints the device. GPU defaults: Part A full 25k/25k, 8 epochs; Part B
full 25k, 2 epochs, batch 32, fp16. **Without CUDA** it falls back to a 5,000-example subset
for Part B and prints an ETA warning (DistilBERT on CPU is slow). Part B downloads the
DistilBERT checkpoint on first run (cached). The MISSING/UNEXPECTED key report at load time
is expected — the pretraining head is dropped and a fresh classification head is added.

## Expected output

On an RTX 4070 Ti Super (~3 min total):

| technique    | test_acc |
|--------------|----------|
| TF-IDF       | 0.8996   |
| Avg-Embed    | 0.8432   |
| RNN          | 0.7392   |
| LSTM         | 0.8190   |
| BiLSTM       | 0.8536   |
| BiLSTM+Attn  | 0.8588   |
| Scratch-TF   | ~0.835   |
| **DistilBERT** | **~0.912** |

Artifacts in `outputs/`: `nlp_track_capstone.png` (the bar chart), `final_results.csv`.

## What I learned

- **Pretraining is the whole game**: DistilBERT (~0.91) tops every from-scratch model in the
  track after just 2 epochs, because it starts already understanding English.
- A **small 2-layer transformer trained from scratch on 25k reviews (~0.835) does not
  automatically beat the classics** — it even trails TF-IDF and BiLSTM here. Transformers
  shine at scale (data + params + pretraining), not by architecture alone. An honest and
  important lesson.
- Implementing attention by hand demystifies it: it is just three linear projections, a
  scaled dot product, a softmax, and a weighted sum.
- fp16 autocast gives a near-free ~2× speedup on RTX cards.

## The NLP track in one line

Bag-of-words got us to ~0.90 for free; sequence models and attention taught the machinery of
modern NLP; and pretraining (DistilBERT) is what actually pushes accuracy higher — the same
arc the field itself followed.
