# 03 — RNN vs LSTM vs BiLSTM (sequence models)

Example 03 of the NLP track. Examples 01–02 were **order-blind** (bag-of-words / averaged
embeddings). A recurrent network reads the review token-by-token, carrying a hidden state,
so word **order and context** finally matter ("not good" ≠ "good"). We train three configs
with identical hyperparameters to isolate the architecture effect.

## What it demonstrates

- A full PyTorch text pipeline: tokenize → build vocab (`min_freq`, `<pad>`/`<unk>`) →
  truncate/pad to `MAX_LEN=256` → `DataLoader` with a `collate_fn` that returns real
  lengths for `pack_padded_sequence`.
- One configurable model class covering **vanilla RNN**, **LSTM**, and **BiLSTM**.
- Why vanilla RNNs suffer **vanishing gradients** and how the **LSTM cell + gates** fix it
  (explained in `model.py`'s docstring — the pedagogical core).
- Optional **Word2Vec initialization** of the embedding layer from example 02's saved
  model (freeze/fine-tune flag).
- Validation-accuracy curves + a final table placing the sequence models against the
  TF-IDF and averaged-embedding baselines.

## The theory (5-10 sentences)

A recurrent net processes a sequence one step at a time: `h_t = f(x_t, h_{t-1})`, so the
hidden state is a running summary of everything read so far. Training uses backpropagation
through time, which unrolls the network across all T steps. In a **vanilla RNN** the
gradient must pass through T repeated multiplications by the same recurrent weight matrix;
if its eigenvalues are below 1 the gradient **vanishes** and early tokens cannot influence
the output — fatal on a 256-token review. The **LSTM** adds a separate cell state updated
*additively* through **forget/input/output gates**, creating a "constant error carousel"
that lets gradients survive across long ranges. A **bidirectional** LSTM runs two LSTMs
(left-to-right and right-to-left) and concatenates them, so each position sees both past
and future context. We take the last hidden state (both directions for BiLSTM) and pass it
through dropout and a linear layer to a single sentiment logit. Packing padded sequences
ensures the RNN never wastes computation on `<pad>` tokens.

## Install & run

```bash
# PyTorch needs the CUDA wheel on Windows:
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py
```

The script **auto-detects CUDA** and prints the device. GPU defaults: full 25k train / 25k
test, 8 epochs, batch 128. Without CUDA it falls back to a 10k subset / 3 epochs / batch 64
(constants at the top of `main.py`). Run **example 02 first** to enable Word2Vec embedding
init (otherwise it uses random init with a friendly message).

## Expected output

On an RTX 4070 Ti Super (~3 min total, Word2Vec-initialized embeddings):

| model                        | test_acc |
|------------------------------|----------|
| TF-IDF+LogReg (ex01)         | 0.8996   |
| Avg-Word2Vec+LogReg (ex02)   | 0.8432   |
| Vanilla RNN                  | 0.739    |
| LSTM                         | 0.819    |
| BiLSTM                       | 0.854    |

Artifacts in `outputs/`: `accuracy_curves.png`, `results_table.csv`.
(Exact numbers vary slightly run to run.)

## What I learned

- **The LSTM > vanilla RNN gap is real and visible**: the vanilla RNN's validation accuracy
  is erratic and *drops* while its train accuracy climbs — the textbook signature of
  vanishing gradients failing to capture long-range sentiment.
- **BiLSTM > LSTM**: reading both directions gives the best recurrent result here.
- Interestingly the recurrent models still **trail the TF-IDF bigram baseline** on this
  dataset — sentiment is largely a lexical (which-words) problem, and 25k reviews is small.
  This is honest: fancier isn't automatically better, and it sets up why **attention**
  (ex04) and **transformers** (ex05) are needed to pull clearly ahead.
- Gradient clipping matters for the vanilla RNN to avoid exploding gradients.
