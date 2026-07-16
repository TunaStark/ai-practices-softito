# 02 — Word Embeddings (Word2Vec vs FastText vs GloVe)

Example 02 of the NLP track. TF-IDF (example 01) treated every word as an isolated column
with no notion of meaning. **Word embeddings** fix that: they map each word to a dense
vector where geometry encodes meaning — similar words cluster, and directions capture
relations. This example trains two embeddings on IMDB text, loads a pretrained one, and
compares them on the same task.

## What it demonstrates

- Building a tokenized corpus from raw IMDB reviews (**self-supervised** — labels unused).
- Training **Word2Vec** (skip-gram) and **FastText** with gensim.
- FastText's killer feature: a usable vector for the **out-of-vocabulary** misspelling
  `fantasttic`, where Word2Vec raises `KeyError`.
- Loading pretrained **GloVe** (`glove-wiki-gigaword-100`, cached).
- Nearest-neighbor and analogy (`king - man + woman`) comparison across all three.
- **PCA 2D plot** of ~30 sentiment/movie words per embedding.
- Bonus bridge: averaged-embedding document vectors + LogisticRegression vs the TF-IDF
  baseline.

## The theory (5-10 sentences)

An embedding maps each word to a dense vector (here 100-dim) learned so that words used in
similar contexts get similar vectors — the *distributional hypothesis*: "you shall know a
word by the company it keeps". **Word2Vec** learns this from *local* context windows: the
skip-gram variant predicts each neighbor word from the center word, using negative sampling
to stay cheap. **FastText** extends Word2Vec by representing a word as the sum of its
character n-gram vectors, so it can build a vector for a word it never saw from shared
subwords — invaluable for typos and morphology. **GloVe** instead factorizes a *global*
word-word co-occurrence matrix, baking in corpus-wide statistics in one shot rather than
one window at a time. All three land in geometrically similar spaces where analogies work
as vector arithmetic (`king - man + woman ≈ queen`). Averaging a document's word vectors
gives a fixed-size dense representation for classification, but it discards word order —
which is exactly the limitation the LSTM and transformer examples set out to fix.

## Install & run

```bash
pip install -r requirements.txt
python main.py
```

CPU-only. ~2 min to train the embeddings; the **first run downloads GloVe (~130 MB)** via
gensim and caches it (wrapped in try/except with a clear offline message). Word2Vec is
saved to `outputs/word2vec.model` — **example 03 loads this file** to initialize its
embedding layer.

## Expected output

- OOV demo: Word2Vec → `KeyError`; FastText → vector for `fantasttic`, nearest neighbors
  `['fantastic', 'fantastical', 'fantastically']`.
- Analogy `king - man + woman`: Word2Vec → **queen**, GloVe → **queen, monarch, throne**
  (FastText leans on subwords, so it lands on `princess` — a nice illustration of the
  trade-off).
- Neighbors (probe → top matches), e.g. `great → wonderful, fine, good, terrific`;
  `boring → dull, pointless, tedious`.
- Bonus classifier: **avg-Word2Vec + LogReg ≈ 0.843** vs **TF-IDF baseline 0.8996**.
- Artifacts in `outputs/`: `embeddings_pca.png`, `word2vec.model`.

## What I learned

- Embeddings genuinely encode meaning: neighbors and the `king→queen` analogy work on
  vectors trained on just 20k reviews.
- **FastText > Word2Vec for rare/misspelled words** thanks to subwords, but its subword
  bias can hurt pure-semantic analogies (`princess` instead of `queen`).
- **Pretrained GloVe** (6B tokens) gives cleaner neighborhoods than anything trained on the
  small IMDB corpus — more data wins.
- Averaging embeddings **loses to the TF-IDF bigram baseline** (0.843 vs 0.900): a dense
  but order-blind document vector throws away the phrase-level signal. That gap is the
  motivation for the sequence models in examples 03–05.
