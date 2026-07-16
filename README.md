# ai-practices-softito

Hands-on examples for each topic of the Softito AI course. Every example is a
self-contained folder with its own `README.md`, `requirements.txt`, runnable
`main.py`, and committed result plots — you can review the results without
running anything.

## Contents & results

### 1. Big Data — [`BigData/pyspark_sales_analytics/`](BigData/pyspark_sales_analytics/)

PySpark + Spark SQL analytics on a synthetic 2M-row e-commerce dataset:
explicit schemas, DataFrame API, temp views, joins, `LAG`/`ROW_NUMBER` window
functions, `explain()` query plans, and partitioned Parquet with partition
pruning. The dataset is generated locally (seeded, reproducible) — no downloads.

### 2. Deep Learning — [`DeepLearning/cnn_image_classification/`](DeepLearning/cnn_image_classification/)

CNN image classification on full CIFAR-10 with PyTorch, comparing a
from-scratch CNN against ImageNet transfer learning (mixed precision, AdamW +
OneCycleLR, train-only augmentation).

| model | trainable params | train time* | test accuracy |
|---|---:|---:|---:|
| SimpleCNN (from scratch, 20 epochs) | 620k | 311 s | 83.22% |
| ResNet18 (transfer, layer4 fine-tuned, 8 epochs) | 8.4M | 247 s | **92.71%** |

### 3. NLP — [`NLP/`](NLP/), the evolution of text classification

Five examples solving the **same task** (IMDB sentiment, 25k train / 25k test)
so every technique's accuracy is directly comparable:

| # | example | technique | test accuracy |
|---|---|---|---:|
| 01 | [`01_tfidf_text_classification`](NLP/01_tfidf_text_classification/) | TF-IDF (1+2-grams) + Logistic Regression | 89.96% |
| 02 | [`02_word_embeddings`](NLP/02_word_embeddings/) | Word2Vec / GloVe / FastText; averaged embeddings + LogReg | 84.32% |
| 03 | [`03_rnn_lstm_classifier`](NLP/03_rnn_lstm_classifier/) | vanilla RNN / LSTM / BiLSTM | 73.92 / 81.90 / 85.36% |
| 04 | [`04_lstm_with_attention`](NLP/04_lstm_with_attention/) | BiLSTM + additive attention (with word-level heatmaps) | 85.88% |
| 05 | [`05_transformer`](NLP/05_transformer/) | Transformer encoder from scratch · DistilBERT fine-tune | 83.48% · **91.17%** |

![NLP track results](NLP/05_transformer/outputs/nlp_track_capstone.png)

Notable side-by-sides along the way: FastText producing a vector for a
misspelled out-of-vocabulary word where Word2Vec fails (ex. 02), and attention
weights visibly concentrating on sentiment-bearing words like "wonderful" and
"awful" (ex. 04).

## Running the examples

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows
pip install -r <example>/requirements.txt
cd <example>
python main.py
```

- Deep-learning examples auto-detect CUDA and fall back to CPU (constants at
  the top of each script hold reduced CPU-friendly settings). PyTorch on
  Windows needs the CUDA wheel: `pip install torch torchvision --index-url
  https://download.pytorch.org/whl/cu124`.
- The Big Data example requires Java 8+; on Windows it fetches the Hadoop
  native binaries automatically on first run.

*Timings measured on an NVIDIA RTX 4070 Ti Super (16 GB).

---
Made for Softito. Created with love.
