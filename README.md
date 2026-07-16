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

### 4. EDA — [`EDA/`](EDA/)

| example | dataset | focus |
|---|---|---|
| [`01_eda_fundamentals`](EDA/01_eda_fundamentals/) | Titanic | a reusable 7-step EDA checklist (quality → univariate → bivariate → correlations → outliers → findings) |
| [`02_advanced_eda`](EDA/02_advanced_eda/) | IBM Telco churn | messy real data: dtype traps, missingness analysis (MCAR/MAR), statistical tests, leakage hunt, business findings |

### 5. Machine Learning — [`MachineLearning/`](MachineLearning/)

| # | example | technique | headline result |
|---|---|---|---|
| 01 | [`01_supervised_classification`](MachineLearning/01_supervised_classification/) | Pipelines, 4-model bake-off, Optuna, threshold tuning, SHAP | LogisticRegression wins: test AUC 0.841 |
| 02 | [`02_supervised_regression`](MachineLearning/02_supervised_regression/) | baselines → Ridge/Lasso → gradient boosting, residual diagnostics | LightGBM: RMSE 0.44, R² 0.852 |
| 03 | [`03_unsupervised`](MachineLearning/03_unsupervised/) | KMeans/DBSCAN/hierarchical segmentation; PCA/t-SNE/UMAP | "at-risk newcomers" segment churns at 53% vs 26.5% base |
| 04 | [`04_anomaly_detection`](MachineLearning/04_anomaly_detection/) | IsolationForest / LOF / One-Class SVM | precision@8 = 1.00 on corrupted Wine rows |

A fun cross-example insight: on this tabular churn problem the humble logistic
regression beat XGBoost and LightGBM in a fair 5-fold bake-off — a reminder to
always include simple baselines. The fitted pipelines from ML 01/02 are saved
under `models/` and served by the upcoming Docker microservices example.

### 6. Docker — [`DockerML/ml_microservices/`](DockerML/ml_microservices/)

The ML models from examples 5.01/5.02, deployed as microservices: two
Flask + gunicorn model APIs (pydantic-validated) behind an **nginx API
gateway**, orchestrated with Docker Compose. Only the gateway publishes a
port — the model containers are unreachable from the host, which is the
microservice point. Non-root containers, layer-cached builds, healthchecks.

```
client ──:8080──> nginx gateway ──> churn-service   (:8000, internal)
                                └─> housing-service (:8000, internal)
```

Run it: `docker compose up --build`, then `python client.py`.

### 7. SLM — [`SLM/01_slm_lora_finetune/`](SLM/01_slm_lora_finetune/)

LoRA fine-tuning of **SmolLM2-360M** on consumer hardware: the raw base model
(which only predicts next tokens — it rambles and invents fake Q&A) is turned
into an instruction follower by training **0.9% of its weights** (3.28M params,
~4 minutes on the GPU). The committed 13 MB adapter is all it takes — clone the
repo and `python merge_and_chat.py` to chat with it. Before/after generations:
[`outputs/before_after.md`](SLM/01_slm_lora_finetune/outputs/before_after.md).

### 8. LLM — [`LLM/`](LLM/), local models via Ollama (no API keys)

All three run `qwen2.5:7b-instruct` locally through Ollama's OpenAI-compatible API.

| # | example | what it shows | headline result |
|---|---|---|---|
| 01 | [`01_prompt_engineering`](LLM/01_prompt_engineering/) | 5 techniques **measured** on 2 labelled tasks | CoT: math 50→100% at ~7× latency; "expert persona" *hurt* accuracy |
| 02 | [`02_rag_qa`](LLM/02_rag_qa/) | RAG over this repo's own docs (MiniLM + FAISS), with citations | retrieval hit rate 88% vs answer correctness 62% — the generator, not the retriever, is the bottleneck |
| 03 | [`03_structured_output_tools`](LLM/03_structured_output_tools/) | pydantic-validated extraction + a hand-written tool-calling agent loop | 6/6 parse success; multi-tool questions traced end to end |

Setup once: install [Ollama](https://ollama.com), then `ollama pull qwen2.5:7b-instruct`.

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
