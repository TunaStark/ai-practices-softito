# 02 — RAG: Question-Answering over This Repo

A Retrieval-Augmented Generation system whose corpus is **this repository's own
markdown** (the README docs of every example, globbed at runtime). It answers
questions about the repo by *retrieving* relevant chunks and grounding a local LLM
on them — and, crucially, declines when the answer is not in the corpus.

- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers, GPU if available).
- **Vector store:** FAISS (inner product on unit-normalised vectors = cosine).
- **Generator:** `qwen2.5:7b-instruct` via local [Ollama](https://ollama.com). No API keys.

## Architecture

```
  repo *.md ──► chunk (by heading, ~500 tok + overlap) ──► embed (MiniLM)
                                                              │
                                                              ▼
   question ──► embed ──► FAISS top-k ──► retrieved chunks ──► grounded prompt ──► LLM ──► answer + citations
```

## Theory (5–10 sentences)

A pretrained LLM only knows what was in its training data, frozen at some cutoff —
it knows nothing about *this* repo, and when asked it will confidently guess. RAG
fixes this by separating **memory** from **reasoning**: we store the knowledge
externally as vectors and inject only the relevant pieces into the prompt at query
time. Documents are split into chunks and embedded into a vector space where
semantic similarity becomes geometric closeness, so a question retrieves the passages
that *mean* the same thing, not just those sharing keywords. At query time we embed
the question, take the top-k nearest chunks from FAISS, and paste them into the
prompt as `CONTEXT` with a strict instruction: *answer only from the context, cite
the source, and say so if it isn't there.* This grounding gives three wins over a
bare LLM — **freshness** (new docs need only re-indexing, not retraining),
**attribution** (every claim cites a file), and **honesty** (it can refuse instead
of hallucinating). The **chunking trade-off** is central: chunks too small fragment
one idea across many vectors; too large and a single vector must represent several
topics, blurring retrieval — heading-aware ~500-token chunks with a small overlap
balance the two.

### When RAG beats fine-tuning

- The knowledge **changes often** (docs, tickets, code) — re-index, don't retrain.
- You need **citations / auditability** — RAG points at the source file.
- You need **honesty about gaps** — a grounded prompt can decline.
- Fine-tuning is better for teaching new *skills / style / format*; RAG is better
  for injecting *facts*. They are complementary, not rivals.

## Install & run

PyTorch needs the CUDA wheel on Windows (sentence-transformers depends on it):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

ollama pull qwen2.5:7b-instruct     # start Ollama first (https://ollama.com)
python main.py                      # < 10 min; embeds on GPU, prints the device
```

The FAISS index is cached under `index/`. A fingerprint of the source files (paths +
sizes + mtimes) is stored alongside it, so re-runs **skip ingestion** unless a
markdown file changed.

## Expected output

Three demos and an eval. Highlights from a measured run:

**Demo 1 — grounded RAG** cites its sources:
```
Q: Which model won the churn bake-off?
A: LogisticRegression won the churn bake-off. (MachineLearning/01_supervised_classification/README.md)
```

**Demo 2 — the contrast (no retrieval)** — the bare LLM cannot answer and waffles:
```
Q: Which base model does the SLM LoRA example fine-tune?
   [no-RAG] The SLM LoRA example typically fine-tunes a model from the LLaMA family...  # WRONG — it's SmolLM2-360M
```

**Demo 3 — honesty** — a question the repo cannot answer:
```
Q: Which AWS region is the production cluster deployed to?
A: I could not find this in the provided context.   -> declined correctly: True
```

**Eval (8 gold questions):**
```
Retrieval hit rate:   7/8 = 88%
Answer correctness:   5/8 = 62%
```

## What I learned

- **RAG turns "confidently wrong" into "grounded or honest."** The same model that
  invented a LLaMA base model in Demo 2 cited the correct `SmolLM2-360M` once
  retrieval fed it the right chunk.
- **Retrieval and generation fail independently.** The 88% vs 62% gap is the lesson:
  one question retrieved the right chunk yet the model still over-cautiously declined,
  and another answered "2 million" where the gold string was "2M". Measuring both
  rates separately shows *where* a RAG pipeline is weak — retriever or generator.
- **Chunking is the highest-leverage knob.** The one retrieval miss (an accuracy
  buried in a table) is a chunking artefact: table rows lose their heading context
  when split. Better structure-aware chunking would recover it.
- **Grounding is a prompt contract.** "Answer only from context; cite; else decline"
  is what makes the honesty win possible — without it the model falls back to its
  parametric guesses.
