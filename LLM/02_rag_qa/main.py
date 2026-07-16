"""RAG demo: answer questions about THIS repository from its own markdown docs.

Three demos + a tiny eval:
  1. Questions the corpus CAN answer (grounded RAG: answer + retrieved sources).
  2. The killer contrast: the same questions WITHOUT retrieval (bare LLM).
  3. A question the corpus CANNOT answer (grounded prompt should decline).
  Eval: for 8 questions with known gold facts, report retrieval-hit and
        answer-correctness rates.

Run:  python main.py
"""

from __future__ import annotations

import random
import sys

# Repo docs contain non-ASCII (names, arrows); force UTF-8 console on Windows.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from rag import answer, answer_no_context, retrieve

SEED = 42
random.seed(SEED)

# --- Eval set: question -> gold fact (a distinctive substring that MUST appear
#     in a correct, grounded answer and in the retrieved context). -------------
EVAL: list[dict[str, str]] = [
    {"q": "Which model won the churn bake-off?", "gold": "LogisticRegression"},
    {"q": "What test AUC did the winning churn model reach?", "gold": "0.841"},
    {"q": "What accuracy did DistilBERT get in the transformer example?", "gold": "0.91"},
    {"q": "Which base model does the SLM LoRA example fine-tune?", "gold": "SmolLM2-360M"},
    {"q": "Which port does the nginx API gateway publish in the Docker example?", "gold": "8080"},
    {"q": "What accuracy did the BiLSTM with attention model achieve?", "gold": "85.88"},
    {"q": "At what rate does the 'at-risk newcomers' segment churn?", "gold": "53%"},
    {"q": "How large is the synthetic dataset in the PySpark BigData example?", "gold": "2M"},
]

# Five questions for the readable demos (a subset of the eval set).
DEMO_QUESTIONS = [e["q"] for e in EVAL[:5]]

# A question the repo does NOT answer — RAG's honesty test.
UNANSWERABLE = "Which AWS region is the production cluster deployed to?"

REFUSAL_MARKER = "could not find this in the provided context"


def demo1_grounded() -> None:
    print("=" * 70)
    print("DEMO 1 — grounded RAG (answer ONLY from retrieved repo docs)")
    print("=" * 70)
    for q in DEMO_QUESTIONS:
        ans, chunks = answer(q)
        print(f"\nQ: {q}")
        print(f"A: {ans}")
        print("   retrieved sources: " + ", ".join(f"{c.source} ({c.score:.2f})" for c in chunks))


def demo2_contrast() -> None:
    print("\n" + "=" * 70)
    print("DEMO 2 — the killer contrast: SAME questions with NO retrieval")
    print("=" * 70)
    print("(watch the bare LLM guess/hallucinate where RAG cited a source)")
    for q in DEMO_QUESTIONS:
        bare = answer_no_context(q).replace("\n", " ")
        print(f"\nQ: {q}")
        print(f"   [no-RAG] {bare[:300]}")


def demo3_honesty() -> None:
    print("\n" + "=" * 70)
    print("DEMO 3 — a question the corpus CANNOT answer (RAG should decline)")
    print("=" * 70)
    ans, chunks = answer(UNANSWERABLE)
    print(f"\nQ: {UNANSWERABLE}")
    print(f"A: {ans}")
    declined = REFUSAL_MARKER in ans.lower()
    print(f"   -> declined correctly: {declined}")


def run_eval() -> None:
    print("\n" + "=" * 70)
    print("EVAL — retrieval hit rate & answer correctness (8 gold questions)")
    print("=" * 70)
    hits = 0
    correct = 0
    for e in EVAL:
        q, gold = e["q"], e["gold"]
        ans, chunks = answer(q)
        retrieved_text = " ".join(c.text for c in chunks).lower()
        hit = gold.lower() in retrieved_text
        ok = gold.lower() in ans.lower()
        hits += hit
        correct += ok
        print(f"[{'HIT ' if hit else 'miss'}|{'OK ' if ok else 'BAD'}] gold={gold!r:22} q={q}")
    n = len(EVAL)
    print(f"\nRetrieval hit rate:   {hits}/{n} = {hits / n:.0%}")
    print(f"Answer correctness:   {correct}/{n} = {correct / n:.0%}")


def main() -> None:
    demo1_grounded()
    demo2_contrast()
    demo3_honesty()
    run_eval()


if __name__ == "__main__":
    main()
