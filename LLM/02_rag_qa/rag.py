"""Retrieval-Augmented Generation over the repo's own docs.

retrieve(query, k) — embed the query, FAISS top-k, return chunks + sources.
answer(query)      — build a GROUNDED prompt from the retrieved chunks and ask the
                     local LLM to answer ONLY from that context, with citations.
answer_no_context  — the same LLM WITHOUT retrieval, to expose hallucination.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ingest import build_or_load
from llm import chat

TOP_K = 4  # how many chunks to retrieve; enough context without diluting the prompt

# Loaded once at import so demos share a single index + embedding model.
_INDEX, _META, _MODEL = build_or_load()


@dataclass
class Retrieved:
    text: str
    source: str
    score: float


def retrieve(query: str, k: int = TOP_K) -> list[Retrieved]:
    """Embed the query and return the top-k most similar chunks."""
    q = _MODEL.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    scores, idxs = _INDEX.search(q, k)
    out: list[Retrieved] = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        m = _META[idx]
        out.append(Retrieved(text=str(m["text"]), source=str(m["source"]), score=float(score)))
    return out


_GROUNDED_SYSTEM = (
    "You answer questions about a code repository using ONLY the provided context. "
    "Rules:\n"
    "1. Use ONLY facts found in the context. Do not use outside knowledge.\n"
    "2. If the answer is not in the context, reply exactly: "
    "\"I could not find this in the provided context.\"\n"
    "3. Cite the source file in parentheses for every claim, e.g. (README.md)."
)


def _format_context(chunks: list[Retrieved]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[source: {c.source}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def answer(query: str) -> tuple[str, list[Retrieved]]:
    """Grounded RAG answer. Returns (answer_text, retrieved_chunks)."""
    chunks = retrieve(query)
    context = _format_context(chunks)
    messages = [
        {"role": "system", "content": _GROUNDED_SYSTEM},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {query}"},
    ]
    return chat(messages), chunks


def answer_no_context(query: str) -> str:
    """Bare LLM, no retrieval — the contrast that exposes hallucination."""
    messages = [
        {"role": "system", "content": "You answer questions about a code repository."},
        {"role": "user", "content": query},
    ]
    return chat(messages)
