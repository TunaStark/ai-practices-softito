"""Ingestion: repo markdown -> chunks -> embeddings -> FAISS index.

Pipeline
--------
1. Glob every markdown file in the repo (skipping virtualenvs, .git, and this
   example's own artefacts).
2. Chunk each file BY HEADING, then split any oversized section into ~500-token
   windows with overlap.
   CHUNKING TRADE-OFF: chunks too *small* fragment an idea across many vectors and
   the answer's context gets split up; chunks too *large* dilute the embedding (one
   vector must represent many topics) and hurt retrieval precision. Heading-aware
   ~500-token chunks with a small overlap keep each chunk about one topic while the
   overlap avoids cutting a fact exactly at a boundary.
3. Embed with sentence-transformers all-MiniLM-L6-v2 (GPU if available).
4. Store the normalised vectors in a FAISS index + a JSON sidecar of chunk metadata.

A cache check skips the whole thing if the index already exists and the source
files are unchanged (verified via a fingerprint of paths + sizes + mtimes).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# --- Constants --------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 500          # target chunk size (approx; see _approx_tokens)
CHUNK_OVERLAP_TOKENS = 60   # overlap so facts are not cut at a boundary
CHARS_PER_TOKEN = 4         # rough English heuristic (~4 chars/token)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]          # .../ai-practices-softito
INDEX_DIR = SCRIPT_DIR / "index"
INDEX_PATH = INDEX_DIR / "corpus.faiss"
META_PATH = INDEX_DIR / "chunks.json"
FINGERPRINT_PATH = INDEX_DIR / "fingerprint.txt"

# Directories whose markdown is NOT part of our corpus.
EXCLUDE_PARTS = {".venv", "venv", ".git", "node_modules", "__pycache__"}
# Untracked local working files: not in the repo for anyone who clones it, so
# indexing them would make retrieval behave differently on other machines.
EXCLUDE_NAMES = {"PLAN.md"}


def _device() -> str:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return dev


def find_markdown() -> list[Path]:
    """All repo markdown files, excluding vendored/generated directories."""
    files = [
        p for p in REPO_ROOT.rglob("*.md")
        if not (EXCLUDE_PARTS & set(p.parts)) and p.name not in EXCLUDE_NAMES
    ]
    return sorted(files)


def _fingerprint(files: list[Path]) -> str:
    """Stable hash of the source set: path + size + mtime for each file."""
    h = hashlib.sha256()
    for f in files:
        stat = f.stat()
        h.update(str(f.relative_to(REPO_ROOT)).encode())
        h.update(str(stat.st_size).encode())
        h.update(str(int(stat.st_mtime)).encode())
    return h.hexdigest()


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _split_by_headings(text: str) -> list[str]:
    """Split markdown into sections at ATX headings (#, ##, ...), keeping the
    heading attached to its body so each section carries its own context."""
    parts = re.split(r"(?m)^(?=#{1,6}\s)", text)
    return [p for p in parts if p.strip()]


def _window_section(section: str) -> list[str]:
    """Split an oversized section into ~CHUNK_TOKENS windows with overlap."""
    if _approx_tokens(section) <= CHUNK_TOKENS:
        return [section.strip()]

    max_chars = CHUNK_TOKENS * CHARS_PER_TOKEN
    overlap_chars = CHUNK_OVERLAP_TOKENS * CHARS_PER_TOKEN
    chunks: list[str] = []
    start = 0
    while start < len(section):
        end = start + max_chars
        chunks.append(section[start:end].strip())
        if end >= len(section):
            break
        start = end - overlap_chars  # step back for overlap
    return [c for c in chunks if c]


def chunk_file(path: Path) -> list[dict[str, object]]:
    """Return chunk dicts {text, source, chunk_id} for one markdown file."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    source = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
    chunks: list[dict[str, object]] = []
    for section in _split_by_headings(text):
        for window in _window_section(section):
            if window:
                chunks.append({"text": window, "source": source, "chunk_id": len(chunks)})
    return chunks


def build_or_load() -> tuple[faiss.Index, list[dict[str, object]], SentenceTransformer]:
    """Build the index (or load the cached one) and return (index, metadata, model)."""
    INDEX_DIR.mkdir(exist_ok=True)
    files = find_markdown()
    if not files:
        raise RuntimeError(f"No markdown files found under {REPO_ROOT}")

    fp = _fingerprint(files)
    device = _device()
    print(f"[ingest] device for embeddings: {device}")
    model = SentenceTransformer(EMBED_MODEL, device=device)

    # --- Cache check --------------------------------------------------------
    if INDEX_PATH.exists() and META_PATH.exists() and FINGERPRINT_PATH.exists():
        if FINGERPRINT_PATH.read_text().strip() == fp:
            print(f"[ingest] cache hit — loading existing index ({INDEX_PATH.name})")
            index = faiss.read_index(str(INDEX_PATH))
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            return index, meta, model
        print("[ingest] sources changed — rebuilding index")

    # --- Build --------------------------------------------------------------
    print(f"[ingest] chunking {len(files)} markdown files...")
    meta: list[dict[str, object]] = []
    for f in files:
        meta.extend(chunk_file(f))
    print(f"[ingest] produced {len(meta)} chunks; embedding...")

    texts = [m["text"] for m in meta]
    # normalize_embeddings=True lets us use inner-product FAISS as cosine similarity.
    embeddings = model.encode(
        texts, batch_size=64, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product on unit vectors
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    FINGERPRINT_PATH.write_text(fp, encoding="utf-8")
    print(f"[ingest] saved index -> {INDEX_PATH}")
    return index, meta, model


if __name__ == "__main__":
    build_or_load()
