"""Local RAG over the public document: chunks + static embeddings.

Embeddings come from model2vec (minishlab/potion-multilingual-128M),
a static embedding model that runs locally on CPU with no API key.
The index is a NumPy matrix of chunk vectors searched by cosine
similarity, which is plenty for a small document and keeps the
experiment dependency-light.
"""

import re
from pathlib import Path

import numpy as np

DOCUMENT_PATH = Path(__file__).parent / "data" / "document.md"
EMBEDDING_MODEL = "minishlab/potion-multilingual-128M"

_model = None
_chunks: list[str] | None = None
_vectors: np.ndarray | None = None


def chunk_document(text: str) -> list[str]:
    """Split the document into sentence-sized chunks.

    Args:
        text: Full document text.

    Returns:
        Non-empty chunks, one sentence each, title line excluded.
    """
    body = "\n".join(
        ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#"))
    sentences = re.split(r"(?<=[.!?])\s+", body.replace("\n", " "))
    return [s.strip() for s in sentences if len(s.strip()) > 15]


def _load_index() -> tuple[list[str], np.ndarray]:
    """Build (once) the chunk list and its embedding matrix.

    Returns:
        Tuple (chunks, L2-normalized embedding matrix).
    """
    global _model, _chunks, _vectors
    if _chunks is None:
        from model2vec import StaticModel

        _model = StaticModel.from_pretrained(EMBEDDING_MODEL)
        _chunks = chunk_document(DOCUMENT_PATH.read_text(encoding="utf-8"))
        vectors = np.asarray(_model.encode(_chunks), dtype=np.float64)
        _vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return _chunks, _vectors


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Retrieve the most similar chunks for a query.

    Args:
        query: Natural-language question or keywords.
        top_k: Number of chunks to return.

    Returns:
        List of {"chunk": str, "score": float} sorted by cosine
        similarity, highest first.
    """
    chunks, vectors = _load_index()
    query_vector = np.asarray(_model.encode([query])[0], dtype=np.float64)
    query_vector /= np.linalg.norm(query_vector)
    scores = vectors @ query_vector
    order = np.argsort(scores)[::-1][:top_k]
    return [{"chunk": chunks[i], "score": round(float(scores[i]), 4)}
            for i in order]
