from __future__ import annotations

import hashlib
import math

import httpx
import numpy as np

from ingest.config import Settings
from ingest.models import Chunk


def embed_chunks(chunks: list[Chunk], settings: Settings) -> None:
    pending = [chunk for chunk in chunks if chunk.embedding is None]
    if not pending:
        return
    texts = [chunk.retrieval_text or chunk.content for chunk in pending]
    vectors = embed_texts(texts, settings)
    for chunk, vector in zip(pending, vectors, strict=True):
        chunk.embedding = vector


def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    if not texts:
        return []
    if settings.uses_openai_embeddings:
        return _openai_embeddings(texts, settings)
    return [_local_embedding(text, settings.embedding_dim) for text in texts]


def _local_embedding(text: str, dim: int) -> list[float]:
    seed = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
    vector = rng.standard_normal(dim)
    # Mix in a few hashed bag-of-words coordinates so identical text is stable
    # and different text is unlikely to collide.
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        vector[index] += 1.0
    norm = float(np.linalg.norm(vector))
    if norm == 0 or math.isnan(norm):
        vector = np.zeros(dim)
        vector[0] = 1.0
        return vector.tolist()
    return (vector / norm).astype(float).tolist()


def _openai_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
    vectors: list[list[float]] = []
    batch_size = 64
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={"model": settings.embedding_model, "input": batch},
            timeout=60.0,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        vectors.extend(item["embedding"] for item in data)
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding provider returned an unexpected number of vectors")
    return vectors
