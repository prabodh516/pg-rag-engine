from __future__ import annotations

from typing import Any

import psycopg

from ingest.config import Settings
from ingest.embed import embed_texts
from retrieval.hybrid import DEFAULT_CANDIDATE_LIMIT, DEFAULT_RESULT_LIMIT, hybrid_search
from retrieval.rerank import rerank_candidates


def retrieve(
    conn: psycopg.Connection,
    *,
    settings: Settings,
    tenant_id: str,
    query: str,
    metadata_filter: dict[str, Any] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Run Stage 1 hybrid search, then Stage 2 reranking down to top-k."""
    query_embedding = embed_texts([query], settings)[0]
    candidates = hybrid_search(
        conn,
        tenant_id=tenant_id,
        query_embedding=query_embedding,
        query_text=query,
        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
        result_limit=DEFAULT_RESULT_LIMIT,
        metadata_filter=metadata_filter,
    )
    ranked = rerank_candidates(query, candidates, settings, top_k=top_k)
    best_score = float(ranked[0]["rerank_score"]) if ranked else 0.0
    refused = best_score < settings.rerank_min_score
    return {
        "candidates": candidates,
        "chunks": ranked,
        "best_score": best_score,
        "refused": refused,
    }
