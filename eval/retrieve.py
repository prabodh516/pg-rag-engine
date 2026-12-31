from __future__ import annotations

from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from ingest.config import Settings
from ingest.db import tenant_transaction
from ingest.embed import embed_texts
from retrieval.hybrid import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_RESULT_LIMIT,
    _prepare_search_transaction,
    hybrid_search,
)
from retrieval.rerank import rerank_candidates


STAGES = ("dense", "lexical", "hybrid", "hybrid_rerank")
RECALL_K = 10
GENERATION_K = 5

DENSE_SQL = """
SELECT
    c.tenant_id,
    c.doc_id,
    c.chunk_id,
    c.chunk_index,
    c.page_num,
    c.page_end,
    c.content,
    c.contextual_header,
    c.retrieval_text,
    c.metadata,
    row_number() OVER (
        ORDER BY c.embedding <=> %(query_embedding)s::vector(1536), c.chunk_id
    ) AS dense_rank,
    NULL::bigint AS lexical_rank,
    1.0 / (60 + row_number() OVER (
        ORDER BY c.embedding <=> %(query_embedding)s::vector(1536), c.chunk_id
    )) AS rrf_score
FROM chunks c
WHERE %(metadata_filter)s::jsonb = '{}'::jsonb
   OR c.metadata @> %(metadata_filter)s::jsonb
ORDER BY c.embedding <=> %(query_embedding)s::vector(1536), c.chunk_id
LIMIT %(result_limit)s
"""

LEXICAL_SQL = """
SELECT
    c.tenant_id,
    c.doc_id,
    c.chunk_id,
    c.chunk_index,
    c.page_num,
    c.page_end,
    c.content,
    c.contextual_header,
    c.retrieval_text,
    c.metadata,
    NULL::bigint AS dense_rank,
    row_number() OVER (
        ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %(query_text)s)) DESC,
                 c.chunk_id
    ) AS lexical_rank,
    ts_rank_cd(
        c.tsv,
        websearch_to_tsquery('english', %(query_text)s)
    ) AS rrf_score
FROM chunks c
WHERE btrim(%(query_text)s) <> ''
  AND c.tsv @@ websearch_to_tsquery('english', %(query_text)s)
  AND (
      %(metadata_filter)s::jsonb = '{}'::jsonb
      OR c.metadata @> %(metadata_filter)s::jsonb
  )
ORDER BY rrf_score DESC, c.chunk_id
LIMIT %(result_limit)s
"""


def run_stage(
    conn: psycopg.Connection,
    *,
    settings: Settings,
    tenant_id: str,
    query: str,
    stage: str,
    metadata_filter: dict[str, Any] | None = None,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    result_limit: int = DEFAULT_RESULT_LIMIT,
) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"Unsupported evaluation stage: {stage}")

    query_embedding = None
    if stage != "lexical":
        query_embedding = embed_texts([query], settings)[0]

    if stage == "dense":
        ranked = _dense_search(
            conn,
            tenant_id=tenant_id,
            query_embedding=query_embedding or [],
            metadata_filter=metadata_filter,
            result_limit=result_limit,
        )
    elif stage == "lexical":
        ranked = _lexical_search(
            conn,
            tenant_id=tenant_id,
            query_text=query,
            metadata_filter=metadata_filter,
            result_limit=result_limit,
        )
    else:
        ranked = hybrid_search(
            conn,
            tenant_id=tenant_id,
            query_embedding=query_embedding or [],
            query_text=query,
            candidate_limit=candidate_limit,
            result_limit=result_limit,
            metadata_filter=metadata_filter,
        )

    stage1 = [dict(row) for row in ranked]
    if stage == "hybrid_rerank":
        final = rerank_candidates(query, stage1, settings, top_k=GENERATION_K)
        generation_chunks = list(final)
    else:
        final = stage1
        generation_chunks = _score_generation_window(query, stage1[:GENERATION_K], settings)

    best_score = 0.0
    if generation_chunks:
        best_score = max(float(chunk.get("rerank_score") or 0.0) for chunk in generation_chunks)
    refused = (not generation_chunks) or best_score < settings.rerank_min_score
    candidates = stage1 if stage == "hybrid_rerank" else stage1[:GENERATION_K]
    return {
        "stage1": stage1,
        "ranked": final,
        "generation_chunks": generation_chunks,
        "best_score": best_score,
        "refused": refused,
        "candidates": candidates,
    }


def load_tenant_index(
    conn: psycopg.Connection, tenant_id: str
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    with tenant_transaction(conn, tenant_id):
        documents = list(
            conn.execute(
                """
                SELECT doc_id, source_name
                FROM documents
                WHERE tenant_id = %s
                """,
                (tenant_id,),
            ).fetchall()
        )
        chunks = list(
            conn.execute(
                """
                SELECT chunk_id, doc_id, content, page_num, page_end, contextual_header
                FROM chunks
                WHERE tenant_id = %s
                """,
                (tenant_id,),
            ).fetchall()
        )
    source_by_doc_id = {row["doc_id"]: row["source_name"] for row in documents}
    return source_by_doc_id, chunks


def reset_tenant(conn: psycopg.Connection, tenant_id: str) -> None:
    with tenant_transaction(conn, tenant_id):
        conn.execute("DELETE FROM documents WHERE tenant_id = %s", (tenant_id,))


def _score_generation_window(
    query: str,
    window: list[dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    if not window:
        return []
    scored = rerank_candidates(query, window, settings, top_k=len(window))
    scores = {row["chunk_id"]: float(row.get("rerank_score") or 0.0) for row in scored}
    ordered: list[dict[str, Any]] = []
    for row in window:
        item = dict(row)
        item["rerank_score"] = scores.get(row["chunk_id"], 0.0)
        ordered.append(item)
    return ordered


def _dense_search(
    conn: psycopg.Connection,
    *,
    tenant_id: str,
    query_embedding: list[float],
    metadata_filter: dict[str, Any] | None,
    result_limit: int,
) -> list[dict[str, Any]]:
    params = {
        "query_embedding": query_embedding,
        "result_limit": max(1, result_limit),
        "metadata_filter": Jsonb(metadata_filter or {}),
    }
    with tenant_transaction(conn, tenant_id):
        _prepare_search_transaction(conn, result_limit)
        return list(conn.execute(DENSE_SQL, params).fetchall())


def _lexical_search(
    conn: psycopg.Connection,
    *,
    tenant_id: str,
    query_text: str,
    metadata_filter: dict[str, Any] | None,
    result_limit: int,
) -> list[dict[str, Any]]:
    params = {
        "query_text": query_text or "",
        "result_limit": max(1, result_limit),
        "metadata_filter": Jsonb(metadata_filter or {}),
    }
    with tenant_transaction(conn, tenant_id):
        return list(conn.execute(LEXICAL_SQL, params).fetchall())
