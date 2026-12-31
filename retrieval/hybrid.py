from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from ingest.db import tenant_transaction


HYBRID_SEARCH_PATH = Path(__file__).resolve().parent.parent / "db" / "hybrid_search.sql"
DEFAULT_CANDIDATE_LIMIT = 50
DEFAULT_RRF_K = 60
DEFAULT_RESULT_LIMIT = 50


def load_hybrid_search_sql() -> str:
    return HYBRID_SEARCH_PATH.read_text(encoding="utf-8")


def hybrid_search(
    conn: psycopg.Connection,
    *,
    tenant_id: str,
    query_embedding: list[float],
    query_text: str,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    rrf_k: int = DEFAULT_RRF_K,
    result_limit: int = DEFAULT_RESULT_LIMIT,
    metadata_filter: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not tenant_id:
        raise ValueError("tenant_id is required for hybrid search")

    sql = load_hybrid_search_sql()
    params = {
        "query_embedding": query_embedding,
        "query_text": query_text or "",
        "candidate_limit": max(1, candidate_limit),
        "rrf_k": max(1, rrf_k),
        "result_limit": max(1, result_limit),
        "metadata_filter": Jsonb(metadata_filter or {}),
    }
    with tenant_transaction(conn, tenant_id):
        _prepare_search_transaction(conn, candidate_limit)
        return list(conn.execute(sql, params).fetchall())


def _prepare_search_transaction(conn: psycopg.Connection, candidate_limit: int) -> None:
    # Load pgvector GUCs on this session before tuning the HNSW scan.
    conn.execute("SELECT '[0]'::vector")
    ef_search = max(100, candidate_limit)
    conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef_search),))
    iterative = conn.execute(
        """
        SELECT EXISTS (
            SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'
        ) AS supported
        """
    ).fetchone()
    if iterative and iterative["supported"]:
        conn.execute(
            "SELECT set_config('hnsw.iterative_scan', %s, true)",
            ("relaxed_order",),
        )
