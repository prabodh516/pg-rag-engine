from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ingest.config import CHUNKER_VERSION, PARSER_VERSION, Settings
from ingest.models import Chunk


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, row_factory=dict_row)
    register_vector(conn)
    return conn


def apply_schema(admin_url: str) -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    statements = _split_sql(sql)
    with psycopg.connect(admin_url, autocommit=True) as conn:
        for statement in statements:
            conn.execute(statement)


def _split_sql(sql: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    in_dollar = False
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") and not in_dollar:
            continue
        if "$$" in line:
            in_dollar = not in_dollar if line.count("$$") % 2 == 1 else in_dollar
        current.append(line)
        if not in_dollar and stripped.endswith(";"):
            statement = "\n".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
    tail = "\n".join(current).strip()
    if tail:
        statements.append(tail)
    return statements


@contextmanager
def tenant_transaction(conn: psycopg.Connection, tenant_id: str) -> Iterator[psycopg.Connection]:
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        yield conn


def fetch_document(conn: psycopg.Connection, tenant_id: str, doc_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT tenant_id, doc_id, source_path, source_name, content_sha256,
               parser_version, chunker_version, embedding_model, headers_enabled, metadata
        FROM documents
        WHERE tenant_id = %s AND doc_id = %s
        """,
        (tenant_id, doc_id),
    ).fetchone()
    return row


def fetch_documents_for_tenant(conn: psycopg.Connection, tenant_id: str) -> list[dict[str, Any]]:
    return list(
        conn.execute(
            """
            SELECT tenant_id, doc_id, source_path, source_name, content_sha256
            FROM documents
            WHERE tenant_id = %s
            """,
            (tenant_id,),
        ).fetchall()
    )


def fetch_chunks_for_document(
    conn: psycopg.Connection, tenant_id: str, doc_id: str
) -> list[dict[str, Any]]:
    return list(
        conn.execute(
            """
            SELECT chunk_id, chunk_index, content, contextual_header, retrieval_text,
                   content_sha256, embedding, embedding_model, metadata
            FROM chunks
            WHERE tenant_id = %s AND doc_id = %s
            """,
            (tenant_id, doc_id),
        ).fetchall()
    )


def upsert_document(
    conn: psycopg.Connection,
    *,
    tenant_id: str,
    doc_id: str,
    source_path: str,
    source_name: str,
    content_sha256: str,
    settings: Settings,
    metadata: dict[str, Any],
) -> None:
    conn.execute(
        """
        INSERT INTO documents (
            tenant_id, doc_id, source_path, source_name, content_sha256,
            parser_version, chunker_version, embedding_model, headers_enabled, metadata, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
        ON CONFLICT (tenant_id, doc_id) DO UPDATE SET
            source_path = EXCLUDED.source_path,
            source_name = EXCLUDED.source_name,
            content_sha256 = EXCLUDED.content_sha256,
            parser_version = EXCLUDED.parser_version,
            chunker_version = EXCLUDED.chunker_version,
            embedding_model = EXCLUDED.embedding_model,
            headers_enabled = EXCLUDED.headers_enabled,
            metadata = EXCLUDED.metadata,
            updated_at = now()
        """,
        (
            tenant_id,
            doc_id,
            source_path,
            source_name,
            content_sha256,
            PARSER_VERSION,
            CHUNKER_VERSION,
            settings.embedding_model,
            settings.contextual_headers,
            Jsonb(metadata),
        ),
    )


def replace_document_chunks(
    conn: psycopg.Connection,
    *,
    tenant_id: str,
    doc_id: str,
    chunks: list[Chunk],
    settings: Settings,
) -> tuple[int, int]:
    existing_ids = {
        row["chunk_id"]
        for row in conn.execute(
            "SELECT chunk_id FROM chunks WHERE tenant_id = %s AND doc_id = %s",
            (tenant_id, doc_id),
        ).fetchall()
    }
    new_ids = {chunk.chunk_id for chunk in chunks}
    stale_ids = existing_ids - new_ids
    deleted = 0
    if stale_ids:
        conn.execute(
            "DELETE FROM chunks WHERE tenant_id = %s AND chunk_id = ANY(%s)",
            (tenant_id, list(stale_ids)),
        )
        deleted = len(stale_ids)

    written = 0
    existing_rows = {
        row["chunk_id"]: row
        for row in conn.execute(
            """
            SELECT chunk_id, content_sha256, retrieval_text, embedding_model
            FROM chunks
            WHERE tenant_id = %s AND doc_id = %s
            """,
            (tenant_id, doc_id),
        ).fetchall()
    }
    for chunk in chunks:
        if chunk.embedding is None:
            raise RuntimeError(f"Chunk {chunk.chunk_id} is missing an embedding")
        previous = existing_rows.get(chunk.chunk_id)
        if (
            previous
            and previous["content_sha256"] == chunk.content_sha256
            and previous["retrieval_text"] == chunk.retrieval_text
            and previous["embedding_model"] == settings.embedding_model
        ):
            continue
        conn.execute(
            """
            INSERT INTO chunks (
                tenant_id, doc_id, chunk_id, chunk_index, page_num, page_end,
                content, contextual_header, retrieval_text, content_sha256,
                embedding, embedding_model, metadata, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, now()
            )
            ON CONFLICT (tenant_id, chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                chunk_index = EXCLUDED.chunk_index,
                page_num = EXCLUDED.page_num,
                page_end = EXCLUDED.page_end,
                content = EXCLUDED.content,
                contextual_header = EXCLUDED.contextual_header,
                retrieval_text = EXCLUDED.retrieval_text,
                content_sha256 = EXCLUDED.content_sha256,
                embedding = EXCLUDED.embedding,
                embedding_model = EXCLUDED.embedding_model,
                metadata = EXCLUDED.metadata,
                updated_at = now()
            """,
            (
                tenant_id,
                doc_id,
                chunk.chunk_id,
                chunk.chunk_index,
                chunk.page_num,
                chunk.page_end,
                chunk.content,
                chunk.contextual_header,
                chunk.retrieval_text,
                chunk.content_sha256,
                chunk.embedding,
                settings.embedding_model,
                Jsonb(chunk.metadata),
            ),
        )
        written += 1
    return written, deleted


def delete_document(conn: psycopg.Connection, tenant_id: str, doc_id: str) -> int:
    row = conn.execute(
        "SELECT count(*) AS n FROM chunks WHERE tenant_id = %s AND doc_id = %s",
        (tenant_id, doc_id),
    ).fetchone()
    deleted_chunks = int(row["n"] if row else 0)
    conn.execute(
        "DELETE FROM documents WHERE tenant_id = %s AND doc_id = %s",
        (tenant_id, doc_id),
    )
    return deleted_chunks
