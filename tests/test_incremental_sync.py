from __future__ import annotations

from pathlib import Path

from ingest.db import connect, tenant_transaction
from ingest.sync import sync_path


TENANT = "tenant-a"
OTHER = "tenant-b"
INC_TENANT = "tenant-incremental"
DEL_TENANT = "tenant-delete"
HEADER_TENANT = "tenant-headers"


def _write_doc(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def _chunk_rows(settings, tenant: str, source: Path) -> list[dict]:
    with connect(settings.database_url) as conn:
        with tenant_transaction(conn, tenant):
            return list(
                conn.execute(
                    """
                    SELECT c.chunk_id, c.content, c.content_sha256, c.page_num, d.source_path
                    FROM chunks c
                    JOIN documents d
                      ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
                    WHERE c.tenant_id = %s AND d.source_path = %s
                    ORDER BY c.chunk_index
                    """,
                    (tenant, source.resolve().as_posix()),
                ).fetchall()
            )


def test_incremental_sync_skips_unchanged_and_reembeds_edits(tmp_path: Path, settings) -> None:
    source = tmp_path / "policy.md"
    _write_doc(
        source,
        "# Policy\n\nKeep SKU-1234 in stock.\n\n## Returns\n\nReturns are accepted within 30 days.\n",
    )

    first = sync_path(tenant_id=INC_TENANT, path=source, settings=settings)
    assert first.ingested_documents == 1
    assert first.chunks_embedded >= 1
    first_rows = _chunk_rows(settings, INC_TENANT, source)
    assert first_rows
    first_hashes = {row["content_sha256"] for row in first_rows}

    second = sync_path(tenant_id=INC_TENANT, path=source, settings=settings)
    assert second.skipped_documents == 1
    assert second.chunks_embedded == 0
    assert {row["content_sha256"] for row in _chunk_rows(settings, INC_TENANT, source)} == first_hashes

    _write_doc(
        source,
        "# Policy\n\nKeep SKU-1234 in stock.\n\n## Returns\n\nReturns are accepted within 14 days.\n",
    )
    third = sync_path(tenant_id=INC_TENANT, path=source, settings=settings)
    assert third.ingested_documents == 1
    assert third.chunks_embedded >= 1
    assert third.chunks_skipped >= 1
    updated = _chunk_rows(settings, INC_TENANT, source)
    combined = " ".join(row["content"] for row in updated)
    assert "14 days" in combined
    assert "30 days" not in combined
    assert "SKU-1234" in combined


def test_deleted_source_removes_chunks(tmp_path: Path, settings) -> None:
    source = tmp_path / "gone.md"
    _write_doc(source, "# Temp\n\nThis file will be deleted.\n")
    sync_path(tenant_id=DEL_TENANT, path=source, settings=settings)
    assert _chunk_rows(settings, DEL_TENANT, source)

    source.unlink()
    stats = sync_path(tenant_id=DEL_TENANT, path=source, settings=settings)
    assert stats.deleted_documents == 1
    with connect(settings.database_url) as conn:
        with tenant_transaction(conn, DEL_TENANT):
            remaining = conn.execute(
                "SELECT count(*) AS n FROM documents WHERE tenant_id = %s AND source_name = %s",
                (DEL_TENANT, "gone.md"),
            ).fetchone()
    assert remaining["n"] == 0


def test_tenant_rls_hides_other_tenant_chunks(tmp_path: Path, settings) -> None:
    source = tmp_path / "secret.md"
    _write_doc(source, "# Secret\n\nTenant A invoice INV-7777.\n")
    sync_path(tenant_id=TENANT, path=source, settings=settings)

    with connect(settings.database_url) as conn:
        with tenant_transaction(conn, OTHER):
            rows = conn.execute("SELECT content FROM chunks").fetchall()
    assert rows == []

    with connect(settings.database_url) as conn:
        with tenant_transaction(conn, TENANT):
            rows = conn.execute("SELECT content FROM chunks WHERE content LIKE %s", ("%INV-7777%",)).fetchall()
    assert rows


def test_headers_are_prepended_when_enabled(tmp_path: Path, settings) -> None:
    from ingest.config import load_settings

    source = tmp_path / "headers.md"
    _write_doc(source, "# Shipping\n\nOrders leave the warehouse in two days.\n")
    header_settings = load_settings(contextual_headers=True)
    sync_path(tenant_id=HEADER_TENANT, path=source, settings=header_settings)

    with connect(settings.database_url) as conn:
        with tenant_transaction(conn, HEADER_TENANT):
            row = conn.execute(
                """
                SELECT content, contextual_header, retrieval_text
                FROM chunks
                WHERE tenant_id = %s
                ORDER BY chunk_index
                LIMIT 1
                """,
                (HEADER_TENANT,),
            ).fetchone()
    assert row["contextual_header"]
    assert row["retrieval_text"].startswith(row["contextual_header"])
    assert row["content"] in row["retrieval_text"]
    assert "Shipping" in row["contextual_header"]
