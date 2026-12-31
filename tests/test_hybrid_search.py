from __future__ import annotations

from pathlib import Path

from ingest.db import connect
from ingest.embed import embed_texts
from ingest.sync import sync_path
from retrieval.hybrid import hybrid_search, load_hybrid_search_sql


TENANT = "tenant-hybrid"


def _write(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def test_hybrid_search_sql_uses_rrf_and_both_indexes() -> None:
    sql = load_hybrid_search_sql()
    assert "websearch_to_tsquery" in sql
    assert "<=>" in sql
    assert "FULL OUTER JOIN" in sql
    assert "rrf_score" in sql
    assert "%(query_text)s" in sql
    assert "%(query_embedding)s" in sql
    assert "tenant_id =" not in sql


def test_hybrid_search_finds_exact_sku(tmp_path: Path, settings) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    _write(
        docs / "warranty.md",
        "# Warranty\n\nSKU-1234 is covered for 24 months.\n",
    )
    _write(
        docs / "shipping.md",
        "# Shipping\n\nOrders leave the warehouse in two days.\n",
    )
    _write(
        docs / "returns.md",
        "# Returns\n\nUnopened items can be returned within 30 days.\n",
    )
    sync_path(tenant_id=TENANT, path=docs, settings=settings)

    query = "SKU-1234"
    embedding = embed_texts([query], settings)[0]
    with connect(settings.database_url) as conn:
        rows = hybrid_search(
            conn,
            tenant_id=TENANT,
            query_embedding=embedding,
            query_text=query,
        )

    assert rows
    assert any("SKU-1234" in row["content"] for row in rows)
    top = rows[0]
    assert "SKU-1234" in top["content"]
    assert top["lexical_rank"] == 1
    assert top["rrf_score"] > 0
    assert top["page_num"] == 1
    assert top["doc_id"]


def test_hybrid_search_metadata_filter(tmp_path: Path, settings) -> None:
    docs = tmp_path / "filtered"
    docs.mkdir()
    _write(docs / "table.md", "# Register\n\n| SKU | Term |\n| --- | --- |\n| SKU-1234 | 24 months |\n")
    _write(docs / "prose.md", "# Notes\n\nSKU-1234 appears in a prose warranty note.\n")
    sync_path(tenant_id="tenant-hybrid-filter", path=docs, settings=settings)

    query = "SKU-1234"
    embedding = embed_texts([query], settings)[0]
    with connect(settings.database_url) as conn:
        rows = hybrid_search(
            conn,
            tenant_id="tenant-hybrid-filter",
            query_embedding=embedding,
            query_text=query,
            metadata_filter={"is_table": True},
        )

    assert rows
    assert all(row["metadata"]["is_table"] is True for row in rows)
    assert any("SKU-1234" in row["content"] for row in rows)
