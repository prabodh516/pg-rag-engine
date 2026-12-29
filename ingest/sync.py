from __future__ import annotations

from pathlib import Path
from typing import Any

from ingest.chunker import chunk_blocks
from ingest.config import Settings
from ingest.contextualize import apply_headers
from ingest.db import (
    connect,
    delete_document,
    fetch_chunks_for_document,
    fetch_document,
    fetch_documents_for_tenant,
    replace_document_chunks,
    tenant_transaction,
    upsert_document,
)
from ingest.discover import SUPPORTED_SUFFIXES, discover_sources, is_under, resolve_source_path
from ingest.embed import embed_chunks
from ingest.hashing import assign_chunk_hashes, document_fingerprint, make_doc_id
from ingest.models import Chunk, ParsedDocument, SyncStats
from ingest.parse import parse_source


def sync_path(
    *,
    tenant_id: str,
    path: Path,
    settings: Settings,
    force: bool = False,
    dry_run: bool = False,
) -> SyncStats:
    path = path.expanduser()
    sources = discover_sources(path)
    path = path.resolve() if path.exists() else path
    stats = SyncStats(discovered=len(sources), dry_run=dry_run)

    with connect(settings.database_url) as conn:
        seen_doc_ids: set[str] = set()
        for source in sources:
            _sync_one_document(
                conn=conn,
                tenant_id=tenant_id,
                source=source,
                settings=settings,
                force=force,
                dry_run=dry_run,
                stats=stats,
            )
            seen_doc_ids.add(make_doc_id(tenant_id, resolve_source_path(source)))

        _delete_missing_documents(
            conn=conn,
            tenant_id=tenant_id,
            root=path,
            seen_doc_ids=seen_doc_ids,
            dry_run=dry_run,
            stats=stats,
        )
    return stats


def _sync_one_document(
    *,
    conn,
    tenant_id: str,
    source: Path,
    settings: Settings,
    force: bool,
    dry_run: bool,
    stats: SyncStats,
) -> None:
    source_path = resolve_source_path(source)
    doc_id = make_doc_id(tenant_id, source_path)
    parsed = parse_source(source)
    parsed.source_path = source_path
    fingerprint = document_fingerprint(parsed.blocks, settings)

    with tenant_transaction(conn, tenant_id):
        existing = fetch_document(conn, tenant_id, doc_id)
        if (
            existing
            and not force
            and existing["content_sha256"] == fingerprint
        ):
            stats.skipped_documents += 1
            return

        chunks = chunk_blocks(parsed.blocks, settings)
        assign_chunk_hashes(doc_id, chunks)
        existing_chunks = fetch_chunks_for_document(conn, tenant_id, doc_id) if existing else []
        reused_headers = _prepare_chunk_reuse(
            chunks,
            existing_chunks,
            settings=settings,
            force=force,
            stats=stats,
        )
        apply_headers(parsed, chunks, settings, reusable_headers=reused_headers)
        _reuse_embeddings_after_headers(chunks, existing_chunks, settings=settings, force=force, stats=stats)

        dirty = [chunk for chunk in chunks if chunk.embedding is None]
        if dry_run:
            stats.ingested_documents += 1
            stats.chunks_embedded += len(dirty)
            stats.chunks_written += len(chunks)
            stats.chunks_deleted += _stale_chunk_count(existing_chunks, chunks)
            return

        embed_chunks(dirty, settings)
        stats.chunks_embedded += len(dirty)
        _attach_metadata(parsed, chunks, settings)
        upsert_document(
            conn,
            tenant_id=tenant_id,
            doc_id=doc_id,
            source_path=source_path,
            source_name=parsed.source_name,
            content_sha256=fingerprint,
            settings=settings,
            metadata={
                "media_type": parsed.media_type,
                "block_count": len(parsed.blocks),
                "chunk_count": len(chunks),
            },
        )
        written, deleted = replace_document_chunks(
            conn,
            tenant_id=tenant_id,
            doc_id=doc_id,
            chunks=chunks,
            settings=settings,
        )
        stats.ingested_documents += 1
        stats.chunks_written += written
        stats.chunks_deleted += deleted


def _prepare_chunk_reuse(
    chunks: list[Chunk],
    existing_chunks: list[dict[str, Any]],
    *,
    settings: Settings,
    force: bool,
    stats: SyncStats,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    if force:
        return headers
    by_hash = {row["content_sha256"]: row for row in existing_chunks}
    for chunk in chunks:
        previous = by_hash.get(chunk.content_sha256)
        if not previous:
            continue
        if previous.get("embedding_model") != settings.embedding_model:
            continue
        if settings.contextual_headers and previous.get("contextual_header"):
            headers[chunk.content_sha256] = previous["contextual_header"]
        elif not settings.contextual_headers:
            headers[chunk.content_sha256] = ""
    return {key: value for key, value in headers.items() if value}


def _reuse_embeddings_after_headers(
    chunks: list[Chunk],
    existing_chunks: list[dict[str, Any]],
    *,
    settings: Settings,
    force: bool,
    stats: SyncStats,
) -> None:
    if force:
        return
    by_hash = {row["content_sha256"]: row for row in existing_chunks}
    for chunk in chunks:
        previous = by_hash.get(chunk.content_sha256)
        if not previous:
            continue
        if previous.get("embedding_model") != settings.embedding_model:
            continue
        previous_retrieval = previous.get("retrieval_text") or previous.get("content")
        if previous_retrieval != chunk.retrieval_text:
            continue
        embedding = previous.get("embedding")
        if embedding is None:
            continue
        chunk.embedding = _as_float_list(embedding)
        stats.chunks_skipped += 1


def _stale_chunk_count(existing_chunks: list[dict[str, Any]], chunks: list[Chunk]) -> int:
    existing_ids = {row["chunk_id"] for row in existing_chunks}
    new_ids = {chunk.chunk_id for chunk in chunks}
    return len(existing_ids - new_ids)


def _attach_metadata(parsed: ParsedDocument, chunks: list[Chunk], settings: Settings) -> None:
    for chunk in chunks:
        chunk.metadata = {
            "source_path": parsed.source_path,
            "source_name": parsed.source_name,
            "media_type": parsed.media_type,
            "heading_path": list(chunk.heading_path),
            "is_table": chunk.is_table,
            "page_num": chunk.page_num,
            "page_end": chunk.page_end,
            "embedding_model": settings.embedding_model,
        }


def _delete_missing_documents(
    *,
    conn,
    tenant_id: str,
    root: Path,
    seen_doc_ids: set[str],
    dry_run: bool,
    stats: SyncStats,
) -> None:
    with tenant_transaction(conn, tenant_id):
        documents = fetch_documents_for_tenant(conn, tenant_id)
        for document in documents:
            source_path = document["source_path"]
            if not _document_in_scope(source_path, root):
                continue
            source_exists = Path(source_path).exists()
            if document["doc_id"] in seen_doc_ids and source_exists:
                continue
            if dry_run:
                stats.deleted_documents += 1
                continue
            deleted_chunks = delete_document(conn, tenant_id, document["doc_id"])
            stats.deleted_documents += 1
            stats.chunks_deleted += deleted_chunks


def _as_float_list(embedding) -> list[float]:
    if hasattr(embedding, "to_list"):
        return [float(value) for value in embedding.to_list()]
    return [float(value) for value in embedding]


def _document_in_scope(source_path: str, root: Path) -> bool:
    root = root.expanduser()
    if root.exists() and root.is_file():
        return source_path == resolve_source_path(root)
    if root.suffix.lower() in SUPPORTED_SUFFIXES:
        return source_path == root.resolve().as_posix()
    if root.exists():
        return is_under(source_path, root)
    return False
