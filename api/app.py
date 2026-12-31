from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.cache import QueryCache
from api.citations import REFUSAL_TEXT, grounded_chunks
from api.generate import answer_query, finalize_streamed_answer, iter_answer_tokens
from ingest.config import Settings, load_settings
from ingest.db import connect
from ingest.sync import sync_path
from retrieval.pipeline import retrieve
from retrieval.rerank import DEFAULT_TOP_K


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    tenant_id: str | None = None
    stream: bool = False
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=DEFAULT_TOP_K)
    metadata_filter: dict[str, Any] | None = None


class IngestRequest(BaseModel):
    path: str = Field(min_length=1)
    tenant_id: str | None = None
    force: bool = False
    headers: bool = False


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    cache = QueryCache(settings.cache_ttl_seconds)
    app = FastAPI(title="pg-rag-engine", version="0.1.0")
    app.state.settings = settings
    app.state.cache = cache

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ingest")
    def ingest(
        body: IngestRequest,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
    ) -> dict[str, Any]:
        tenant_id = _tenant_id(body.tenant_id, x_tenant_id)
        target = _resolve_ingest_path(settings.ingest_root, body.path)
        ingest_settings = settings
        if body.headers:
            ingest_settings = load_settings(contextual_headers=True)
        stats = sync_path(
            tenant_id=tenant_id,
            path=target,
            settings=ingest_settings,
            force=body.force,
        )
        cache.invalidate_tenant(tenant_id)
        return {"tenant_id": tenant_id, **stats.as_dict()}

    @app.post("/query")
    def query(
        body: QueryRequest,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        accept: str | None = Header(default=None),
    ):
        tenant_id = _tenant_id(body.tenant_id, x_tenant_id)
        wants_stream = body.stream or _accepts_sse(accept)
        if wants_stream:
            return StreamingResponse(
                _stream_query(settings, cache, tenant_id, body),
                media_type="text/event-stream",
            )
        return _run_query(settings, cache, tenant_id, body)

    return app


def _run_query(
    settings: Settings,
    cache: QueryCache,
    tenant_id: str,
    body: QueryRequest,
) -> dict[str, Any]:
    key = _cache_key(cache, settings, tenant_id, body)
    cached = cache.get(key)
    if cached is not None:
        cached["cached"] = True
        cached["tenant_id"] = tenant_id
        return cached

    retrieval = _retrieve(settings, tenant_id, body)
    generated = answer_query(
        body.query,
        retrieval["chunks"],
        settings,
        refused=retrieval["refused"],
    )
    payload = _payload(tenant_id, body.query, retrieval, generated, cached=False)
    cache.set(key, payload, tenant_id=tenant_id)
    return payload


def _stream_query(
    settings: Settings,
    cache: QueryCache,
    tenant_id: str,
    body: QueryRequest,
) -> Iterator[str]:
    key = _cache_key(cache, settings, tenant_id, body)
    cached = cache.get(key)
    if cached is not None:
        cached["cached"] = True
        cached["tenant_id"] = tenant_id
        yield from _sse_events(cached, tokens=_cached_tokens(cached["answer"]))
        return

    retrieval = _retrieve(settings, tenant_id, body)
    public_chunks = [_public_chunk(chunk) for chunk in retrieval["chunks"]]
    yield _sse(
        "retrieval",
        {
            "tenant_id": tenant_id,
            "chunks": public_chunks,
            "best_score": float(retrieval["best_score"]),
            "refused": retrieval["refused"],
            "cached": False,
        },
    )

    grounded = grounded_chunks(retrieval["chunks"], settings.rerank_min_score)
    pieces: list[str] = []
    if retrieval["refused"] or not grounded:
        for token in _cached_tokens(REFUSAL_TEXT):
            pieces.append(token)
            yield _sse("token", {"text": token})
        generated = {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "refused": True,
            "revised": False,
        }
    else:
        for token in iter_answer_tokens(body.query, grounded, settings):
            pieces.append(token)
            yield _sse("token", {"text": token})
        generated = finalize_streamed_answer(
            "".join(pieces),
            retrieval["chunks"],
            settings,
            refused=False,
        )

    payload = _payload(tenant_id, body.query, retrieval, generated, cached=False)
    cache.set(key, payload, tenant_id=tenant_id)
    yield _sse(
        "done",
        {
            "answer": payload["answer"],
            "citations": payload["citations"],
            "refused": payload["refused"],
            "cached": False,
            "revised": bool(generated.get("revised")),
        },
    )


def _sse_events(payload: dict[str, Any], *, tokens: Iterator[str] | list[str]) -> Iterator[str]:
    yield _sse(
        "retrieval",
        {
            "tenant_id": payload["tenant_id"],
            "chunks": payload["chunks"],
            "best_score": payload["best_score"],
            "refused": payload["refused"],
            "cached": payload["cached"],
        },
    )
    for token in tokens:
        if token:
            yield _sse("token", {"text": token})
    yield _sse(
        "done",
        {
            "answer": payload["answer"],
            "citations": payload["citations"],
            "refused": payload["refused"],
            "cached": payload["cached"],
            "revised": False,
        },
    )


def _cached_tokens(answer: str) -> Iterator[str]:
    parts = (answer or "").split(" ")
    for index, part in enumerate(parts):
        if part:
            yield part if index == 0 else f" {part}"


def _retrieve(settings: Settings, tenant_id: str, body: QueryRequest) -> dict[str, Any]:
    with connect(settings.database_url) as conn:
        return retrieve(
            conn,
            settings=settings,
            tenant_id=tenant_id,
            query=body.query,
            metadata_filter=body.metadata_filter,
            top_k=body.top_k,
        )


def _payload(
    tenant_id: str,
    query: str,
    retrieval: dict[str, Any],
    generated: dict[str, Any],
    *,
    cached: bool,
) -> dict[str, Any]:
    refused = bool(generated["refused"] or retrieval["refused"])
    return {
        "tenant_id": tenant_id,
        "query": query,
        "answer": REFUSAL_TEXT if refused else generated["answer"],
        "citations": [] if refused else generated["citations"],
        "refused": refused,
        "cached": cached,
        "best_score": float(retrieval["best_score"]),
        "chunks": [_public_chunk(chunk) for chunk in retrieval["chunks"]],
    }


def _cache_key(
    cache: QueryCache, settings: Settings, tenant_id: str, body: QueryRequest
) -> str:
    fingerprint = "|".join(
        [
            settings.generation_provider,
            settings.generation_model,
            settings.reranker_provider,
            settings.reranker_model,
            str(settings.rerank_min_score),
        ]
    )
    return cache.make_key(
        tenant_id=tenant_id,
        query=body.query,
        metadata_filter=body.metadata_filter,
        top_k=body.top_k,
        fingerprint=fingerprint,
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _public_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": chunk.get("chunk_id"),
        "doc_id": chunk.get("doc_id"),
        "page_num": chunk.get("page_num"),
        "page_end": chunk.get("page_end"),
        "content": chunk.get("content"),
        "header": chunk.get("contextual_header") or chunk.get("header"),
        "rrf_score": _as_float(chunk.get("rrf_score")),
        "rerank_score": _as_float(chunk.get("rerank_score")),
    }


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _tenant_id(body_tenant: str | None, header_tenant: str | None) -> str:
    tenant_id = (header_tenant or body_tenant or "").strip()
    if not tenant_id:
        raise HTTPException(status_code=400, detail="tenant_id is required")
    return tenant_id


def _accepts_sse(accept: str | None) -> bool:
    if not accept:
        return False
    return "text/event-stream" in accept.lower()


def _resolve_ingest_path(ingest_root: str, raw_path: str) -> Path:
    root = Path(ingest_root).expanduser().resolve()
    candidate = Path(raw_path).expanduser()
    target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if target != root and root not in target.parents:
        raise HTTPException(status_code=400, detail="path must stay inside INGEST_ROOT")
    if not target.exists():
        raise HTTPException(status_code=400, detail="path does not exist")
    return target


app = create_app()
