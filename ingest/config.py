from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

PARSER_VERSION = "1"
CHUNKER_VERSION = "1"
HEADER_PROMPT_VERSION = "1"

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    database_url: str
    database_admin_url: str
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    openai_api_key: str | None
    contextual_headers: bool
    header_provider: str
    header_model: str
    chunk_target_tokens: int
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    reranker_provider: str
    reranker_model: str
    rerank_top_k: int
    rerank_min_score: float
    generation_provider: str
    generation_model: str
    cache_ttl_seconds: int
    ingest_root: str

    @property
    def uses_openai_embeddings(self) -> bool:
        return self.embedding_provider == "openai"

    @property
    def uses_openai_generation(self) -> bool:
        if self.generation_provider == "openai":
            return True
        if self.generation_provider == "local":
            return False
        return bool(self.openai_api_key)

    @property
    def uses_openai_headers(self) -> bool:
        if not self.contextual_headers:
            return False
        if self.header_provider == "openai":
            return True
        if self.header_provider == "local":
            return False
        return bool(self.openai_api_key)


def load_settings(
    *,
    contextual_headers: bool | None = None,
    embedding_provider: str | None = None,
) -> Settings:
    api_key = os.getenv("OPENAI_API_KEY") or None
    provider = (embedding_provider or os.getenv("EMBEDDING_PROVIDER") or "local").strip().lower()
    default_model = "text-embedding-3-small" if provider == "openai" else "local-hash-1536"
    headers = _env_bool("CONTEXTUAL_HEADERS", False) if contextual_headers is None else contextual_headers
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://rag_app:rag_app@localhost:5432/pg_rag",
        ),
        database_admin_url=os.getenv(
            "DATABASE_ADMIN_URL",
            "postgresql://postgres:postgres@localhost:5432/pg_rag",
        ),
        embedding_provider=provider,
        embedding_model=os.getenv("EMBEDDING_MODEL", default_model),
        embedding_dim=_env_int("EMBEDDING_DIM", 1536),
        openai_api_key=api_key,
        contextual_headers=headers,
        header_provider=(os.getenv("HEADER_PROVIDER") or "auto").strip().lower(),
        header_model=os.getenv("HEADER_MODEL", "gpt-4o-mini"),
        chunk_target_tokens=_env_int("CHUNK_TARGET_TOKENS", 600),
        chunk_max_tokens=_env_int("CHUNK_MAX_TOKENS", 800),
        chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 80),
        reranker_provider=(os.getenv("RERANKER_PROVIDER") or "auto").strip().lower(),
        reranker_model=os.getenv(
            "RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        ),
        rerank_top_k=_env_int("RERANK_TOP_K", 5),
        rerank_min_score=_env_float("RERANK_MIN_SCORE", 0.15),
        generation_provider=(os.getenv("GENERATION_PROVIDER") or "auto").strip().lower(),
        generation_model=os.getenv("GENERATION_MODEL", "gpt-4o-mini"),
        cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 300),
        ingest_root=os.getenv("INGEST_ROOT", "."),
    )
