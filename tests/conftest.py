from __future__ import annotations

import os
from pathlib import Path

import pytest

from ingest.config import load_settings
from ingest.db import apply_schema, connect


def pytest_configure() -> None:
    os.environ.setdefault("EMBEDDING_PROVIDER", "local")
    os.environ.setdefault("EMBEDDING_MODEL", "local-hash-1536")
    os.environ.setdefault("RERANKER_PROVIDER", "local")
    os.environ.setdefault("GENERATION_PROVIDER", "local")
    os.environ.setdefault(
        "DATABASE_URL",
        "postgresql://rag_app:rag_app@localhost:5432/pg_rag",
    )
    os.environ.setdefault(
        "DATABASE_ADMIN_URL",
        "postgresql://postgres:postgres@localhost:5432/pg_rag",
    )


@pytest.fixture(scope="session")
def db_ready() -> bool:
    settings = load_settings()
    try:
        apply_schema(settings.database_admin_url)
        with connect(settings.database_url) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"PostgreSQL is not available for integration tests: {exc}")


@pytest.fixture
def settings(db_ready):
    return load_settings()


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"
