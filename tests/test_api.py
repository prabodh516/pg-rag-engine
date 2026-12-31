from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from ingest.config import load_settings


def _client(monkeypatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("RERANKER_PROVIDER", "local")
    monkeypatch.setenv("GENERATION_PROVIDER", "local")
    monkeypatch.setenv("INGEST_ROOT", str(tmp_path))
    monkeypatch.setenv("RERANK_MIN_SCORE", "0.15")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "300")
    return TestClient(create_app(load_settings()))


def _write_docs(root: Path) -> None:
    docs = root / "docs"
    docs.mkdir()
    (docs / "warranty.md").write_text(
        "# Warranty\n\nSKU-1234 is covered for 24 months.\n",
        encoding="utf-8",
    )
    (docs / "shipping.md").write_text(
        "# Shipping\n\nOrders leave the warehouse in two days.\n",
        encoding="utf-8",
    )


def test_query_returns_cited_answer_and_uses_cache(tmp_path: Path, settings, monkeypatch) -> None:
    _write_docs(tmp_path)
    client = _client(monkeypatch, tmp_path)

    ingest = client.post(
        "/ingest",
        headers={"X-Tenant-Id": "tenant-api"},
        json={"path": "docs"},
    )
    assert ingest.status_code == 200
    assert ingest.json()["discovered"] == 2

    first = client.post(
        "/query",
        headers={"X-Tenant-Id": "tenant-api"},
        json={"query": "SKU-1234"},
    )
    assert first.status_code == 200
    body = first.json()
    assert body["refused"] is False
    assert body["cached"] is False
    assert len(body["chunks"]) <= 5
    assert any("SKU-1234" in chunk["content"] for chunk in body["chunks"])
    assert body["citations"]
    assert f"[{body['citations'][0]['doc_id']}, {body['citations'][0]['page_num']}]" in body["answer"]
    assert "SKU-1234" in body["answer"]
    assert "warehouse" not in body["answer"]

    second = client.post(
        "/query",
        headers={"X-Tenant-Id": "tenant-api"},
        json={"query": "SKU-1234"},
    )
    assert second.status_code == 200
    assert second.json()["cached"] is True
    assert second.json()["answer"] == body["answer"]


def test_query_refuses_unanswerable_and_isolates_tenants(
    tmp_path: Path, settings, monkeypatch
) -> None:
    _write_docs(tmp_path)
    client = _client(monkeypatch, tmp_path)
    client.post("/ingest", headers={"X-Tenant-Id": "tenant-api-a"}, json={"path": "docs"})

    refused = client.post(
        "/query",
        headers={"X-Tenant-Id": "tenant-api-a"},
        json={"query": "How do I bake sourdough bread?"},
    )
    assert refused.status_code == 200
    assert refused.json()["refused"] is True
    assert refused.json()["answer"] == "Not found in documents"
    assert refused.json()["citations"] == []

    other = client.post(
        "/query",
        headers={"X-Tenant-Id": "tenant-api-b"},
        json={"query": "SKU-1234"},
    )
    assert other.status_code == 200
    assert other.json()["refused"] is True
    assert other.json()["chunks"] == []


def test_query_streams_sse_events(tmp_path: Path, settings, monkeypatch) -> None:
    _write_docs(tmp_path)
    client = _client(monkeypatch, tmp_path)
    client.post("/ingest", headers={"X-Tenant-Id": "tenant-api-stream"}, json={"path": "docs"})

    with client.stream(
        "POST",
        "/query",
        headers={"X-Tenant-Id": "tenant-api-stream"},
        json={"query": "SKU-1234", "stream": True},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        payload = "".join(response.iter_text())

    assert "event: retrieval" in payload
    assert "event: token" in payload
    assert "event: done" in payload
    done = payload.split("event: done\ndata: ", 1)[1].split("\n", 1)[0]
    data = json.loads(done)
    assert data["refused"] is False
    assert "SKU-1234" in data["answer"]


def test_query_requires_tenant(tmp_path: Path, settings, monkeypatch) -> None:
    client = _client(monkeypatch, tmp_path)
    response = client.post("/query", json={"query": "SKU-1234"})
    assert response.status_code == 400
