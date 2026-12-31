from __future__ import annotations

from api.cache import QueryCache
from api.citations import REFUSAL_TEXT, enforce_citations, extract_citations
from api.generate import answer_query, finalize_streamed_answer
from ingest.config import load_settings


def _chunk(
    *,
    doc_id: str = "doc-warranty",
    page_num: int = 2,
    page_end: int = 3,
    content: str = "SKU-1234 is covered for 24 months.",
    score: float = 0.91,
) -> dict:
    return {
        "doc_id": doc_id,
        "page_num": page_num,
        "page_end": page_end,
        "content": content,
        "rerank_score": score,
    }


def test_enforce_citations_strips_ungrounded_markers() -> None:
    chunk = _chunk()
    result = enforce_citations(
        "SKU-1234 is covered for 24 months [doc-warranty, 2]. Secret [other-doc, 9].",
        [chunk],
    )
    assert result["refused"] is False
    assert "[other-doc, 9]" not in result["answer"]
    assert result["citations"] == [{"doc_id": "doc-warranty", "page_num": 2}]
    assert "[doc-warranty, 2]" in result["answer"]


def test_enforce_citations_accepts_page_range() -> None:
    chunk = _chunk(page_num=2, page_end=3)
    citations = extract_citations("Covered for 24 months [doc-warranty, 3].", [chunk])
    assert citations == [{"doc_id": "doc-warranty", "page_num": 3}]


def test_enforce_citations_repairs_uncited_grounded_answer() -> None:
    chunk = _chunk()
    result = enforce_citations("SKU-1234 is covered for 24 months.", [chunk])
    assert result["refused"] is False
    assert result["citations"]
    assert f"[{chunk['doc_id']}, {chunk['page_num']}]" in result["answer"]


def test_enforce_citations_refuses_when_nothing_can_be_grounded() -> None:
    result = enforce_citations("A completely unrelated claim.", [])
    assert result["refused"] is True
    assert result["answer"] == REFUSAL_TEXT
    assert result["citations"] == []


def test_answer_query_refuses_below_rerank_threshold(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_PROVIDER", "local")
    monkeypatch.setenv("RERANK_MIN_SCORE", "0.5")
    settings = load_settings()
    result = answer_query(
        "SKU-1234",
        [_chunk(score=0.2)],
        settings,
        refused=False,
    )
    assert result["refused"] is True
    assert result["answer"] == REFUSAL_TEXT


def test_finalize_streamed_answer_enforces_citations(monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_PROVIDER", "local")
    settings = load_settings()
    result = finalize_streamed_answer(
        "SKU-1234 is covered for 24 months.",
        [_chunk()],
        settings,
        refused=False,
    )
    assert result["refused"] is False
    assert "[doc-warranty, 2]" in result["answer"]


def test_cache_invalidation_is_tenant_scoped() -> None:
    cache = QueryCache(ttl_seconds=300)
    key_a = cache.make_key(
        tenant_id="tenant-a",
        query="SKU-1234",
        metadata_filter=None,
        top_k=5,
    )
    key_b = cache.make_key(
        tenant_id="tenant-b",
        query="SKU-1234",
        metadata_filter=None,
        top_k=5,
    )
    cache.set(key_a, {"answer": "a"}, tenant_id="tenant-a")
    cache.set(key_b, {"answer": "b"}, tenant_id="tenant-b")

    cache.invalidate_tenant("tenant-a")

    assert cache.get(key_a) is None
    assert cache.get(key_b) == {"answer": "b"}
