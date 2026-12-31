from __future__ import annotations

from ingest.config import load_settings
from retrieval.rerank import rerank_candidates


def _candidate(chunk_id: str, content: str, rrf_score: float) -> dict:
    return {
        "chunk_id": chunk_id,
        "doc_id": f"doc-{chunk_id}",
        "page_num": 1,
        "content": content,
        "retrieval_text": content,
        "rrf_score": rrf_score,
    }


def test_rerank_narrows_candidates_to_top_five(monkeypatch) -> None:
    monkeypatch.setenv("RERANKER_PROVIDER", "local")
    settings = load_settings()
    candidates = [
        _candidate(str(index), f"Unrelated shipping note {index}.", 0.9 - index * 0.01)
        for index in range(8)
    ]
    candidates[6]["content"] = "SKU-1234 is covered for 24 months."
    candidates[6]["retrieval_text"] = candidates[6]["content"]

    ranked = rerank_candidates("SKU-1234 warranty", candidates, settings)

    assert len(ranked) == 5
    assert ranked[0]["chunk_id"] == "6"
    assert ranked[0]["rerank_score"] > ranked[-1]["rerank_score"]
    assert all("rerank_score" in row for row in ranked)


def test_rerank_respects_smaller_top_k(monkeypatch) -> None:
    monkeypatch.setenv("RERANKER_PROVIDER", "local")
    settings = load_settings()
    candidates = [
        _candidate("a", "SKU-1234 warranty term is 24 months.", 0.2),
        _candidate("b", "Warehouse shipping takes two days.", 0.8),
        _candidate("c", "Returns are accepted for 30 days.", 0.7),
    ]
    ranked = rerank_candidates("SKU-1234", candidates, settings, top_k=2)
    assert len(ranked) == 2
    assert ranked[0]["chunk_id"] == "a"
