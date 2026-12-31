from __future__ import annotations

import json
from pathlib import Path

from eval.cost import cost_per_thousand, estimate_query_cost
from eval.dataset import DEFAULT_CORPUS_DIR, load_golden_dataset
from eval.faithfulness import faithfulness_score
from eval.metrics import (
    answer_contains_gold,
    chunk_recall_at_k,
    mrr,
    percentile,
    recall_at_k,
    relevant_chunk_ids,
)
from eval.run_eval import run_evaluation
from ingest.config import load_settings


def test_golden_dataset_has_required_query_mix() -> None:
    dataset = load_golden_dataset()
    counts = dataset.counts_by_type()
    assert len(dataset) >= 50
    assert counts["exact_id"] >= 15
    assert counts["semantic"] >= 15
    assert counts["unanswerable"] >= 10
    assert all(item.query for item in dataset)


def test_golden_labels_exist_in_eval_corpus() -> None:
    dataset = load_golden_dataset()
    corpus = {
        path.name: path.read_text(encoding="utf-8")
        for path in DEFAULT_CORPUS_DIR.glob("*.md")
    }
    assert corpus
    for item in dataset:
        if not item.answerable:
            continue
        for source in item.expected_sources:
            assert source in corpus, f"{item.id} references missing source {source}"
        joined = "\n".join(corpus[source] for source in item.expected_sources)
        for needle in item.expected_contains:
            assert needle in joined, f"{item.id} gold span {needle!r} missing from {item.expected_sources}"


def test_retrieval_metrics_and_percentile() -> None:
    relevant = {"chunk-b", "chunk-c"}
    ranked = ["chunk-a", "chunk-b", "chunk-d", "chunk-c"]
    assert recall_at_k(ranked, relevant, k=2) == 1.0
    assert recall_at_k(["chunk-a"], relevant, k=1) == 0.0
    assert chunk_recall_at_k(ranked, relevant, k=2) == 0.5
    assert chunk_recall_at_k(ranked, relevant, k=4) == 1.0
    assert mrr(ranked, relevant) == 0.5
    assert mrr(["chunk-a"], relevant) == 0.0
    assert percentile([10, 20, 30, 40, 50], 95) == 48.0
    assert answer_contains_gold("Covered for 24 months.", ["24 months"])


def test_relevant_chunk_ids_require_source_and_span() -> None:
    chunks = [
        {"chunk_id": "c1", "doc_id": "d1", "content": "SKU-1234 is covered for 24 months."},
        {"chunk_id": "c2", "doc_id": "d1", "content": "Warranty claims use form WAR-CLAIM."},
        {"chunk_id": "c3", "doc_id": "d2", "content": "SKU-1234 appears in the catalog."},
    ]
    relevant = relevant_chunk_ids(
        chunks,
        expected_sources=["warranty.md"],
        expected_contains=["SKU-1234", "24 months"],
        source_by_doc_id={"d1": "warranty.md", "d2": "catalog.md"},
    )
    assert relevant == {"c1"}


def test_faithfulness_rewards_grounded_answers_and_refusals() -> None:
    chunks = [
        {
            "doc_id": "doc-warranty",
            "page_num": 1,
            "page_end": 1,
            "content": "SKU-1234 Aurora Lantern is covered for 24 months from the purchase date.",
        }
    ]
    grounded = "SKU-1234 Aurora Lantern is covered for 24 months from the purchase date. [doc-warranty, 1]"
    assert faithfulness_score(grounded, chunks, refused=False) == 1.0
    assert faithfulness_score("Not found in documents", [], refused=True) == 1.0
    hallucinated = "The warranty lasts 99 months and includes free shipping. [doc-warranty, 1]"
    assert faithfulness_score(hallucinated, chunks, refused=False) < 0.7
    unsupported_id = "SKU-0001 is covered for 24 months. [doc-warranty, 1]"
    assert faithfulness_score(unsupported_id, chunks, refused=False) < 1.0


def test_cost_estimate_scales_to_one_thousand_queries() -> None:
    settings = load_settings()
    cost = estimate_query_cost(
        settings=settings,
        stage="hybrid_rerank",
        query="SKU-1234 warranty",
        candidates=[{"content": "passage"}] * 4,
        generation_chunks=[
            {"doc_id": "abc", "page_num": 1, "content": "SKU-1234 is covered for 24 months."}
        ],
        answer="SKU-1234 is covered for 24 months. [abc, 1]",
        refused=False,
    )
    assert cost["embed_tokens"] > 0
    assert cost["rerank_pairs"] == 4
    assert cost["total_usd"] > 0
    assert cost_per_thousand(cost["total_usd"], 1) == cost["total_usd"] * 1000


def test_eval_harness_scores_exact_id_and_unanswerable(settings, tmp_path: Path) -> None:
    report = run_evaluation(
        tenant_id="tenant-eval",
        stages=("lexical", "hybrid", "hybrid_rerank"),
        settings=settings,
    )
    assert report["query_count"] >= 50
    by_stage = {stage["stage"]: stage for stage in report["stages"]}

    hybrid = by_stage["hybrid"]
    assert hybrid["recall_at_10"] is not None
    assert hybrid["by_type"]["exact_id"]["recall_at_10"] >= 0.8
    assert hybrid["faithfulness"] is not None
    assert hybrid["p95_latency_ms"] > 0
    assert hybrid["estimated_cost_per_1000_usd"] > 0

    reranked = by_stage["hybrid_rerank"]
    assert reranked["mrr"] is not None and reranked["mrr"] >= 0.7
    assert reranked["by_type"]["exact_id"]["mrr"] >= 0.8
    assert reranked["generation_hit"] is not None
    assert reranked["by_type"]["unanswerable"]["refusal_accuracy"] is not None

    output = tmp_path / "report.json"
    output.write_text(json.dumps(report), encoding="utf-8")
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["stages"][0]["queries"]
