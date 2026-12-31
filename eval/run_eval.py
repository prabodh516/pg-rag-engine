from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# `python eval/run_eval.py` places eval/ on sys.path; keep the repo root importable.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from api.generate import answer_query
from eval.cost import cost_per_thousand, estimate_query_cost, price_card
from eval.dataset import DEFAULT_CORPUS_DIR, DEFAULT_DATASET_PATH, GoldenQuery, load_golden_dataset
from eval.faithfulness import faithfulness_score
from eval.metrics import (
    answer_contains_gold,
    chunk_recall_at_k,
    hit_at_k,
    mean,
    mrr,
    percentile,
    recall_at_k,
    relevant_chunk_ids,
)
from eval.retrieve import RECALL_K, STAGES, load_tenant_index, reset_tenant, run_stage
from ingest.config import load_settings
from ingest.db import apply_schema, connect
from ingest.sync import sync_path


DEFAULT_TENANT = "eval"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "latest.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval",
        description=(
            "Run the golden-dataset evaluation harness across retrieval stages. "
            "Reports Recall@10, MRR, faithfulness, p95 latency, and estimated cost."
        ),
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS_DIR))
    parser.add_argument("--tenant", default=DEFAULT_TENANT)
    parser.add_argument(
        "--stages",
        default=",".join(STAGES),
        help="Comma-separated stages: dense,lexical,hybrid,hybrid_rerank",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N queries")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--json", action="store_true", help="Print the full JSON report")
    args = parser.parse_args(argv)

    stages = _parse_stages(args.stages)
    report = run_evaluation(
        dataset_path=Path(args.dataset),
        corpus_path=Path(args.corpus),
        tenant_id=args.tenant,
        stages=stages,
        limit=args.limit,
        skip_ingest=args.skip_ingest,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_report(report))
        print(f"\nWrote {output_path}")
    return 0


def run_evaluation(
    *,
    dataset_path: Path | None = None,
    corpus_path: Path | None = None,
    tenant_id: str = DEFAULT_TENANT,
    stages: tuple[str, ...] = STAGES,
    limit: int = 0,
    skip_ingest: bool = False,
    settings=None,
) -> dict[str, Any]:
    settings = settings or load_settings()
    dataset = load_golden_dataset(dataset_path)
    queries = list(dataset.queries[:limit] if limit and limit > 0 else dataset.queries)
    corpus = Path(corpus_path) if corpus_path else DEFAULT_CORPUS_DIR

    apply_schema(settings.database_admin_url)
    ingest_stats = None
    with connect(settings.database_url) as conn:
        if not skip_ingest:
            reset_tenant(conn, tenant_id)
            ingest_stats = sync_path(
                tenant_id=tenant_id,
                path=corpus,
                settings=settings,
            ).as_dict()
        source_by_doc_id, corpus_chunks = load_tenant_index(conn, tenant_id)
        if not corpus_chunks:
            raise RuntimeError(
                f"Tenant {tenant_id!r} has no chunks. Ingest {corpus} or drop --skip-ingest."
            )
        _warmup(conn, settings, tenant_id)

        stage_reports = []
        for stage in stages:
            stage_reports.append(
                _evaluate_stage(
                    conn,
                    settings=settings,
                    tenant_id=tenant_id,
                    stage=stage,
                    queries=queries,
                    source_by_doc_id=source_by_doc_id,
                    corpus_chunks=corpus_chunks,
                )
            )

    return {
        "tenant_id": tenant_id,
        "dataset": str(dataset.path),
        "query_count": len(queries),
        "query_types": dataset.counts_by_type() if not limit else _count_types(queries),
        "corpus": str(corpus),
        "ingest": ingest_stats,
        "providers": {
            "embedding": settings.embedding_provider,
            "reranker": settings.reranker_provider,
            "generation": settings.generation_provider,
        },
        "price_card": price_card(),
        "stages": stage_reports,
    }


def _evaluate_stage(
    conn,
    *,
    settings,
    tenant_id: str,
    stage: str,
    queries: list[GoldenQuery],
    source_by_doc_id: dict[str, str],
    corpus_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in queries:
        rows.append(
            _evaluate_query(
                conn,
                settings=settings,
                tenant_id=tenant_id,
                stage=stage,
                item=item,
                source_by_doc_id=source_by_doc_id,
                corpus_chunks=corpus_chunks,
            )
        )

    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    latencies = [row["latency_ms"] for row in rows]
    total_cost = sum(row["cost"]["total_usd"] for row in rows)
    by_type: dict[str, Any] = {}
    for query_type in ("exact_id", "semantic", "unanswerable"):
        typed = [row for row in rows if row["query_type"] == query_type]
        by_type[query_type] = {
            "count": len(typed),
            "recall_at_10": mean(row["recall_at_10"] for row in typed),
            "generation_hit": mean(row["generation_hit"] for row in typed),
            "mrr": mean(row["mrr"] for row in typed),
            "faithfulness": mean(row["faithfulness"] for row in typed),
            "refusal_accuracy": mean(row["refusal_correct"] for row in typed),
            "answer_hit": mean(row["answer_hit"] for row in typed),
            "p95_latency_ms": percentile([row["latency_ms"] for row in typed], 95),
        }

    return {
        "stage": stage,
        "recall_at_10": mean(row["recall_at_10"] for row in answerable),
        "chunk_recall_at_10": mean(row["chunk_recall_at_10"] for row in answerable),
        "generation_hit": mean(row["generation_hit"] for row in answerable),
        "mrr": mean(row["mrr"] for row in answerable),
        "faithfulness": mean(row["faithfulness"] for row in rows),
        "refusal_accuracy": mean(row["refusal_correct"] for row in rows),
        "unanswerable_refusal_rate": mean(1.0 if row["refused"] else 0.0 for row in unanswerable),
        "answer_hit": mean(row["answer_hit"] for row in answerable),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "estimated_cost_usd": total_cost,
        "estimated_cost_per_1000_usd": cost_per_thousand(total_cost, len(rows)),
        "by_type": by_type,
        "queries": rows,
    }


def _evaluate_query(
    conn,
    *,
    settings,
    tenant_id: str,
    stage: str,
    item: GoldenQuery,
    source_by_doc_id: dict[str, str],
    corpus_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    retrieval = run_stage(
        conn,
        settings=settings,
        tenant_id=tenant_id,
        query=item.query,
        stage=stage,
        metadata_filter=item.metadata_filter,
    )
    generated = answer_query(
        item.query,
        retrieval["generation_chunks"],
        settings,
        refused=retrieval["refused"],
    )
    latency_ms = (time.perf_counter() - started) * 1000.0

    relevant = relevant_chunk_ids(
        corpus_chunks,
        expected_sources=item.expected_sources,
        expected_contains=item.expected_contains,
        source_by_doc_id=source_by_doc_id,
    )
    stage1_ids = [str(row["chunk_id"]) for row in retrieval["stage1"]]
    ranked_ids = [str(row["chunk_id"]) for row in retrieval["ranked"]]
    generation_ids = [str(row["chunk_id"]) for row in retrieval["generation_chunks"]]
    # Recall@10 uses the Stage 1 ranking. hybrid_rerank MRR uses the reranked order.
    recall_ids = stage1_ids
    metric_ids = ranked_ids if stage == "hybrid_rerank" else stage1_ids

    refused = bool(generated["refused"])
    answer = str(generated["answer"])
    faithfulness = faithfulness_score(
        answer,
        retrieval["generation_chunks"],
        refused=refused,
    )
    if item.answerable:
        refusal_correct = 0.0 if refused else 1.0
        answer_hit = 1.0 if (not refused and answer_contains_gold(answer, item.expected_contains)) else 0.0
    else:
        refusal_correct = 1.0 if refused else 0.0
        answer_hit = None

    cost = estimate_query_cost(
        settings=settings,
        stage=stage,
        query=item.query,
        candidates=retrieval["candidates"],
        generation_chunks=retrieval["generation_chunks"],
        answer=answer,
        refused=refused,
    )
    return {
        "id": item.id,
        "query_type": item.query_type,
        "query": item.query,
        "answerable": item.answerable,
        "refused": refused,
        "answer": answer,
        "citations": generated["citations"],
        "best_score": retrieval["best_score"],
        "retrieved_chunk_ids": recall_ids[:RECALL_K],
        "final_chunk_ids": ranked_ids[:RECALL_K],
        "generation_chunk_ids": generation_ids,
        "relevant_chunk_ids": sorted(relevant),
        "recall_at_10": recall_at_k(recall_ids, relevant, RECALL_K),
        "chunk_recall_at_10": chunk_recall_at_k(recall_ids, relevant, RECALL_K),
        "generation_hit": hit_at_k(generation_ids, relevant, len(generation_ids) or 1),
        "mrr": mrr(metric_ids, relevant),
        "faithfulness": faithfulness,
        "refusal_correct": refusal_correct,
        "answer_hit": answer_hit,
        "latency_ms": latency_ms,
        "cost": cost,
    }


def _warmup(conn, settings, tenant_id: str) -> None:
    run_stage(
        conn,
        settings=settings,
        tenant_id=tenant_id,
        query="SKU-1234",
        stage="hybrid_rerank",
    )


def _parse_stages(raw: str) -> tuple[str, ...]:
    stages = tuple(part.strip() for part in raw.split(",") if part.strip())
    unknown = [stage for stage in stages if stage not in STAGES]
    if not stages or unknown:
        raise SystemExit(f"Unknown stages {unknown or raw!r}. Choose from {', '.join(STAGES)}")
    return stages


def _count_types(queries: list[GoldenQuery]) -> dict[str, int]:
    counts = {"exact_id": 0, "semantic": 0, "unanswerable": 0}
    for item in queries:
        counts[item.query_type] += 1
    return counts


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        "pg-rag-engine evaluation",
        f"queries: {report['query_count']}  tenant: {report['tenant_id']}",
        f"types: {report['query_types']}",
        "",
        f"{'stage':<16} {'Recall@10':>10} {'MRR':>8} {'Faith':>8} {'Refuse':>8} {'p95_ms':>8} {'$/1k':>8}",
    ]
    for stage in report["stages"]:
        lines.append(
            f"{stage['stage']:<16} "
            f"{_fmt(stage['recall_at_10']):>10} "
            f"{_fmt(stage['mrr']):>8} "
            f"{_fmt(stage['faithfulness']):>8} "
            f"{_fmt(stage['refusal_accuracy']):>8} "
            f"{stage['p95_latency_ms']:8.1f} "
            f"{stage['estimated_cost_per_1000_usd']:8.4f}"
        )
        for query_type, metrics in stage["by_type"].items():
            lines.append(
                f"  {query_type:<14} "
                f"{_fmt(metrics['recall_at_10']):>10} "
                f"{_fmt(metrics['mrr']):>8} "
                f"{_fmt(metrics['faithfulness']):>8} "
                f"{_fmt(metrics['refusal_accuracy']):>8} "
                f"{metrics['p95_latency_ms']:8.1f}"
            )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
