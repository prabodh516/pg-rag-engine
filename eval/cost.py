from __future__ import annotations

import os
from typing import Any, Sequence

from ingest.config import Settings
from ingest.tokens import count_tokens


# Published list prices used only to estimate production spend.
# Override with EVAL_* environment variables when the price card changes.
DEFAULT_EMBED_USD_PER_MILLION = 0.02  # text-embedding-3-small
DEFAULT_GEN_INPUT_USD_PER_MILLION = 0.15  # gpt-4o-mini
DEFAULT_GEN_OUTPUT_USD_PER_MILLION = 0.60
DEFAULT_RERANK_USD_PER_PAIR = 0.0  # local cross-encoder


def price_card() -> dict[str, float]:
    return {
        "embed_usd_per_million": _env_float(
            "EVAL_EMBED_USD_PER_MILLION", DEFAULT_EMBED_USD_PER_MILLION
        ),
        "gen_input_usd_per_million": _env_float(
            "EVAL_GEN_INPUT_USD_PER_MILLION", DEFAULT_GEN_INPUT_USD_PER_MILLION
        ),
        "gen_output_usd_per_million": _env_float(
            "EVAL_GEN_OUTPUT_USD_PER_MILLION", DEFAULT_GEN_OUTPUT_USD_PER_MILLION
        ),
        "rerank_usd_per_pair": _env_float(
            "EVAL_RERANK_USD_PER_PAIR", DEFAULT_RERANK_USD_PER_PAIR
        ),
    }


def estimate_query_cost(
    *,
    settings: Settings,
    stage: str,
    query: str,
    candidates: Sequence[dict[str, Any]],
    generation_chunks: Sequence[dict[str, Any]],
    answer: str,
    refused: bool,
) -> dict[str, float]:
    prices = price_card()
    embed_tokens = 0 if stage == "lexical" else count_tokens(query)
    rerank_pairs = len(candidates) if stage == "hybrid_rerank" else 0
    prompt_tokens = 0
    output_tokens = 0
    if not refused:
        prompt_tokens = _generation_prompt_tokens(query, generation_chunks, settings)
        output_tokens = count_tokens(answer)

    embed_usd = embed_tokens * prices["embed_usd_per_million"] / 1_000_000
    rerank_usd = rerank_pairs * prices["rerank_usd_per_pair"]
    generation_usd = (
        prompt_tokens * prices["gen_input_usd_per_million"]
        + output_tokens * prices["gen_output_usd_per_million"]
    ) / 1_000_000
    total = embed_usd + rerank_usd + generation_usd
    return {
        "embed_tokens": float(embed_tokens),
        "prompt_tokens": float(prompt_tokens),
        "output_tokens": float(output_tokens),
        "rerank_pairs": float(rerank_pairs),
        "embed_usd": embed_usd,
        "rerank_usd": rerank_usd,
        "generation_usd": generation_usd,
        "total_usd": total,
    }


def cost_per_thousand(total_usd: float, query_count: int) -> float:
    if query_count <= 0:
        return 0.0
    return (total_usd / query_count) * 1000.0


def _generation_prompt_tokens(
    query: str,
    chunks: Sequence[dict[str, Any]],
    settings: Settings,
) -> int:
    lines = [f"Question: {query}", "Passages:"]
    for index, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{index}] doc_id={chunk.get('doc_id')} page_num={chunk.get('page_num')}"
        )
        lines.append(str(chunk.get("content") or ""))
    system = (
        "Answer using only the provided passages. "
        "Every factual sentence must include a citation in the form [doc_id, page_num]."
    )
    # Local extractive answers still occupy a comparable context window.
    _ = settings
    return count_tokens(system) + count_tokens("\n".join(lines))


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)
