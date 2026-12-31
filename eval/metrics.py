from __future__ import annotations

from typing import Any, Iterable, Sequence


def relevant_chunk_ids(
    chunks: Sequence[dict[str, Any]],
    *,
    expected_sources: Sequence[str],
    expected_contains: Sequence[str],
    source_by_doc_id: dict[str, str],
) -> set[str]:
    """Return chunk ids that satisfy the gold source and answer-span labels."""
    if not expected_sources:
        return set()
    wanted_sources = set(expected_sources)
    needles = [needle.lower() for needle in expected_contains if needle]
    relevant: set[str] = set()
    for chunk in chunks:
        source_name = source_by_doc_id.get(str(chunk.get("doc_id") or ""), "")
        if source_name not in wanted_sources:
            continue
        content = str(chunk.get("content") or "").lower()
        if needles and not all(needle in content for needle in needles):
            continue
        chunk_id = str(chunk.get("chunk_id") or "")
        if chunk_id:
            relevant.add(chunk_id)
    return relevant


def recall_at_k(
    ranked_chunk_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 10,
) -> float | None:
    """Return 1.0 when any gold chunk is inside the top-k ranking."""
    return hit_at_k(ranked_chunk_ids, relevant_ids, k)


def chunk_recall_at_k(
    ranked_chunk_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 10,
) -> float | None:
    if not relevant_ids:
        return None
    retrieved = set(ranked_chunk_ids[:k])
    return len(retrieved & relevant_ids) / len(relevant_ids)


def hit_at_k(
    ranked_chunk_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 10,
) -> float | None:
    if not relevant_ids:
        return None
    return 1.0 if set(ranked_chunk_ids[:k]) & relevant_ids else 0.0


def mrr(ranked_chunk_ids: Sequence[str], relevant_ids: set[str]) -> float | None:
    if not relevant_ids:
        return None
    for index, chunk_id in enumerate(ranked_chunk_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / index
    return 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    if pct <= 0:
        return float(min(values))
    if pct >= 100:
        return float(max(values))
    ordered = sorted(float(value) for value in values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def mean(values: Iterable[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def answer_contains_gold(answer: str, expected_contains: Sequence[str]) -> bool:
    if not expected_contains:
        return False
    haystack = (answer or "").lower()
    return all(needle.lower() in haystack for needle in expected_contains)
