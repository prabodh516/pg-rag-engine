from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

from ingest.config import Settings


DEFAULT_TOP_K = 5
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    settings: Settings,
    *,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Score Stage 1 candidates and keep the top passages for synthesis."""
    limit = max(1, min(DEFAULT_TOP_K, top_k if top_k is not None else settings.rerank_top_k))
    if not candidates:
        return []

    scores = _score_pairs(query, candidates, settings)
    ranked: list[dict[str, Any]] = []
    for candidate, score in zip(candidates, scores, strict=True):
        row = dict(candidate)
        row["rerank_score"] = float(score)
        ranked.append(row)
    ranked.sort(key=lambda row: (row["rerank_score"], row.get("rrf_score") or 0.0), reverse=True)
    return ranked[:limit]


def resolve_reranker_provider(settings: Settings) -> str:
    provider = settings.reranker_provider
    if provider in {"local", "cross-encoder"}:
        return provider
    if provider != "auto":
        raise ValueError(f"Unsupported RERANKER_PROVIDER: {provider}")
    return "cross-encoder" if _cross_encoder_available() else "local"


def _score_pairs(
    query: str,
    candidates: list[dict[str, Any]],
    settings: Settings,
) -> list[float]:
    provider = resolve_reranker_provider(settings)
    passages = [_passage_text(row) for row in candidates]
    if provider == "cross-encoder":
        return _cross_encoder_scores(query, passages, settings.reranker_model)
    return [_local_score(query, passage) for passage in passages]


def _passage_text(row: dict[str, Any]) -> str:
    return str(row.get("retrieval_text") or row.get("content") or "")


def _local_score(query: str, passage: str) -> float:
    """Offline stand-in used when the cross-encoder model is not installed.

    Production runs should set RERANKER_PROVIDER=cross-encoder so each query
    passage pair is scored jointly by the cross-encoder.
    """
    query_tokens = _tokens(query)
    passage_tokens = _tokens(passage)
    if not query_tokens or not passage_tokens:
        return 0.0

    passage_set = set(passage_tokens)
    overlap = sum(1 for token in query_tokens if token in passage_set) / len(query_tokens)
    query_norm = " ".join(query_tokens)
    passage_norm = " ".join(passage_tokens)
    phrase = 1.0 if query_norm and query_norm in passage_norm else 0.0
    id_tokens = [token for token in query_tokens if any(ch.isdigit() for ch in token)]
    id_hit = 1.0 if id_tokens and all(token in passage_set for token in id_tokens) else 0.0
    return min(1.0, (0.55 * overlap) + (0.25 * phrase) + (0.20 * id_hit))


def _cross_encoder_scores(query: str, passages: list[str], model_name: str) -> list[float]:
    model = _load_cross_encoder(model_name)
    pairs = [(query, passage) for passage in passages]
    raw_scores = model.predict(pairs, show_progress_bar=False)
    return [_sigmoid(float(score)) for score in raw_scores]


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "sentence-transformers is required for RERANKER_PROVIDER=cross-encoder. "
            'Install it with: pip install -e ".[rerank]"'
        ) from exc
    return CrossEncoder(model_name)


def _cross_encoder_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text or "")]


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp = math.exp(-value)
        return 1.0 / (1.0 + exp)
    exp = math.exp(value)
    return exp / (1.0 + exp)
