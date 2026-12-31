from __future__ import annotations

import re
from typing import Any, Sequence

from api.generate import CITATION_RE, REFUSAL_TEXT


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.:/-][a-z0-9]+)*", re.IGNORECASE)
_ID_RE = re.compile(
    r"\b(?:SKU|INV|ERR|PO|RMA|LOT|CASE|ACC|SN|CUS|WAR)-?[A-Z0-9-]+\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "from",
    "with",
    "is",
    "are",
    "was",
    "were",
    "be",
    "by",
    "that",
    "this",
    "it",
    "as",
    "at",
    "if",
    "not",
    "do",
    "does",
    "did",
    "can",
    "cannot",
    "must",
    "should",
    "what",
    "which",
    "who",
    "when",
    "where",
    "how",
    "why",
}


def faithfulness_score(
    answer: str,
    chunks: Sequence[dict[str, Any]],
    *,
    refused: bool,
) -> float:
    """Score whether the answer is supported by retrieved passages.

    A refusal is faithful: the system declined instead of inventing facts.
    Otherwise each answer sentence must be grounded in the retrieved context,
    citations must resolve to those passages, and identifier tokens in the
    answer must appear in the context.
    """
    text = (answer or "").strip()
    if refused or text == REFUSAL_TEXT:
        return 1.0 if text == REFUSAL_TEXT else 0.0
    if not text or not chunks:
        return 0.0

    context = _context_text(chunks)
    context_tokens = set(_tokens(context))
    sentences = _sentences(text)
    if not sentences:
        return 0.0

    supported = sum(1 for sentence in sentences if _sentence_supported(sentence, context, context_tokens))
    score = supported / len(sentences)
    if not _citations_grounded(text, chunks):
        score *= 0.5
    if _unsupported_identifiers(text, context):
        score *= 0.5
    return max(0.0, min(1.0, score))


def _context_text(chunks: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        header = str(chunk.get("header") or chunk.get("contextual_header") or "")
        content = str(chunk.get("content") or "")
        parts.append(f"{header} {content}".strip())
    return " ".join(parts)


def _sentences(answer: str) -> list[str]:
    stripped = CITATION_RE.sub("", answer)
    compact = " ".join(stripped.split())
    if not compact:
        return []
    return [part.strip(" .") for part in _SENTENCE_RE.split(compact) if part.strip(" .")]


def _sentence_supported(sentence: str, context: str, context_tokens: set[str]) -> bool:
    normalized_sentence = " ".join(sentence.lower().split())
    normalized_context = " ".join(context.lower().split())
    if normalized_sentence and normalized_sentence in normalized_context:
        return True
    tokens = [token for token in _tokens(sentence) if token not in _STOPWORDS and len(token) > 1]
    if not tokens:
        return True
    hits = sum(1 for token in tokens if token in context_tokens)
    return (hits / len(tokens)) >= 0.7


def _citations_grounded(answer: str, chunks: Sequence[dict[str, Any]]) -> bool:
    citations = CITATION_RE.findall(answer)
    if not citations:
        return False
    allowed = {
        (str(chunk.get("doc_id")), int(chunk.get("page_num") or 0))
        for chunk in chunks
    }
    # page_end ranges are accepted by the API guardrail; eval mirrors that when present.
    ranges = []
    for chunk in chunks:
        start = int(chunk.get("page_num") or 0)
        end = int(chunk.get("page_end") or start)
        ranges.append((str(chunk.get("doc_id")), start, end))
    for doc_id, page_num in citations:
        page = int(page_num)
        key = (doc_id.strip(), page)
        if key in allowed:
            continue
        if any(item[0] == doc_id.strip() and item[1] <= page <= item[2] for item in ranges):
            continue
        return False
    return True


def _unsupported_identifiers(answer: str, context: str) -> bool:
    context_ids = {match.group(0).upper() for match in _ID_RE.finditer(context)}
    for match in _ID_RE.finditer(CITATION_RE.sub("", answer)):
        if match.group(0).upper() not in context_ids:
            return True
    return False


def _tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text or "")]
