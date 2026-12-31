from __future__ import annotations

import re
from typing import Any


REFUSAL_TEXT = "Not found in documents"
CITATION_RE = re.compile(r"\[([^,\]]+),\s*(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def grounded_chunks(
    chunks: list[dict[str, Any]], min_score: float
) -> list[dict[str, Any]]:
    return [
        chunk
        for chunk in chunks
        if float(chunk.get("rerank_score") or 0.0) >= min_score
    ]


def allowed_citations(chunks: list[dict[str, Any]]) -> set[tuple[str, int]]:
    allowed: set[tuple[str, int]] = set()
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id") or "").strip()
        if not doc_id:
            continue
        start = int(chunk.get("page_num") or 0)
        end = int(chunk.get("page_end") or start)
        if start <= 0:
            continue
        for page_num in range(start, max(start, end) + 1):
            allowed.add((doc_id, page_num))
    return allowed


def extract_citations(
    answer: str, chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    allowed = allowed_citations(chunks)
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for doc_id, page_num in CITATION_RE.findall(answer or ""):
        key = (doc_id.strip(), int(page_num))
        if key not in allowed or key in seen:
            continue
        seen.add(key)
        found.append({"doc_id": key[0], "page_num": key[1]})
    return found


def strip_invalid_citations(answer: str, chunks: list[dict[str, Any]]) -> str:
    allowed = allowed_citations(chunks)

    def _keep(match: re.Match[str]) -> str:
        key = (match.group(1).strip(), int(match.group(2)))
        if key in allowed:
            return f"[{key[0]}, {key[1]}]"
        return ""

    cleaned = CITATION_RE.sub(_keep, answer or "")
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def format_citation(chunk: dict[str, Any]) -> str:
    return f"[{chunk['doc_id']}, {int(chunk['page_num'])}]"


def local_cited_answer(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        snippet = snippet_text(str(chunk.get("content") or ""))
        if not snippet:
            continue
        parts.append(f"{snippet} {format_citation(chunk)}")
    return " ".join(parts)


def enforce_citations(
    answer: str, chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Keep only grounded [doc_id, page_num] citations, or refuse."""
    text = (answer or "").strip()
    if not text or text == REFUSAL_TEXT:
        return _refusal(revised=text != REFUSAL_TEXT)

    cleaned = strip_invalid_citations(text, chunks)
    if not cleaned or cleaned == REFUSAL_TEXT:
        return _refusal()

    cited = _ensure_sentence_citations(cleaned, chunks)
    if cited is None:
        repaired = local_cited_answer(chunks)
        citations = extract_citations(repaired, chunks)
        if citations:
            return {
                "answer": repaired,
                "citations": citations,
                "refused": False,
                "revised": True,
            }
        return _refusal()

    citations = extract_citations(cited, chunks)
    if not citations:
        return _refusal()
    return {
        "answer": cited,
        "citations": citations,
        "refused": False,
        "revised": cited != text,
    }


def snippet_text(text: str, limit: int = 280) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _ensure_sentence_citations(
    answer: str, chunks: list[dict[str, Any]]
) -> str | None:
    if not chunks:
        return None
    rewritten: list[str] = []
    for sentence in _sentences(answer):
        if extract_citations(sentence, chunks):
            rewritten.append(sentence)
            continue
        support = _best_supporting_chunk(sentence, chunks)
        if support is None:
            return None
        rewritten.append(f"{sentence.rstrip()} {format_citation(support)}")
    return " ".join(rewritten)


def _sentences(answer: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_RE.split(answer) if part.strip()]
    if not parts:
        return [answer] if answer else []
    merged: list[str] = []
    for part in parts:
        if merged and CITATION_RE.fullmatch(part):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _best_supporting_chunk(
    sentence: str, chunks: list[dict[str, Any]]
) -> dict[str, Any] | None:
    sentence_tokens = set(_tokens(sentence))
    if not sentence_tokens:
        return None
    best: dict[str, Any] | None = None
    best_overlap = 0
    for chunk in chunks:
        overlap = len(sentence_tokens & set(_tokens(str(chunk.get("content") or ""))))
        if overlap > best_overlap:
            best = chunk
            best_overlap = overlap
    if best is not None and best_overlap > 0:
        return best
    return None


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())


def _refusal(*, revised: bool = True) -> dict[str, Any]:
    return {
        "answer": REFUSAL_TEXT,
        "citations": [],
        "refused": True,
        "revised": revised,
    }
