from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from api.citations import (
    REFUSAL_TEXT,
    enforce_citations,
    grounded_chunks,
    local_cited_answer,
)
from ingest.config import Settings


def answer_query(
    query: str,
    chunks: list[dict[str, Any]],
    settings: Settings,
    *,
    refused: bool,
) -> dict[str, Any]:
    grounded = grounded_chunks(chunks, settings.rerank_min_score)
    if refused or not grounded:
        return _refusal_payload()

    raw = "".join(iter_answer_tokens(query, grounded, settings))
    guarded = enforce_citations(raw, grounded)
    if guarded["refused"]:
        return _refusal_payload()
    return {
        "answer": guarded["answer"],
        "citations": guarded["citations"],
        "refused": False,
        "revised": bool(guarded.get("revised")),
    }


def iter_answer_tokens(
    query: str,
    chunks: list[dict[str, Any]],
    settings: Settings,
) -> Iterator[str]:
    if settings.uses_openai_generation:
        yield from _openai_tokens(query, chunks, settings)
        return
    yield from _local_tokens(chunks)


def finalize_streamed_answer(
    raw_answer: str,
    chunks: list[dict[str, Any]],
    settings: Settings,
    *,
    refused: bool,
) -> dict[str, Any]:
    grounded = grounded_chunks(chunks, settings.rerank_min_score)
    if refused or not grounded:
        return _refusal_payload()
    guarded = enforce_citations(raw_answer, grounded)
    if guarded["refused"]:
        return _refusal_payload()
    return {
        "answer": guarded["answer"],
        "citations": guarded["citations"],
        "refused": False,
        "revised": bool(guarded.get("revised")) or guarded["answer"] != raw_answer.strip(),
    }


def _local_tokens(chunks: list[dict[str, Any]]) -> Iterator[str]:
    answer = local_cited_answer(chunks) or REFUSAL_TEXT
    yield from _split_preserving_tokens(answer)


def _openai_tokens(
    query: str, chunks: list[dict[str, Any]], settings: Settings
) -> Iterator[str]:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when GENERATION_PROVIDER=openai")

    with httpx.stream(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.generation_model,
            "temperature": 0,
            "stream": True,
            "messages": [
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": _user_prompt(query, chunks)},
            ],
        },
        timeout=60.0,
    ) as response:
        response.raise_for_status()
        emitted = False
        for line in response.iter_lines():
            token = _token_from_sse_line(line)
            if token:
                emitted = True
                yield token
        if not emitted:
            yield REFUSAL_TEXT


def _token_from_sse_line(line: str) -> str:
    if not line.startswith("data:"):
        return ""
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return ""
    payload = json.loads(data)
    choices = payload.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    return str(delta.get("content") or "")


def _system_prompt() -> str:
    return (
        "Answer using only the provided passages. "
        "Every factual sentence must include a citation in the form [doc_id, page_num]. "
        "Cite only doc_id and page_num values that appear in the passages. "
        f'If the passages do not contain the answer, reply exactly: "{REFUSAL_TEXT}".'
    )


def _user_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    context_lines = []
    for index, chunk in enumerate(chunks, start=1):
        page_num = chunk["page_num"]
        page_end = chunk.get("page_end") or page_num
        pages = str(page_num) if page_num == page_end else f"{page_num}-{page_end}"
        context_lines.append(
            f"[{index}] doc_id={chunk['doc_id']} page_num={page_num} pages={pages}\n"
            f"{chunk.get('content') or ''}"
        )
    return f"Question: {query}\n\nPassages:\n" + "\n\n".join(context_lines)


def _split_preserving_tokens(text: str) -> Iterator[str]:
    parts = text.split(" ")
    for index, part in enumerate(parts):
        if not part:
            continue
        yield part if index == 0 else f" {part}"


def _refusal_payload() -> dict[str, Any]:
    return {
        "answer": REFUSAL_TEXT,
        "citations": [],
        "refused": True,
        "revised": False,
    }
