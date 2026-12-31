from __future__ import annotations

import re
from typing import Any

import httpx

from ingest.config import Settings


REFUSAL_TEXT = "Not found in documents"
CITATION_RE = re.compile(r"\[([^,\]]+),\s*(\d+)\]")


def answer_query(
    query: str,
    chunks: list[dict[str, Any]],
    settings: Settings,
    *,
    refused: bool,
) -> dict[str, Any]:
    grounded = [
        chunk
        for chunk in chunks
        if float(chunk.get("rerank_score") or 0.0) >= settings.rerank_min_score
    ]
    if refused or not grounded:
        return {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "refused": True,
        }

    if settings.uses_openai_generation:
        answer = _openai_answer(query, grounded, settings)
    else:
        answer = _local_answer(grounded)

    citations = _citations_from_answer(answer, grounded)
    if not citations:
        answer = _local_answer(grounded)
        citations = _citations_from_answer(answer, grounded)
    if not citations:
        return {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "refused": True,
        }
    return {
        "answer": answer,
        "citations": citations,
        "refused": False,
    }


def _local_answer(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        snippet = _snippet(str(chunk.get("content") or ""))
        if not snippet:
            continue
        parts.append(f"{snippet} [{chunk['doc_id']}, {chunk['page_num']}]")
    return " ".join(parts) if parts else REFUSAL_TEXT


def _openai_answer(query: str, chunks: list[dict[str, Any]], settings: Settings) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when GENERATION_PROVIDER=openai")

    context_lines = []
    for index, chunk in enumerate(chunks, start=1):
        context_lines.append(
            f"[{index}] doc_id={chunk['doc_id']} page_num={chunk['page_num']}\n"
            f"{chunk.get('content') or ''}"
        )
    system = (
        "Answer using only the provided passages. "
        "Every factual sentence must include a citation in the form [doc_id, page_num]. "
        f'If the passages do not contain the answer, reply exactly: "{REFUSAL_TEXT}".'
    )
    user = f"Question: {query}\n\nPassages:\n" + "\n\n".join(context_lines)
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.generation_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=60.0,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return (content or "").strip() or REFUSAL_TEXT


def _citations_from_answer(answer: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    allowed = {(str(chunk["doc_id"]), int(chunk["page_num"])) for chunk in chunks}
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for doc_id, page_num in CITATION_RE.findall(answer):
        key = (doc_id.strip(), int(page_num))
        if key not in allowed or key in seen:
            continue
        seen.add(key)
        found.append({"doc_id": key[0], "page_num": key[1]})
    return found


def _snippet(text: str, limit: int = 280) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"
