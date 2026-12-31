from __future__ import annotations

import httpx

from ingest.config import Settings
from ingest.models import Chunk, ParsedDocument


def apply_headers(
    document: ParsedDocument,
    chunks: list[Chunk],
    settings: Settings,
    reusable_headers: dict[str, str] | None = None,
) -> list[Chunk]:
    reusable_headers = reusable_headers or {}
    for chunk in chunks:
        if not settings.contextual_headers:
            chunk.contextual_header = None
            chunk.retrieval_text = chunk.content
            continue
        cached = reusable_headers.get(chunk.content_sha256)
        if cached:
            chunk.contextual_header = cached
        else:
            chunk.contextual_header = build_header(document, chunk, settings)
        chunk.retrieval_text = f"{chunk.contextual_header}\n\n{chunk.content}".strip()
    return chunks


def build_header(document: ParsedDocument, chunk: Chunk, settings: Settings) -> str:
    if settings.uses_openai_headers:
        try:
            return _openai_header(document, chunk, settings)
        except Exception:
            return _fallback_header(document, chunk)
    return _fallback_header(document, chunk)


def _fallback_header(document: ParsedDocument, chunk: Chunk) -> str:
    section = " > ".join(chunk.heading_path) if chunk.heading_path else "body"
    page = (
        f"page {chunk.page_num}"
        if chunk.page_num == chunk.page_end
        else f"pages {chunk.page_num}-{chunk.page_end}"
    )
    kind = "table" if chunk.is_table else "passage"
    return f"Document: {document.source_name}. Section: {section}. This {kind} is from {page}."


def _openai_header(document: ParsedDocument, chunk: Chunk, settings: Settings) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI contextual headers")
    section = " > ".join(chunk.heading_path) if chunk.heading_path else "body"
    prompt = (
        "Write a short context header (50-100 tokens) that situates the chunk in its document. "
        "Do not repeat the chunk verbatim. Do not add facts that are not implied by the document name, "
        "section path, or chunk.\n\n"
        f"Document: {document.source_name}\n"
        f"Section: {section}\n"
        f"Pages: {chunk.page_num}-{chunk.page_end}\n"
        f"Chunk:\n{chunk.content}"
    )
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.header_model,
            "temperature": 0,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "system",
                    "content": "You write concise retrieval headers for document chunks.",
                },
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60.0,
    )
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"].strip()
    return text or _fallback_header(document, chunk)
