from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Iterable

from ingest.config import CHUNKER_VERSION, HEADER_PROMPT_VERSION, PARSER_VERSION, Settings
from ingest.models import Block, Chunk


def canonicalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(canonicalize(text).encode("utf-8")).hexdigest()


def make_doc_id(tenant_id: str, source_path: str) -> str:
    payload = f"{tenant_id}\0{source_path}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def make_chunk_id(doc_id: str, chunk_index: int, content_sha256: str) -> str:
    payload = f"{doc_id}:{chunk_index}:{content_sha256}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def document_fingerprint(blocks: Iterable[Block], settings: Settings) -> str:
    payload = {
        "parser_version": PARSER_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "embedding_model": settings.embedding_model,
        "embedding_provider": settings.embedding_provider,
        "headers_enabled": settings.contextual_headers,
        "header_model": settings.header_model if settings.contextual_headers else "",
        "header_prompt_version": HEADER_PROMPT_VERSION if settings.contextual_headers else "",
        "chunk_target_tokens": settings.chunk_target_tokens,
        "chunk_max_tokens": settings.chunk_max_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "blocks": [
            {
                "type": block.type,
                "text": canonicalize(block.text),
                "page_num": block.page_num,
                "heading_level": block.heading_level,
            }
            for block in blocks
        ],
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def assign_chunk_hashes(doc_id: str, chunks: list[Chunk]) -> list[Chunk]:
    for chunk in chunks:
        chunk.content_sha256 = sha256_text(chunk.content)
        chunk.chunk_id = make_chunk_id(doc_id, chunk.chunk_index, chunk.content_sha256)
        if not chunk.retrieval_text:
            chunk.retrieval_text = chunk.content
    return chunks
