from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


BlockType = str


@dataclass
class Block:
    type: BlockType
    text: str
    page_num: int
    heading_level: int | None = None
    heading_path: tuple[str, ...] = ()


@dataclass
class Chunk:
    chunk_index: int
    content: str
    page_num: int
    page_end: int
    heading_path: tuple[str, ...]
    is_table: bool
    content_sha256: str = ""
    chunk_id: str = ""
    contextual_header: str | None = None
    retrieval_text: str = ""
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    source_path: str
    source_name: str
    media_type: str
    blocks: list[Block]


@dataclass
class SyncStats:
    discovered: int = 0
    skipped_documents: int = 0
    ingested_documents: int = 0
    deleted_documents: int = 0
    chunks_written: int = 0
    chunks_skipped: int = 0
    chunks_embedded: int = 0
    chunks_deleted: int = 0
    dry_run: bool = False

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "discovered": self.discovered,
            "skipped_documents": self.skipped_documents,
            "ingested_documents": self.ingested_documents,
            "deleted_documents": self.deleted_documents,
            "chunks_written": self.chunks_written,
            "chunks_skipped": self.chunks_skipped,
            "chunks_embedded": self.chunks_embedded,
            "chunks_deleted": self.chunks_deleted,
            "dry_run": self.dry_run,
        }
