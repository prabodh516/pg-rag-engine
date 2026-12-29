from __future__ import annotations

from pathlib import Path

from ingest.markdown_parser import parse_markdown
from ingest.models import ParsedDocument
from ingest.normalize import normalize_blocks
from ingest.pdf_parser import parse_pdf


def parse_source(path: Path) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        parsed = parse_markdown(path)
    elif suffix == ".pdf":
        parsed = parse_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    parsed.blocks = normalize_blocks(parsed.blocks)
    parsed.source_path = str(path)
    parsed.source_name = path.name
    return parsed
