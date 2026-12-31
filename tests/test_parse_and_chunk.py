from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from ingest.chunker import chunk_blocks
from ingest.config import load_settings
from ingest.hashing import document_fingerprint, sha256_text
from ingest.parse import parse_source
from ingest.tables import split_markdown_table
from ingest.tokens import count_tokens


MARKDOWN = """# Warranty Guide

SKU-1234 is covered for 24 months.

| SKU | Coverage | Term |
| --- | --- | --- |
| SKU-1234 | Full | 24 months |
| ERR-9001 | Parts | 12 months |

## Exclusions

Water damage is excluded.
"""


def test_markdown_keeps_tables_and_headings(tmp_path: Path) -> None:
    path = tmp_path / "warranty.md"
    path.write_text(MARKDOWN, encoding="utf-8")
    parsed = parse_source(path)

    types = [block.type for block in parsed.blocks]
    assert "heading" in types
    assert "table" in types
    table = next(block for block in parsed.blocks if block.type == "table")
    assert "SKU-1234" in table.text
    assert "ERR-9001" in table.text
    assert "|" in table.text
    heading_paths = [block.heading_path for block in parsed.blocks if block.type == "paragraph"]
    assert ("Warranty Guide",) in heading_paths
    assert ("Warranty Guide", "Exclusions") in heading_paths


def test_chunking_keeps_table_intact(tmp_path: Path) -> None:
    path = tmp_path / "warranty.md"
    path.write_text(MARKDOWN, encoding="utf-8")
    parsed = parse_source(path)
    chunks = chunk_blocks(parsed.blocks, load_settings())
    table_chunks = [chunk for chunk in chunks if chunk.is_table]
    assert len(table_chunks) == 1
    assert "SKU-1234" in table_chunks[0].content
    assert "ERR-9001" in table_chunks[0].content
    assert table_chunks[0].page_num == 1
    prose = " ".join(chunk.content for chunk in chunks if not chunk.is_table)
    assert "Water damage is excluded." in prose


def test_large_table_repeats_header() -> None:
    rows = ["| SKU | Note |", "| --- | --- |"]
    rows.extend(f"| SKU-{i:04d} | coverage text for row {i} |" for i in range(40))
    table = "\n".join(rows)
    pieces = split_markdown_table(table, max_tokens=80, count_tokens=count_tokens)
    assert len(pieces) > 1
    for piece in pieces:
        assert piece.splitlines()[0] == "| SKU | Note |"
        assert "SKU-" in piece


def test_pdf_extracts_table_and_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "invoice.pdf"
    _write_table_pdf(path)
    parsed = parse_source(path)
    assert parsed.blocks
    assert all(block.page_num == 1 for block in parsed.blocks)
    combined = "\n".join(block.text for block in parsed.blocks)
    assert "INV-1001" in combined
    tables = [block for block in parsed.blocks if block.type == "table"]
    assert tables, f"expected a table block, got {[block.type for block in parsed.blocks]}: {combined}"
    assert "INV-1001" in tables[0].text
    assert "|" in tables[0].text


def test_document_fingerprint_changes_when_text_changes(tmp_path: Path) -> None:
    settings = load_settings()
    path = tmp_path / "doc.md"
    path.write_text("# Title\n\nOriginal paragraph.\n", encoding="utf-8")
    first = document_fingerprint(parse_source(path).blocks, settings)
    path.write_text("# Title\n\nOriginal paragraph.\n", encoding="utf-8")
    same = document_fingerprint(parse_source(path).blocks, settings)
    path.write_text("# Title\n\nChanged paragraph.\n", encoding="utf-8")
    changed = document_fingerprint(parse_source(path).blocks, settings)
    assert first == same
    assert first != changed
    assert sha256_text("abc") == sha256_text("abc\n")


def _write_table_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Invoice Register", fontsize=18)
    page.insert_text((72, 90), "Open invoices for the current quarter.", fontsize=11)

    origin_x, origin_y = 72, 130
    col_w, row_h = 140, 24
    rows = [
        ["Invoice", "SKU", "Amount"],
        ["INV-1001", "SKU-1234", "42.00"],
        ["INV-1002", "SKU-9999", "18.50"],
    ]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            rect = fitz.Rect(
                origin_x + c * col_w,
                origin_y + r * row_h,
                origin_x + (c + 1) * col_w,
                origin_y + (r + 1) * row_h,
            )
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 6, rect.y0 + 16), value, fontsize=11)
    doc.save(path)
    doc.close()
