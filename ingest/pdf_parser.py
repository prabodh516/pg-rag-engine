from __future__ import annotations

from pathlib import Path
from statistics import median

import pymupdf as fitz

from ingest.hashing import canonicalize
from ingest.models import Block, ParsedDocument
from ingest.tables import render_markdown_table


def parse_pdf(path: Path) -> ParsedDocument:
    document = fitz.open(path)
    try:
        font_sizes = _collect_font_sizes(document)
        body_size = median(font_sizes) if font_sizes else 11.0
        blocks: list[Block] = []
        for page_index, page in enumerate(document, start=1):
            blocks.extend(_parse_page(page, page_index, body_size))
    finally:
        document.close()

    return ParsedDocument(
        source_path=str(path),
        source_name=path.name,
        media_type="application/pdf",
        blocks=blocks,
    )


def _collect_font_sizes(document: fitz.Document) -> list[float]:
    sizes: list[float] = []
    for page in document:
        payload = page.get_text("dict")
        for block in payload.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size = float(span.get("size") or 0)
                    if size > 0:
                        sizes.append(size)
    return sizes


def _parse_page(page: fitz.Page, page_num: int, body_size: float) -> list[Block]:
    table_finder = page.find_tables()
    tables = list(getattr(table_finder, "tables", []) or [])
    table_boxes = [fitz.Rect(table.bbox) for table in tables]

    items: list[tuple[float, float, Block]] = []
    payload = page.get_text("dict")
    for raw in payload.get("blocks", []):
        if raw.get("type") != 0:
            continue
        bbox = fitz.Rect(raw["bbox"])
        if _overlaps_table(bbox, table_boxes):
            continue
        text, max_size, is_bold = _block_text_and_style(raw)
        text = canonicalize(text)
        if not text:
            continue
        if _is_heading(text, max_size, is_bold, body_size):
            items.append(
                (
                    bbox.y0,
                    bbox.x0,
                    Block(
                        type="heading",
                        text=text,
                        page_num=page_num,
                        heading_level=_heading_level(max_size, body_size),
                    ),
                )
            )
        else:
            items.append(
                (
                    bbox.y0,
                    bbox.x0,
                    Block(type="paragraph", text=text, page_num=page_num),
                )
            )

    for table in tables:
        extracted = table.extract() or []
        rows = [[("" if cell is None else str(cell)) for cell in row] for row in extracted]
        markdown = render_markdown_table(rows)
        if not markdown:
            continue
        bbox = fitz.Rect(table.bbox)
        items.append(
            (
                bbox.y0,
                bbox.x0,
                Block(type="table", text=markdown, page_num=page_num),
            )
        )

    items.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in items]


def _block_text_and_style(raw: dict) -> tuple[str, float, bool]:
    lines: list[str] = []
    max_size = 0.0
    bold_spans = 0
    span_count = 0
    for line in raw.get("lines", []):
        parts: list[str] = []
        for span in line.get("spans", []):
            text = span.get("text") or ""
            if text:
                parts.append(text)
            max_size = max(max_size, float(span.get("size") or 0))
            flags = int(span.get("flags") or 0)
            span_count += 1
            if flags & 2**4:
                bold_spans += 1
        line_text = "".join(parts).strip()
        if line_text:
            lines.append(line_text)
    is_bold = span_count > 0 and bold_spans / span_count >= 0.6
    return "\n".join(lines), max_size, is_bold


def _is_heading(text: str, max_size: float, is_bold: bool, body_size: float) -> bool:
    if len(text) > 140 or "\n" in text:
        return False
    if max_size >= body_size * 1.25:
        return True
    return is_bold and max_size >= body_size * 1.05 and len(text) <= 80


def _heading_level(max_size: float, body_size: float) -> int:
    if max_size >= body_size * 1.7:
        return 1
    if max_size >= body_size * 1.4:
        return 2
    return 3


def _overlaps_table(bbox: fitz.Rect, tables: list[fitz.Rect]) -> bool:
    area = bbox.get_area()
    if area <= 0:
        return False
    center = fitz.Point((bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2)
    for table in tables:
        if table.contains(center):
            return True
        intersection = bbox & table
        if intersection.get_area() / area >= 0.5:
            return True
    return False
