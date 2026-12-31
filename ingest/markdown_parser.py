from __future__ import annotations

from pathlib import Path

from markdown_it import MarkdownIt

from ingest.hashing import canonicalize
from ingest.models import Block, ParsedDocument
from ingest.tables import render_markdown_table


def _parser() -> MarkdownIt:
    return MarkdownIt("commonmark", {"html": False}).enable("table")


def parse_markdown(path: Path) -> ParsedDocument:
    text = path.read_text(encoding="utf-8")
    tokens = _parser().parse(text)
    blocks: list[Block] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            level = int(token.tag[1])
            inline = tokens[i + 1]
            heading = canonicalize(inline.content)
            if heading:
                blocks.append(
                    Block(type="heading", text=heading, page_num=1, heading_level=level)
                )
            i += 3
            continue
        if token.type == "paragraph_open":
            inline = tokens[i + 1]
            paragraph = canonicalize(inline.content)
            if paragraph:
                blocks.append(Block(type="paragraph", text=paragraph, page_num=1))
            i += 3
            continue
        if token.type in {"fence", "code_block"}:
            code = canonicalize(token.content)
            if code:
                blocks.append(Block(type="code", text=code, page_num=1))
            i += 1
            continue
        if token.type == "table_open":
            rows, consumed = _read_table(tokens, i)
            table = render_markdown_table(rows)
            if table:
                blocks.append(Block(type="table", text=table, page_num=1))
            i += consumed
            continue
        if token.type in {"bullet_list_open", "ordered_list_open"}:
            list_text, consumed = _read_list(tokens, i)
            if list_text:
                blocks.append(Block(type="list", text=list_text, page_num=1))
            i += consumed
            continue
        i += 1

    return ParsedDocument(
        source_path=str(path),
        source_name=path.name,
        media_type="text/markdown",
        blocks=blocks,
    )


def _read_table(tokens, start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    current: list[str] | None = None
    i = start
    while i < len(tokens):
        token = tokens[i]
        if token.type == "tr_open":
            current = []
        elif token.type in {"th_open", "td_open"}:
            inline = tokens[i + 1]
            cell = inline.content if inline.type == "inline" else ""
            if current is not None:
                current.append(cell)
            i += 3
            continue
        elif token.type == "tr_close" and current is not None:
            rows.append(current)
            current = None
        elif token.type == "table_close":
            return rows, i - start + 1
        i += 1
    return rows, i - start


def _read_list(tokens, start: int) -> tuple[str, int]:
    ordered = tokens[start].type == "ordered_list_open"
    close_type = "ordered_list_close" if ordered else "bullet_list_close"
    items: list[str] = []
    depth = 0
    i = start
    item_parts: list[str] = []
    index = 1
    while i < len(tokens):
        token = tokens[i]
        if token.type in {"bullet_list_open", "ordered_list_open"}:
            depth += 1
        elif token.type in {"bullet_list_close", "ordered_list_close"}:
            depth -= 1
            if depth == 0 and token.type == close_type:
                if item_parts:
                    items.append(" ".join(item_parts).strip())
                    item_parts = []
                break
        elif token.type == "list_item_open" and depth == 1:
            item_parts = []
        elif token.type == "inline" and depth >= 1:
            item_parts.append(token.content.strip())
        elif token.type == "list_item_close" and depth == 1:
            text = " ".join(part for part in item_parts if part).strip()
            if text:
                prefix = f"{index}." if ordered else "-"
                items.append(f"{prefix} {text}")
                index += 1
            item_parts = []
        i += 1
    return "\n".join(items), i - start + 1
