from __future__ import annotations

from ingest.hashing import canonicalize
from ingest.models import Block


def normalize_blocks(blocks: list[Block]) -> list[Block]:
    heading_stack: list[tuple[int, str]] = []
    normalized: list[Block] = []
    for block in blocks:
        text = canonicalize(block.text)
        if not text:
            continue
        if block.type == "heading":
            level = block.heading_level or 1
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            normalized.append(
                Block(
                    type="heading",
                    text=text,
                    page_num=block.page_num,
                    heading_level=level,
                    heading_path=tuple(title for _, title in heading_stack),
                )
            )
            continue
        normalized.append(
            Block(
                type=block.type,
                text=text,
                page_num=block.page_num,
                heading_level=None,
                heading_path=tuple(title for _, title in heading_stack),
            )
        )
    return normalized
