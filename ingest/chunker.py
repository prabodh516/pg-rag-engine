from __future__ import annotations

from ingest.config import Settings
from ingest.models import Block, Chunk
from ingest.tables import split_markdown_table
from ingest.tokens import count_tokens, split_to_token_limit, tail_tokens


def chunk_blocks(blocks: list[Block], settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer: list[Block] = []
    pending_heading: Block | None = None

    def flush_buffer(*, keep_overlap: bool) -> None:
        nonlocal buffer
        if not buffer:
            return
        content = _join_blocks(buffer)
        if not content:
            buffer = []
            return
        pages = [block.page_num for block in buffer]
        heading_path = buffer[-1].heading_path
        is_table = all(block.type == "table" for block in buffer)
        for piece in _split_prose_if_needed(content, settings):
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    content=piece,
                    page_num=min(pages),
                    page_end=max(pages),
                    heading_path=heading_path,
                    is_table=is_table,
                )
            )
        if keep_overlap and not is_table and settings.chunk_overlap_tokens > 0:
            overlap = tail_tokens(content, settings.chunk_overlap_tokens)
            if overlap:
                last = buffer[-1]
                buffer = [
                    Block(
                        type="paragraph",
                        text=overlap,
                        page_num=last.page_num,
                        heading_path=last.heading_path,
                    )
                ]
                return
        buffer = []

    for block in blocks:
        if block.type == "heading":
            flush_buffer(keep_overlap=False)
            pending_heading = block
            continue

        if pending_heading is not None:
            if not buffer:
                buffer.append(pending_heading)
            pending_heading = None

        if block.type == "table":
            flush_buffer(keep_overlap=False)
            table_heading = block.heading_path
            prefix = ""
            if table_heading:
                prefix = table_heading[-1] + "\n\n"
            for piece in split_markdown_table(
                block.text, settings.chunk_max_tokens, count_tokens
            ):
                content = f"{prefix}{piece}".strip() if prefix else piece
                chunks.append(
                    Chunk(
                        chunk_index=len(chunks),
                        content=content,
                        page_num=block.page_num,
                        page_end=block.page_num,
                        heading_path=block.heading_path,
                        is_table=True,
                    )
                )
            continue

        candidate = buffer + [block]
        candidate_tokens = count_tokens(_join_blocks(candidate))
        if buffer and candidate_tokens > settings.chunk_target_tokens:
            flush_buffer(keep_overlap=True)
            if pending_heading is None and block.heading_path:
                # Keep section identity on the continued chunk.
                heading_text = block.heading_path[-1]
                if not buffer or buffer[0].text != heading_text:
                    buffer.insert(
                        0,
                        Block(
                            type="heading",
                            text=heading_text,
                            page_num=block.page_num,
                            heading_level=len(block.heading_path),
                            heading_path=block.heading_path,
                        ),
                    )
        buffer.append(block)

        if count_tokens(_join_blocks(buffer)) >= settings.chunk_max_tokens:
            flush_buffer(keep_overlap=True)

    flush_buffer(keep_overlap=False)
    if pending_heading is not None and not chunks:
        chunks.append(
            Chunk(
                chunk_index=0,
                content=pending_heading.text,
                page_num=pending_heading.page_num,
                page_end=pending_heading.page_num,
                heading_path=pending_heading.heading_path,
                is_table=False,
            )
        )
    return chunks


def _join_blocks(blocks: list[Block]) -> str:
    return "\n\n".join(block.text for block in blocks if block.text).strip()


def _split_prose_if_needed(content: str, settings: Settings) -> list[str]:
    if count_tokens(content) <= settings.chunk_max_tokens:
        return [content]
    return split_to_token_limit(content, settings.chunk_max_tokens)
