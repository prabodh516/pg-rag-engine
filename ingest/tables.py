from __future__ import annotations


def render_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    normalized = [list(row) + [""] * (width - len(row)) for row in rows]
    cleaned = [[_clean_cell(cell) for cell in row] for row in normalized]

    def fmt(row: list[str]) -> str:
        return "| " + " | ".join(row) + " |"

    header = fmt(cleaned[0])
    separator = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = [fmt(row) for row in cleaned[1:]]
    return "\n".join([header, separator, *body])


def split_markdown_table(table_markdown: str, max_tokens: int, count_tokens) -> list[str]:
    lines = [line for line in table_markdown.splitlines() if line.strip()]
    if len(lines) < 2 or count_tokens(table_markdown) <= max_tokens:
        return [table_markdown]

    header = lines[0]
    separator = lines[1] if set(lines[1].replace("|", "").strip()) <= {"-", " "} else None
    body_start = 2 if separator else 1
    body = lines[body_start:]
    prefix = [header] + ([separator] if separator else [])

    chunks: list[str] = []
    current_rows: list[str] = []
    for row in body:
        candidate_rows = current_rows + [row]
        candidate = "\n".join(prefix + candidate_rows)
        if current_rows and count_tokens(candidate) > max_tokens:
            chunks.append("\n".join(prefix + current_rows))
            current_rows = [row]
        else:
            current_rows = candidate_rows
    if current_rows:
        chunks.append("\n".join(prefix + current_rows))
    return chunks or [table_markdown]


def _clean_cell(cell: object) -> str:
    text = "" if cell is None else str(cell)
    return " ".join(text.replace("|", "\\|").split())
