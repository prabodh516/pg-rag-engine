from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    encoder = _encoder()
    if encoder is None:
        return max(1, len(text.split()))
    return len(encoder.encode(text))


def tail_tokens(text: str, n_tokens: int) -> str:
    if n_tokens <= 0 or not text:
        return ""
    encoder = _encoder()
    if encoder is None:
        words = text.split()
        return " ".join(words[-n_tokens:])
    ids = encoder.encode(text)
    if len(ids) <= n_tokens:
        return text
    return encoder.decode(ids[-n_tokens:]).strip()


def split_to_token_limit(text: str, max_tokens: int) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    encoder = _encoder()
    if encoder is None:
        words = text.split()
        parts: list[str] = []
        for i in range(0, len(words), max_tokens):
            parts.append(" ".join(words[i : i + max_tokens]))
        return parts or [text]
    ids = encoder.encode(text)
    parts = []
    for i in range(0, len(ids), max_tokens):
        parts.append(encoder.decode(ids[i : i + max_tokens]).strip())
    return [part for part in parts if part]
