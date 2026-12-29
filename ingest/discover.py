from __future__ import annotations

from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".markdown", ".pdf"}


def resolve_source_path(path: Path) -> str:
    return path.expanduser().resolve().as_posix()


def discover_sources(path: Path) -> list[Path]:
    path = path.expanduser()
    if not path.exists():
        # A watched file may have been deleted; sync still needs to reconcile deletes.
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            return []
        raise FileNotFoundError(f"Ingest path does not exist: {path}")
    path = path.resolve()
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        return [path]
    files = [
        candidate
        for candidate in sorted(path.rglob("*"))
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return files


def is_under(source_path: str, root: Path) -> bool:
    root_resolved = root.expanduser().resolve()
    source = Path(source_path)
    try:
        source.resolve().relative_to(root_resolved)
        return True
    except ValueError:
        return source_path == root_resolved.as_posix()
