from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVAL_DIR / "golden_dataset.jsonl"
DEFAULT_CORPUS_DIR = EVAL_DIR / "corpus"
QUERY_TYPES = ("exact_id", "semantic", "unanswerable")
MIN_QUERIES = 50


@dataclass(frozen=True)
class GoldenQuery:
    id: str
    query_type: str
    query: str
    answerable: bool
    expected_sources: tuple[str, ...] = ()
    expected_contains: tuple[str, ...] = ()
    metadata_filter: dict[str, Any] | None = None

    @property
    def is_unanswerable(self) -> bool:
        return not self.answerable or self.query_type == "unanswerable"


@dataclass
class GoldenDataset:
    path: Path
    queries: list[GoldenQuery] = field(default_factory=list)

    def __iter__(self) -> Iterator[GoldenQuery]:
        return iter(self.queries)

    def __len__(self) -> int:
        return len(self.queries)

    def counts_by_type(self) -> dict[str, int]:
        counts = {query_type: 0 for query_type in QUERY_TYPES}
        for item in self.queries:
            counts[item.query_type] = counts.get(item.query_type, 0) + 1
        return counts


def load_golden_dataset(path: Path | str | None = None) -> GoldenDataset:
    dataset_path = Path(path) if path else DEFAULT_DATASET_PATH
    queries: list[GoldenQuery] = []
    seen_ids: set[str] = set()
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{dataset_path}:{line_number}: invalid JSON ({exc})") from exc
            query = _parse_query(payload, dataset_path, line_number)
            if query.id in seen_ids:
                raise ValueError(f"{dataset_path}:{line_number}: duplicate id {query.id}")
            seen_ids.add(query.id)
            queries.append(query)

    dataset = GoldenDataset(path=dataset_path, queries=queries)
    _validate_dataset(dataset)
    return dataset


def _parse_query(payload: dict[str, Any], path: Path, line_number: int) -> GoldenQuery:
    required = ("id", "query_type", "query", "answerable")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"{path}:{line_number}: missing fields {missing}")

    query_type = str(payload["query_type"]).strip()
    if query_type not in QUERY_TYPES:
        raise ValueError(f"{path}:{line_number}: unsupported query_type {query_type!r}")

    answerable = bool(payload["answerable"])
    if query_type == "unanswerable" and answerable:
        raise ValueError(f"{path}:{line_number}: unanswerable queries must set answerable=false")
    if query_type != "unanswerable" and not answerable:
        raise ValueError(f"{path}:{line_number}: {query_type} queries must set answerable=true")

    sources = tuple(str(item) for item in payload.get("expected_sources") or [])
    contains = tuple(str(item) for item in payload.get("expected_contains") or [])
    if answerable and not sources:
        raise ValueError(f"{path}:{line_number}: answerable queries need expected_sources")
    if not answerable and (sources or contains):
        raise ValueError(f"{path}:{line_number}: unanswerable queries cannot declare gold sources")

    metadata_filter = payload.get("metadata_filter")
    if metadata_filter is not None and not isinstance(metadata_filter, dict):
        raise ValueError(f"{path}:{line_number}: metadata_filter must be an object")

    query_text = str(payload["query"]).strip()
    if not query_text:
        raise ValueError(f"{path}:{line_number}: query text is empty")

    return GoldenQuery(
        id=str(payload["id"]).strip(),
        query_type=query_type,
        query=query_text,
        answerable=answerable,
        expected_sources=sources,
        expected_contains=contains,
        metadata_filter=metadata_filter,
    )


def _validate_dataset(dataset: GoldenDataset) -> None:
    if len(dataset) < MIN_QUERIES:
        raise ValueError(
            f"{dataset.path} has {len(dataset)} queries; the golden set needs at least {MIN_QUERIES}"
        )
    counts = dataset.counts_by_type()
    missing_types = [query_type for query_type in QUERY_TYPES if counts.get(query_type, 0) == 0]
    if missing_types:
        raise ValueError(f"{dataset.path} is missing query types: {missing_types}")
