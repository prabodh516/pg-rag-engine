from __future__ import annotations

import hashlib
import json
import time
from typing import Any


class QueryCache:
    """In-process cache keyed by tenant and the normalized query request."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = max(0, ttl_seconds)
        self._store: dict[str, tuple[float, dict[str, Any]]] = {}

    def make_key(
        self,
        *,
        tenant_id: str,
        query: str,
        metadata_filter: dict[str, Any] | None,
        top_k: int,
    ) -> str:
        payload = {
            "tenant_id": tenant_id,
            "query": " ".join(query.split()).lower(),
            "metadata_filter": metadata_filter or {},
            "top_k": top_k,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, value = item
        if self.ttl_seconds and time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return dict(value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        expires_at = time.monotonic() + self.ttl_seconds if self.ttl_seconds else float("inf")
        self._store[key] = (expires_at, dict(value))

    def invalidate_tenant(self, tenant_id: str) -> None:
        # Keys are hashes, so a tenant write clears the whole cache.
        # The cache is process-local and small; this keeps stale answers out.
        if tenant_id:
            self._store.clear()
