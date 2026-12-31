from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from typing import Any


class QueryCache:
    """In-process cache keyed by tenant and the normalized query request."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = max(0, ttl_seconds)
        self._store: dict[str, tuple[float, str, dict[str, Any]]] = {}

    def make_key(
        self,
        *,
        tenant_id: str,
        query: str,
        metadata_filter: dict[str, Any] | None,
        top_k: int,
        fingerprint: str = "",
    ) -> str:
        payload = {
            "tenant_id": tenant_id,
            "query": " ".join(query.split()).lower(),
            "metadata_filter": metadata_filter or {},
            "top_k": top_k,
            "fingerprint": fingerprint,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, _tenant_id, value = item
        if self.ttl_seconds and time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return deepcopy(value)

    def set(self, key: str, value: dict[str, Any], *, tenant_id: str) -> None:
        expires_at = time.monotonic() + self.ttl_seconds if self.ttl_seconds else float("inf")
        self._store[key] = (expires_at, tenant_id, deepcopy(value))

    def invalidate_tenant(self, tenant_id: str) -> None:
        if not tenant_id:
            return
        stale = [key for key, (_expires, cached_tenant, _value) in self._store.items() if cached_tenant == tenant_id]
        for key in stale:
            self._store.pop(key, None)
