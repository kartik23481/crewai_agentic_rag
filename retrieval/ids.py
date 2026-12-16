from __future__ import annotations

import hashlib


def stable_id(source: str, section_index: int, chunk_index: int, text: str) -> str:
    """Stable, source-scoped chunk identifier for idempotent indexing."""
    raw = f"{source}|{section_index}|{chunk_index}|{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]
