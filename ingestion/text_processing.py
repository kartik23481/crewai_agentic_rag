from __future__ import annotations

import re
from typing import Iterable


def clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = "\n".join(line.strip() for line in text.splitlines())
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1100, overlap: int = 160) -> list[str]:
    """Character-based chunking with paragraph/sentence boundaries and overlap.

    BGE Small supports up to 512 tokens. This conservative character window keeps
    ordinary English chunks comfortably below that limit in most cases.
    """
    text = clean_text(text)
    if not text:
        return []
    if chunk_size < 200:
        raise ValueError("chunk_size must be at least 200 characters")
    overlap = max(0, min(overlap, chunk_size // 2))
    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        hard_end = min(start + chunk_size, length)
        end = hard_end
        if hard_end < length:
            # Prefer a paragraph or sentence boundary near the end of the window.
            floor = start + int(chunk_size * 0.65)
            candidates = [text.rfind("\n\n", floor, hard_end), text.rfind(". ", floor, hard_end)]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + (2 if text[boundary : boundary + 2] == ". " else 0)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def unique_queries(queries: Iterable[str], limit: int = 2) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for query in queries:
        q = re.sub(r"\s+", " ", str(query or "")).strip()
        key = q.casefold()
        if len(q) < 3 or key in seen:
            continue
        seen.add(key)
        result.append(q[:400])
        if len(result) >= limit:
            break
    return result
