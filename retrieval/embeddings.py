from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from fastembed import TextEmbedding

from config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    # FastEmbed uses ONNX Runtime and CPU inference; model is downloaded on first use.
    cache_dir = Path(os.path.expanduser("~/.cache/fastembed"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=settings.embedding_model, cache_dir=str(cache_dir))


def embed_documents(texts: Iterable[str]) -> list[list[float]]:
    values = [str(text) for text in texts]
    if not values:
        return []
    model = get_embedding_model()
    return [vector.tolist() for vector in model.passage_embed(values, batch_size=32)]


def embed_query(query: str) -> list[float]:
    model = get_embedding_model()
    # BGE v1.5 can be used without a query prefix; evaluate prefixing on task data
    # before changing this because documents and queries must use compatible settings.
    return next(model.query_embed(query)).tolist()
