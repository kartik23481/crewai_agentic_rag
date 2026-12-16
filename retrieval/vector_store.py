from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb

from config import settings
from ingestion.text_processing import chunk_text
from retrieval.embeddings import embed_documents, embed_query
from retrieval.ids import stable_id

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())



class ChromaKnowledgeBase:
    """Persistent Chroma store with BGE vectors and lightweight BM25 hybrid search."""

    def __init__(self, path: str | None = None, collection_name: str | None = None):
        self.path = path or settings.chroma_path
        Path(self.path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.path)
        self.collection_name = collection_name or settings.collection_name
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model, "embedding_dimension": 384},
        )
        metadata = self.collection.metadata or {}
        dimension = metadata.get("embedding_dimension")
        stored_model = metadata.get("embedding_model")
        if stored_model and stored_model != settings.embedding_model:
            raise ValueError(
                f"Collection {self.collection_name!r} uses {stored_model!r}; "
                f"this application uses {settings.embedding_model!r}. Use a fresh collection and re-index."
            )
        if dimension not in (None, 384):
            raise ValueError(
                f"Collection {self.collection_name!r} has {dimension}-dimensional vectors. "
                "Use a new collection name and re-index with BGE Small."
            )

    def index_sections(
        self,
        source: str,
        source_type: str,
        sections: list[dict[str, Any]],
        filename: str = "",
    ) -> int:
        """Replace one source atomically at the application level; preserve other sources."""
        all_chunks: list[str] = []
        all_metadata: list[dict[str, Any]] = []
        for section_index, section in enumerate(sections):
            text = str(section.get("text", "") or "").strip()
            for chunk_index, chunk in enumerate(
                chunk_text(text, settings.chunk_chars, settings.chunk_overlap)
            ):
                all_chunks.append(chunk)
                meta: dict[str, Any] = {
                    "source": source,
                    "source_type": source_type,
                    "filename": filename or "",
                    "section_index": section_index,
                    "chunk_index": chunk_index,
                }
                for key in ("page_number", "title"):
                    value = section.get(key)
                    if value is not None:
                        meta[key] = int(value) if key == "page_number" else str(value)[:250]
                all_metadata.append(meta)

        if not all_chunks:
            return 0

        ids = [
            stable_id(source, meta["section_index"], meta["chunk_index"], chunk)
            for chunk, meta in zip(all_chunks, all_metadata)
        ]
        vectors = embed_documents(all_chunks)
        # Delete old chunks only after the replacement vectors were generated successfully.
        # Other indexed sources are never touched.
        self.collection.delete(where={"source": source})
        for start in range(0, len(all_chunks), 48):
            end = start + 48
            self.collection.upsert(
                ids=ids[start:end],
                documents=all_chunks[start:end],
                metadatas=all_metadata[start:end],
                embeddings=vectors[start:end],
            )
        return len(all_chunks)

    def _bm25_rank(self, query: str, limit: int = 3000) -> list[tuple[str, float]]:
        data = self.collection.get(include=["documents"], limit=limit)
        ids = data.get("ids", [])
        docs = data.get("documents", [])
        if not docs:
            return []
        query_terms = _tokens(query)
        if not query_terms:
            return []
        tokenized = [_tokens(doc) for doc in docs]
        n_docs = len(tokenized)
        avg_len = sum(map(len, tokenized)) / max(n_docs, 1)
        document_frequency: Counter[str] = Counter()
        for terms in tokenized:
            document_frequency.update(set(terms))
        scores: list[tuple[str, float]] = []
        k1, b = 1.5, 0.75
        for doc_id, terms in zip(ids, tokenized):
            frequencies = Counter(terms)
            doc_len = len(terms)
            score = 0.0
            for term in query_terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                df = document_frequency.get(term, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denominator = tf + k1 * (1 - b + b * doc_len / max(avg_len, 1))
                score += idf * (tf * (k1 + 1)) / denominator
            if score > 0:
                scores.append((doc_id, score))
        return sorted(scores, key=lambda item: item[1], reverse=True)

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        count = self.collection.count()
        if count == 0 or not query.strip():
            return []
        top_k = top_k or settings.retrieval_top_k
        query_vector = embed_query(query)
        vector_result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(max(top_k * 3, top_k), count),
            include=["documents", "metadatas", "distances"],
        )
        vector_ids = vector_result.get("ids", [[]])[0]
        vector_docs = vector_result.get("documents", [[]])[0]
        vector_metas = vector_result.get("metadatas", [[]])[0]
        vector_distances = vector_result.get("distances", [[]])[0]
        vector_rank: dict[str, int] = {doc_id: rank for rank, doc_id in enumerate(vector_ids, 1)}
        vector_data: dict[str, dict[str, Any]] = {}
        for doc_id, doc, meta, distance in zip(vector_ids, vector_docs, vector_metas, vector_distances):
            vector_data[doc_id] = {
                "id": doc_id,
                "text": doc,
                **(meta or {}),
                "similarity": 1.0 - float(distance),
            }

        lexical = self._bm25_rank(query)
        lexical_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(lexical, 1)}
        all_ids = set(vector_rank) | set(lexical_rank)
        fused: list[tuple[str, float]] = []
        for doc_id in all_ids:
            score = 0.0
            if doc_id in vector_rank:
                score += 1.0 / (60 + vector_rank[doc_id])
            if doc_id in lexical_rank:
                score += 1.0 / (60 + lexical_rank[doc_id])
            fused.append((doc_id, score))
        fused.sort(key=lambda item: (-item[1], item[0]))

        missing_ids = [doc_id for doc_id, _ in fused[:top_k] if doc_id not in vector_data]
        if missing_ids:
            extra = self.collection.get(ids=missing_ids, include=["documents", "metadatas"])
            for doc_id, doc, meta in zip(extra.get("ids", []), extra.get("documents", []), extra.get("metadatas", [])):
                vector_data[doc_id] = {"id": doc_id, "text": doc, **(meta or {}), "similarity": None}

        results: list[dict[str, Any]] = []
        for doc_id, rrf_score in fused[:top_k]:
            item = vector_data.get(doc_id)
            if item:
                item["rrf_score"] = rrf_score
                results.append(item)
        return results

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> list[dict[str, str]]:
        data = self.collection.get(include=["metadatas"], limit=10000)
        unique: dict[str, str] = {}
        for meta in data.get("metadatas", []):
            source = str(meta.get("source", ""))
            if source:
                unique[source] = str(meta.get("source_type", "unknown"))
        return [{"source": source, "source_type": kind} for source, kind in sorted(unique.items())]

    def clear(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model, "embedding_dimension": 384},
        )
