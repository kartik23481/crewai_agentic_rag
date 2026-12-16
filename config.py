"""Central configuration for the Streamlit + CrewAI + Gemini RAG demo."""
from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _secret(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name, default)
        return str(value) if value is not None else default
    except Exception:
        return default


def _int_secret(name: str, default: int, maximum: int) -> int:
    try:
        return max(1, min(maximum, int(_secret(name, str(default)))))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = _secret("GEMINI_API_KEY")
    gemini_model: str = _secret("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
    tavily_api_key: str = _secret("TAVILY_API_KEY")
    chroma_path: str = _secret("CHROMA_PATH", "./chroma_db")
    # A fresh collection name prevents mixing old Gemini vectors with 384-d BGE vectors.
    collection_name: str = _secret("CHROMA_COLLECTION", "agentic_rag_bge_v1")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_chars: int = _int_secret("CHUNK_CHARS", 1100, 2000)
    chunk_overlap: int = _int_secret("CHUNK_OVERLAP", 160, 500)
    retrieval_top_k: int = _int_secret("RETRIEVAL_TOP_K", 8, 20)
    max_research_steps: int = _int_secret("MAX_RESEARCH_STEPS", 3, 4)
    max_retrieval_rounds: int = _int_secret("MAX_RETRIEVAL_ROUNDS", 3, 4)
    max_web_searches: int = _int_secret("MAX_WEB_SEARCHES", 2, 3)
    max_subqueries_per_action: int = _int_secret("MAX_SUBQUERIES_PER_ACTION", 2, 3)
    max_crawl_pages: int = _int_secret("MAX_CRAWL_PAGES", 12, 20)


settings = Settings()
