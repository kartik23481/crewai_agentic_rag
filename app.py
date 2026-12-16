from __future__ import annotations

import streamlit as st
import traceback
from agents.flow import run_research
from config import settings
from ingestion.pdf_processor import extract_pdf_sections
from ingestion.web_crawler import crawl_site, fetch_urls
from retrieval.vector_store import ChromaKnowledgeBase

st.set_page_config(page_title="Agentic RAG | CrewAI + Gemini", page_icon="🧠", layout="wide")
st.title("🧠 Agentic RAG Research Assistant")
st.caption("CrewAI Flow · Gemini reasoning · BGE embeddings · ChromaDB · Tavily web research")


def get_secret(name: str, fallback: str = "") -> str:
    try:
        value = st.secrets.get(name, fallback)
        return str(value) if value else fallback
    except Exception:
        return fallback


@st.cache_resource(show_spinner="Loading local BGE embedding model and ChromaDB...")
def get_knowledge_base() -> ChromaKnowledgeBase:
    return ChromaKnowledgeBase()


with st.sidebar:
    st.header("API configuration")
    gemini_key = st.text_input(
        "Gemini API key",
        value=get_secret("GEMINI_API_KEY", settings.gemini_api_key),
        type="password",
        help="Gemini is used for research decisions and final answer synthesis, not embeddings.",
    )
    tavily_key = st.text_input(
        "Tavily API key",
        value=get_secret("TAVILY_API_KEY", settings.tavily_api_key),
        type="password",
        help="Required only when the controller chooses public web research.",
    )
    st.caption(f"Gemini model: `{settings.gemini_model}`")
    st.caption(f"Embedding model: `{settings.embedding_model}` (local CPU)")
    st.caption("Research steps are bounded to prevent endless tool loops.")
    st.divider()
    st.subheader("Knowledge base")
    try:
        kb = get_knowledge_base()
        st.metric("Indexed chunks", kb.count())
        sources = kb.list_sources()
        st.metric("Indexed sources", len(sources))
        if sources:
            with st.expander("View indexed sources"):
                for source in sources:
                    st.write(f"**{source['source_type']}** — {source['source']}")
        if st.button("Clear knowledge base", help="Permanently removes all indexed chunks from this local database."):
            kb.clear()
            st.success("Knowledge base cleared.")
            st.rerun()
    except Exception as exc:
        kb = None
        st.error(f"Knowledge base could not be initialized: {exc}")

if not gemini_key:
    st.warning("Add GEMINI_API_KEY in the sidebar or Streamlit secrets to ask questions.")
if not tavily_key:
    st.info("TAVILY_API_KEY is optional. Without it, the assistant can answer from indexed documents but cannot search the live web.")

tab_ingest, tab_chat, tab_about = st.tabs(["📚 Ingest sources", "💬 Ask questions", "ℹ️ Architecture"])

with tab_ingest:
    st.subheader("Upload PDFs")
    uploaded_pdfs = st.file_uploader(
        "Choose text-based PDF files", type=["pdf"], accept_multiple_files=True
    )
    st.subheader("Index website content")
    urls_text = st.text_area(
        "Enter one URL per line",
        placeholder="https://docs.example.com/\nhttps://example.org/research",
    )
    crawl = st.checkbox("Crawl same-domain pages", value=False)
    if crawl:
        st.caption(f"Maximum pages per starting URL: {settings.max_crawl_pages}")

    if st.button("Process and index sources", type="primary"):
        if kb is None:
            st.error("ChromaDB is not available.")
        elif not uploaded_pdfs and not urls_text.strip():
            st.warning("Upload at least one PDF or provide a website URL.")
        else:
            total_chunks = 0
            indexed_sources = 0
            failures: list[str] = []
            progress = st.progress(0)
            status = st.empty()
            try:
                pdfs = uploaded_pdfs or []
                for index, uploaded in enumerate(pdfs, start=1):
                    status.write(f"Extracting PDF {index}/{len(pdfs)}: {uploaded.name}")
                    try:
                        sections = extract_pdf_sections(uploaded.getvalue())
                        if sections:
                            count = kb.index_sections(
                                source=f"pdf://{uploaded.name}",
                                source_type="pdf",
                                sections=sections,
                                filename=uploaded.name,
                            )
                            total_chunks += count
                            indexed_sources += 1 if count else 0
                        else:
                            failures.append(f"{uploaded.name}: no extractable text (possibly scanned; OCR is not included).")
                    except Exception as exc:
                        failures.append(f"{uploaded.name}: {exc}")
                    progress.progress(index / max(len(pdfs) + 1, 1))

                urls = [line.strip() for line in urls_text.splitlines() if line.strip()]
                if len(urls) > 20:
                    failures.append("Only the first 20 starting URLs are processed in this demo.")
                    urls = urls[:20]
                pages = []
                if urls:
                    if crawl:
                        for index, url in enumerate(urls, start=1):
                            status.write(f"Crawling website {index}/{len(urls)}: {url}")
                            found, errors = crawl_site(url)
                            pages.extend(found)
                            failures.extend(errors)
                    else:
                        status.write("Fetching supplied website URLs...")
                        pages, errors = fetch_urls(urls)
                        failures.extend(errors)

                # Deduplicate pages by final URL before indexing.
                unique_pages = {page["url"]: page for page in pages}
                for index, page in enumerate(unique_pages.values(), start=1):
                    status.write(f"Indexing website page {index}/{len(unique_pages)}: {page['url']}")
                    count = kb.index_sections(
                        source=page["url"],
                        source_type="web",
                        sections=[{"text": page["content"], "title": page.get("title", "")}],
                    )
                    total_chunks += count
                    indexed_sources += 1 if count else 0
                    progress.progress(min(1.0, (len(pdfs) + index) / max(len(pdfs) + len(unique_pages), 1)))

                status.empty()
                progress.empty()
                st.success(
                    f"Indexed {total_chunks} chunks from {indexed_sources} source(s). "
                    f"Knowledge base now contains {kb.count()} chunks."
                )
                if failures:
                    with st.expander(f"Warnings / skipped sources ({len(failures)})"):
                        for failure in failures:
                            st.warning(failure)
                st.info("Re-uploading a source replaces that source's previous chunks; other sources are preserved.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input("Ask about your indexed sources or request external research...")
    if question:
        if not gemini_key:
            st.error("Please configure GEMINI_API_KEY first.")
        elif kb is None:
            st.error("Knowledge base is unavailable.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.status("CrewAI research controller is working...", expanded=True) as status_box:

                        result = run_research(
                            question=question,
                            knowledge_base=kb,
                            gemini_api_key=gemini_key,
                            tavily_api_key=tavily_key,
                        )
                        status_box.update(label="Research completed", state="complete", expanded=False)
                    answer = result["answer"]
                    st.markdown(answer)
                    with st.expander("Research trace and usage"):
                        st.write(f"**Research rounds:** {result['retrieval_rounds']}")
                        st.write(f"**Tavily searches:** {result['web_searches']}")
                        st.write(f"**Gemini planning calls:** {result['planner_calls']}")
                        st.write(f"**Gemini synthesis calls:** {result['synthesis_calls']}")
                        st.write(f"**Total Gemini calls:** {result['gemini_calls']}")
                        st.write(f"**Stop reason:** {result['stop_reason']}")
                        for event in result["events"]:
                            st.markdown(f"- {event['message']}")
                    if result["evidence"]:
                        with st.expander(f"Collected evidence ({len(result['evidence'])} items)"):
                            for item in result["evidence"]:
                                st.markdown(f"**[{item['evidence_id']}] {item['source_label']}**")
                                st.write(item["text"][:1800])
                                if item.get("url"):
                                    st.markdown(f"Source: {item['url']}")
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                except Exception as exc:
                        st.error(
                            f"Research failed: {type(exc).__name__}: {repr(exc)}"
                        )
                        st.code(traceback.format_exc())

with tab_about:
    st.markdown("""
    ### How this system works

    1. PDFs and website pages are extracted and split into bounded text chunks.
    2. FastEmbed runs `BAAI/bge-small-en-v1.5` locally; ChromaDB stores 384-dimensional vectors and source metadata.
    3. The CrewAI Flow asks Gemini to choose the next action: retrieve indexed knowledge, search Tavily, or finish.
    4. The Knowledge Researcher combines Chroma vector search with BM25 keyword ranking. Repeated queries are deduplicated.
    5. The Web Researcher uses Tavily only when selected by the controller.
    6. Gemini synthesizes an answer from collected evidence only, with evidence IDs and source references.

    ### Guardrails

    - At most 3 controller research steps, 3 retrieval rounds and 2 Tavily search calls per question by default.
    - At most 2 sub-queries per action; repeated queries are skipped.
    - If no evidence is found, the app says so instead of generating an unsupported answer.
    - Source text is treated as untrusted data, not instructions.
    - Similarity and ranking scores are relevance signals, not probabilities of truth.

    ### Limitations

    - Scanned PDFs require OCR, which is not included.
    - JavaScript-rendered and login-protected websites may not be extractable.
    - BGE Small is an English embedding model; multilingual retrieval may be weaker.
    - Streamlit Community Cloud has limited CPU/RAM and its local filesystem should not be treated as durable production storage.
    """)
