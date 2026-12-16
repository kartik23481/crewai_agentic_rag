# Agentic RAG Research Assistant

A compact Streamlit demonstration of adaptive Agentic RAG using CrewAI Flow, Gemini, BGE embeddings, ChromaDB and Tavily.

## Architecture

- **CrewAI Flow:** holds research state and executes a bounded agentic loop.
- **Gemini:** chooses the next action (document retrieval, web search or finish) and synthesizes the final evidence-grounded answer.
- **Knowledge Researcher:** a lightweight Python specialist that searches ChromaDB using BGE vectors plus BM25 keyword ranking. It is intentionally not a separate LLM agent, avoiding an extra Gemini call just to invoke a database tool.
- **Web Researcher:** a lightweight Tavily specialist, called only when Gemini selects web research.
- **FastEmbed + BAAI/bge-small-en-v1.5:** creates document and query vectors locally on CPU. No Gemini embedding calls.
- **ChromaDB:** stores chunks, vectors and source metadata.

The controller follows `plan -> act -> inspect evidence -> re-plan -> stop`. The loop is bounded by configurable limits and repeated queries are skipped.

## Requirements

- Python 3.11 or 3.12 recommended.
- Gemini API key.
- Tavily API key for live web search (optional if you only want document RAG).
- Internet access on first run to install packages and download the BGE ONNX model.

## Local setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`, then run:

```powershell
streamlit run app.py
```

On macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Streamlit Community Cloud deployment

1. Push this project to a GitHub repository.
2. Create a Streamlit Community Cloud app and select `app.py` as the entry point.
3. Choose Python 3.11 or 3.12 in Advanced settings.
4. Add the following to the app's Secrets configuration (replace the placeholders):

```toml
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_CHAT_MODEL = "gemini-3.8-flash"
TAVILY_API_KEY = "your-tavily-api-key"
CHROMA_PATH = "./chroma_db"
CHROMA_COLLECTION = "agentic_rag_bge_v1"
```

5. Deploy. The BGE model downloads on first use and is cached in the running app process.

Do not commit `.env` or `.streamlit/secrets.toml`.

## Research limits and Gemini usage

Defaults per user question:

- Maximum 3 Gemini planning calls (one per research step).
- One final Gemini synthesis call when evidence exists.
- Maximum 3 retrieval rounds.
- Maximum 2 Tavily searches.
- Maximum 2 sub-queries per selected action.

These are upper bounds, not required calls. A simple question may finish after one retrieval. Vector search, BM25, embeddings, deduplication and Tavily calls do not use Gemini chat tokens. Adjust limits through environment variables or Streamlit secrets.

## Accuracy design

- Hybrid retrieval combines semantic vector ranking with BM25 keyword ranking using reciprocal-rank fusion.
- PDF chunks retain page numbers; website chunks retain source URLs.
- Re-indexing a source replaces only that source's chunks; it does not delete the entire collection.
- The controller decides dynamically whether more retrieval or web research is useful.
- Final synthesis is constrained to collected evidence and uses evidence IDs such as `[D1]` and `[W1]`.
- If no evidence is collected, the app refuses to guess.

No RAG system can guarantee correctness. Similarity scores are not calibrated probabilities. Validate retrieval quality against questions from your own documents before presenting it as high accuracy.

## Important storage and hosting limitations

- ChromaDB uses local persistence for this demonstration. Streamlit Community Cloud's filesystem should not be treated as durable storage across all restarts/redeployments. Re-upload/re-index sources if the local database is lost.
- FastEmbed/BGE uses CPU and RAM. The model is small (~67 MB model artifact in the FastEmbed registry), but first-run download and inference still consume deployment resources.
- BGE Small is English-focused. For multilingual PDFs, choose a multilingual embedding model and rebuild the collection.
- Scanned PDFs need OCR; JavaScript-heavy and authenticated websites may not be extractable. PDF uploads are limited to 20 MB and 500 pages per file in this demo.
- The basic crawler limits pages, request duration and response size. It is a demonstration crawler, not a hardened enterprise crawler.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests cover chunking, query deduplication, bounded routing helpers, and source ID stability without calling external APIs. A full live integration test requires valid Gemini and Tavily keys.
