# 🧠 Adaptive RAG System

A self-corrective Retrieval-Augmented Generation (RAG) pipeline built with **LangGraph**, **FastAPI**, **ChromaDB**, and **Streamlit**. This system implements Corrective RAG (CRAG) and Self-RAG patterns with query analysis, document grading, hallucination checking, web search fallback, and conversation memory.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LangGraph StateGraph                        │
│                                                                     │
│  ┌──────────────┐   ┌───────────┐   ┌──────────────────┐           │
│  │ Query        │──▸│ Retrieval │──▸│ Document Grading │           │
│  │ Analysis     │   │ (ChromaDB)│   │ (LLM grading)    │           │
│  └──────────────┘   └───────────┘   └────────┬─────────┘           │
│                                              │                      │
│                          ┌───────────────────┼───────────────┐      │
│                          ▼                   ▼               ▼      │
│                   ┌─────────────┐   ┌──────────────┐  ┌──────────┐ │
│                   │ Query       │   │ Generation   │  │ Web      │ │
│                   │ Rewrite     │──▸│ (LLM)       │◂─│ Search   │ │
│                   │ (retry loop)│   └──────┬───────┘  │ Fallback │ │
│                   └─────────────┘          │          └──────────┘ │
│                                   ┌────────▼────────┐              │
│                                   │ Hallucination   │              │
│                                   │ Check (Self-RAG)│              │
│                                   └────────┬────────┘              │
│                                            ▼                       │
│                                   ┌────────────────┐               │
│                                   │ Return Answer  │               │
│                                   │ + Sources      │               │
│                                   └────────────────┘               │
└─────────────────────────────────────────────────────────────────────┘
```

### Pipeline Nodes

| Node | Purpose |
|------|---------|
| **Query Analysis** | Rewrites user query for better retrieval, classifies query type (conceptual / how-to / troubleshooting / api-reference) |
| **Retrieval** | Searches ChromaDB for top-k relevant document chunks |
| **Document Grading** | LLM grades each chunk as relevant/irrelevant; filters out noise |
| **Generation** | Produces answer grounded in relevant context with source citations |
| **Hallucination Check** | Verifies every claim in the answer is supported by context (Self-RAG) |
| **Web Search Fallback** | Uses Tavily to search the web when local corpus has no relevant results |

### Conditional Edges

| Decision Point | Routes |
|---------------|--------|
| After Document Grading | Relevant docs → Generation · No relevant docs + retries left → Query Rewrite → Re-retrieve · Retries exhausted → Web Search |
| After Hallucination Check | Grounded → Return answer · Not grounded + retries left → Re-generate · Retries exhausted → Return with warning |

---

## 🛠️ Setup Instructions

### Prerequisites

- Python 3.10+
- [Google Gemini API key](https://aistudio.google.com/apikey) (free tier available)
- [Tavily API key](https://tavily.com) (optional, for web search fallback — 1000 free searches/month)

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd langchain_rag

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
# Copy the template
copy .env.example .env  # Windows
# cp .env.example .env  # Linux/Mac

# Edit .env and add your API keys
# GOOGLE_API_KEY=your-key-here
# TAVILY_API_KEY=your-key-here  (optional)
```

### 3. Ingest Sample Documents

The project includes a sample corpus in the `docs/` directory covering LangChain, LangGraph, and RAG patterns.

```bash
python -c "from app.ingestion.pipeline import ingest_directory; ingest_directory('docs/')"
```

### 4. Run the Application

**Start the FastAPI backend:**
```bash
python run_api.py
```
API will be available at `http://localhost:8000` with interactive docs at `http://localhost:8000/docs`.

**Start the Streamlit frontend** (in a separate terminal):
```bash
streamlit run ui/streamlit_app.py
```
UI will be available at `http://localhost:8501`.

---

## 📡 API Reference

### POST /query — Submit a Question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangGraph?", "session_id": "my-session"}'
```

**Response:**
```json
{
  "answer": "LangGraph is a library for building stateful, multi-actor applications with LLMs...",
  "sources": [
    {"source": "langgraph_guide.md", "chunk_index": 0, "preview": "..."}
  ],
  "query_type": "conceptual",
  "rewritten_question": "What is LangGraph and how does it work?",
  "is_grounded": true,
  "pipeline_trace": [
    "📝 Query Analysis: ...",
    "🔍 Retrieval: Found 5 chunks...",
    "📊 Document Grading: 3/5 chunks relevant",
    "💡 Generation: Answer produced from local sources",
    "🔬 Hallucination Check: ✅ Grounded"
  ],
  "session_id": "my-session"
}
```

### POST /ingest — Upload Files

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@my_document.md"
```

### POST /ingest/urls — Ingest from URLs

```bash
curl -X POST http://localhost:8000/ingest/urls \
  -H "Content-Type: application/json" \
  -d '{"urls": ["https://example.com/docs/page1"]}'
```

### GET /documents — List Indexed Documents

```bash
curl http://localhost:8000/documents
```

### POST /feedback — Submit Feedback

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "rating": "up", "comment": "Great answer!"}'
```

---

## 🏗️ Design Decisions & Tradeoffs

### Chunking Strategy

**Choice**: `RecursiveCharacterTextSplitter` with 1000 char chunks and 200 char overlap.

**Rationale**: Technical documentation has natural paragraph boundaries. 1000 characters typically captures a complete concept or code example. The 200-character overlap (20%) prevents important context from being split across chunk boundaries. The recursive splitter tries paragraph breaks first, then sentences, then words — respecting document structure.

**Tradeoff**: Larger chunks capture more context but reduce retrieval precision. Smaller chunks are more precise but may lack context for generation.

### Embedding Model

**Choice**: Google `text-embedding-004` via `langchain-google-genai`.

**Rationale**: Free tier, high-quality embeddings (768 dimensions), and direct integration with the Gemini ecosystem. Avoids the need for a separate embedding service.

**Alternative**: `sentence-transformers/all-MiniLM-L6-v2` for fully local, offline embeddings (384 dimensions).

### LLM Provider

**Choice**: Google Gemini (`gemini-2.0-flash`).

**Rationale**: Generous free tier, fast inference, good quality for RAG tasks. The flash model provides a good balance of speed and capability for document grading and generation.

### Vector Store

**Choice**: ChromaDB (local, persistent).

**Rationale**: Zero-setup, runs locally, persists to disk. Perfect for a take-home project without cloud dependencies. For production, would migrate to a managed service.

### Conversation Memory

**Choice**: In-memory session store (Python dict).

**Rationale**: Simple, zero-dependency, sufficient for demo purposes. History is trimmed to the last 10 messages to prevent context window overflow.

**Tradeoff**: No persistence across server restarts. For production, would use Redis or a database.

### Hallucination Check

**Choice**: Post-generation verification using a separate LLM call.

**Rationale**: Self-RAG pattern — checks if every factual claim is supported by the context. Retry limit of 2 prevents infinite loops while giving the model a chance to self-correct.

### Web Search Fallback

**Choice**: Tavily API as the last resort when local retrieval fails.

**Rationale**: Tavily provides AI-optimised search results with content extraction built in. Only triggered after document grading fails AND query rewriting retries are exhausted — ensuring local knowledge base is preferred.

---

## 📁 Project Structure

```
langchain_rag/
├── app/
│   ├── config.py                 # Environment variables & settings
│   ├── state.py                  # LangGraph state schema (TypedDict)
│   ├── graph/
│   │   ├── nodes.py              # All 6 pipeline node functions
│   │   ├── edges.py              # Conditional routing logic
│   │   └── workflow.py           # StateGraph assembly & compilation
│   ├── ingestion/
│   │   ├── loader.py             # Document loaders (MD, TXT, HTML, URL)
│   │   ├── chunker.py            # Text splitting strategy
│   │   └── pipeline.py           # Orchestrates load → chunk → embed → store
│   ├── vectorstore/
│   │   └── chroma_store.py       # ChromaDB wrapper
│   ├── memory/
│   │   └── conversation.py       # Session-based chat history
│   ├── api/
│   │   ├── main.py               # FastAPI application
│   │   ├── routes.py             # API endpoint handlers
│   │   └── models.py             # Pydantic request/response schemas
│   └── prompts/
│       └── templates.py          # All LLM prompt templates
├── ui/
│   └── streamlit_app.py          # Streamlit chat interface
├── docs/                         # Sample document corpus
│   ├── langchain_overview.md
│   ├── langgraph_guide.md
│   └── rag_patterns.md
├── requirements.txt
├── run_api.py                    # FastAPI entry point
├── .env.example                  # API key template
├── .gitignore
└── README.md
```

---

## 🚀 What I Would Improve With More Time

1. **Streaming responses**: Stream LLM tokens to the Streamlit UI for better UX
2. **Persistent memory**: Use Redis or SQLite for conversation history
3. **Advanced chunking**: Semantic chunking based on topic boundaries
4. **Hybrid retrieval**: Combine dense (embedding) and sparse (BM25) search
5. **Evaluation suite**: Automated RAG evaluation using Ragas metrics
6. **Caching**: Cache embeddings and LLM responses for repeated queries
7. **Multi-user auth**: Session isolation with proper authentication
8. **Deployment**: Docker compose with nginx reverse proxy
9. **Metadata filtering**: Filter retrieval by source document, date, or category
10. **Graph visualisation**: Render the LangGraph workflow diagram in the UI

---

## 📝 Assumptions

- Users have access to Google Gemini API (free tier is sufficient)
- Documents are in English and are technical in nature
- The system is designed for single-user or demo usage (no auth)
- ChromaDB runs locally — no cloud vector store setup needed
- Web search fallback is optional (degrades gracefully without Tavily key)
