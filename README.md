# Adaptive RAG System

This is a self-corrective RAG (Retrieval-Augmented Generation) pipeline I built using LangGraph, FastAPI, ChromaDB, and Streamlit. The system goes beyond basic retrieve-and-generate by implementing query analysis, document grading, hallucination checking, and web search fallback.

## Architecture

The pipeline is built as a LangGraph StateGraph with the following nodes:

- **Query Analysis** - Rewrites the user's question to improve retrieval and classifies query type
- **Retrieval** - Searches ChromaDB for the top-k relevant chunks
- **Document Grading** - Uses the LLM to filter out irrelevant chunks
- **Generation** - Produces the final answer using only relevant context, with citations
- **Hallucination Check** - Verifies the answer is grounded in the retrieved context
- **Web Search Fallback** - Falls back to Tavily web search when local docs aren't enough

The routing works through conditional edges:
- After grading: if relevant docs found -> generate. If not -> rewrite query and retry. If retries exhausted -> web search
- After hallucination check: if grounded -> return answer. If not -> re-generate (up to max retries)

## Setup

### Prerequisites

- Python 3.10+
- Google Gemini API key (free tier works fine)
- Tavily API key (optional, for web search)

### Installation

```
git clone <your-repo-url>
cd langchain_rag

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and add your API keys:

```
GOOGLE_API_KEY=your-key-here
TAVILY_API_KEY=your-key-here
```

### Running

Start the backend:
```
python run_api.py
```

Start the frontend (separate terminal):
```
streamlit run ui/streamlit_app.py
```

The API runs at `http://localhost:8000` and the UI at `http://localhost:8501`.

## API Endpoints

- `POST /query` - Send a question, get an answer with sources and pipeline trace
- `POST /ingest` - Upload files (.md, .txt, .html) to index
- `POST /ingest/urls` - Ingest content from URLs
- `GET /documents` - List indexed documents
- `POST /feedback` - Submit thumbs up/down feedback
- `GET /health` - Health check

## Project Structure

```
langchain_rag/
├── app/
│   ├── config.py
│   ├── state.py
│   ├── graph/
│   │   ├── nodes.py
│   │   ├── edges.py
│   │   └── workflow.py
│   ├── ingestion/
│   │   ├── loader.py
│   │   ├── chunker.py
│   │   └── pipeline.py
│   ├── vectorstore/
│   │   └── chroma_store.py
│   ├── memory/
│   │   └── conversation.py
│   ├── api/
│   │   ├── main.py
│   │   ├── routes.py
│   │   └── models.py
│   └── prompts/
│       └── templates.py
├── ui/
│   └── streamlit_app.py
├── docs/
├── requirements.txt
├── run_api.py
└── run_ui.py
```

## Design Choices

- **Chunking**: RecursiveCharacterTextSplitter with 1000 char chunks and 200 overlap. Technical docs have natural paragraph boundaries so this captures complete concepts without losing context at boundaries.

- **Embeddings**: Using Google's gemini-embedding-2 model. Free tier, good quality, integrates with the rest of the Gemini stack.

- **LLM**: Gemini 3.5 Flash for all the reasoning tasks (grading, generation, hallucination check). Good balance of speed and quality for RAG.

- **Vector Store**: ChromaDB with local persistence. No cloud setup needed, just works out of the box.

- **Memory**: In-memory session store for conversation history. Keeps the last 10 messages per session. Would use Redis or a database for production.

- **Hallucination Check**: Separate LLM call after generation to verify every claim is backed by context. Based on the Self-RAG approach. Retries up to 2 times if not grounded.

## Future Improvements

- Streaming LLM responses to the UI
- Persistent conversation memory with Redis/SQLite
- Hybrid search combining dense embeddings + BM25
- Proper RAG evaluation metrics
- Docker deployment setup
