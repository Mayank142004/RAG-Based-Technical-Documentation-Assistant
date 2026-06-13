"""
Streamlit UI for the Adaptive RAG System.

A polished, dark-themed chat interface with:
- Conversational Q&A with message history
- Document ingestion (file upload + URL)
- Source citations and pipeline trace
- Feedback buttons (thumbs up/down)
- Session management
"""

import uuid
import streamlit as st
import requests
import time

# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Adaptive RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────
# Custom CSS — Premium dark theme
# ─────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Import Google Font ──────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global ──────────────────────────────────────────────── */
    * { font-family: 'Inter', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* ── Header ──────────────────────────────────────────────── */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #8892b0;
        font-size: 0.95rem;
        font-weight: 300;
    }

    /* ── Chat Messages ───────────────────────────────────────── */
    .chat-message {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        animation: fadeIn 0.3s ease-in;
        line-height: 1.6;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .user-message {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15), rgba(118, 75, 162, 0.15));
        border-left: 3px solid #667eea;
        color: #e2e8f0;
    }
    .assistant-message {
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid #4ade80;
        color: #e2e8f0;
    }
    .role-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }
    .user-label { color: #667eea; }
    .assistant-label { color: #4ade80; }

    /* ── Source Cards ─────────────────────────────────────────── */
    .source-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.4rem 0;
        transition: border-color 0.2s ease;
    }
    .source-card:hover {
        border-color: rgba(102, 126, 234, 0.4);
    }
    .source-name {
        color: #667eea;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .source-preview {
        color: #8892b0;
        font-size: 0.8rem;
        margin-top: 0.3rem;
    }

    /* ── Pipeline Trace ──────────────────────────────────────── */
    .trace-step {
        padding: 0.4rem 0.8rem;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 6px;
        margin: 0.2rem 0;
        font-size: 0.82rem;
        color: #a0aec0;
        border-left: 2px solid rgba(102, 126, 234, 0.3);
    }

    /* ── Sidebar ─────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #141425 0%, #1a1a2e 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    .sidebar-section {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .sidebar-title {
        color: #667eea;
        font-weight: 600;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.6rem;
    }

    /* ── Stats Badge ─────────────────────────────────────────── */
    .stat-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.2));
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        font-size: 0.78rem;
        color: #c4b5fd;
        font-weight: 500;
        margin: 0.2rem;
    }

    /* ── Feedback Buttons ────────────────────────────────────── */
    .feedback-btn {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 8px;
        font-size: 0.85rem;
        cursor: pointer;
        transition: all 0.2s ease;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-right: 0.5rem;
    }

    /* ── Grounding Badge ─────────────────────────────────────── */
    .grounded-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .grounded-yes {
        background: rgba(74, 222, 128, 0.15);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.3);
    }
    .grounded-no {
        background: rgba(251, 146, 60, 0.15);
        color: #fb923c;
        border: 1px solid rgba(251, 146, 60, 0.3);
    }

    /* ── Streamlit overrides ─────────────────────────────────── */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #e2e8f0;
        border-radius: 10px;
    }
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }

    /* ── Empty state ─────────────────────────────────────────── */
    .empty-state {
        text-align: center;
        padding: 3rem 1rem;
        color: #4a5568;
    }
    .empty-state .emoji {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    .empty-state h3 {
        color: #718096;
        font-weight: 500;
    }
    .empty-state p {
        color: #4a5568;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Session State Initialisation
# ─────────────────────────────────────────────────────────────────────

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_available" not in st.session_state:
    st.session_state.api_available = False


# ─────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────

def check_api_health():
    """Check if the FastAPI backend is available."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        st.session_state.api_available = r.status_code == 200
        return r.json() if r.status_code == 200 else None
    except requests.exceptions.ConnectionError:
        st.session_state.api_available = False
        return None


def send_query(question: str, session_id: str) -> dict:
    """Send a question to the RAG API."""
    try:
        r = requests.post(
            f"{API_BASE_URL}/query",
            json={"question": question, "session_id": session_id},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to the API server. Is it running?"}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The query may be too complex."}
    except Exception as e:
        return {"error": str(e)}


def send_feedback(question: str, rating: str, comment: str = None):
    """Submit feedback to the API."""
    try:
        r = requests.post(
            f"{API_BASE_URL}/feedback",
            json={
                "session_id": st.session_state.session_id,
                "question": question,
                "rating": rating,
                "comment": comment,
            },
            timeout=10,
        )
        return r.json()
    except Exception:
        return None


def upload_files(files):
    """Upload files to the ingestion endpoint."""
    try:
        file_tuples = [("files", (f.name, f.read(), "application/octet-stream")) for f in files]
        r = requests.post(f"{API_BASE_URL}/ingest", files=file_tuples, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def ingest_urls(urls: list):
    """Ingest documents from URLs."""
    try:
        r = requests.post(
            f"{API_BASE_URL}/ingest/urls",
            json={"urls": urls},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def get_documents():
    """Get list of indexed documents."""
    try:
        r = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def render_message(role: str, content: str, metadata: dict = None):
    """Render a chat message with optional metadata (sources, trace, grounding)."""
    if role == "user":
        st.markdown(f"""
        <div class="chat-message user-message">
            <div class="role-label user-label">👤 You</div>
            {content}
        </div>
        """, unsafe_allow_html=True)
    else:
        # Grounding badge
        grounding_html = ""
        if metadata and "is_grounded" in metadata:
            if metadata["is_grounded"]:
                grounding_html = '<span class="grounded-badge grounded-yes">✓ Grounded</span>'
            else:
                grounding_html = '<span class="grounded-badge grounded-no">⚠ Unverified</span>'

        st.markdown(f"""
        <div class="chat-message assistant-message">
            <div class="role-label assistant-label">🧠 Assistant {grounding_html}</div>
            {content}
        </div>
        """, unsafe_allow_html=True)

        # Sources
        if metadata and metadata.get("sources"):
            with st.expander("📚 Sources", expanded=False):
                for src in metadata["sources"]:
                    source_name = src.get("source", "Unknown")
                    preview = src.get("preview", "")
                    source_type = src.get("type", "local")
                    type_icon = "🌐" if source_type == "web_search" else "📄"
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-name">{type_icon} {source_name}</div>
                        <div class="source-preview">{preview[:150]}...</div>
                    </div>
                    """, unsafe_allow_html=True)

        # Pipeline Trace
        if metadata and metadata.get("pipeline_trace"):
            with st.expander("🔍 Pipeline Trace", expanded=False):
                for step in metadata["pipeline_trace"]:
                    st.markdown(f'<div class="trace-step">{step}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <span style="font-size: 2.5rem;">🧠</span>
        <h2 style="background: linear-gradient(135deg, #667eea, #764ba2);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   font-size: 1.3rem; margin-top: 0.3rem;">
            Adaptive RAG
        </h2>
    </div>
    """, unsafe_allow_html=True)

    # ── API Status ───────────────────────────────────────────────
    health = check_api_health()
    if health:
        st.markdown(f"""
        <div class="sidebar-section">
            <div class="sidebar-title">⚡ System Status</div>
            <div class="stat-badge">🟢 API Online</div>
            <div class="stat-badge">📦 {health.get('collection_stats', {}).get('total_chunks', 0)} chunks</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="sidebar-section">
            <div class="sidebar-title">⚡ System Status</div>
            <div class="stat-badge">🔴 API Offline</div>
            <p style="color: #8892b0; font-size: 0.8rem; margin-top: 0.5rem;">
                Start the API with: <code>python run_api.py</code>
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Document Ingestion ───────────────────────────────────────
    st.markdown('<div class="sidebar-title">📤 Ingest Documents</div>', unsafe_allow_html=True)

    # File Upload
    uploaded_files = st.file_uploader(
        "Upload files (.md, .txt, .html)",
        type=["md", "txt", "html"],
        accept_multiple_files=True,
        key="file_uploader",
    )
    if uploaded_files and st.button("📤 Upload & Ingest", key="upload_btn", use_container_width=True):
        with st.spinner("Ingesting files..."):
            result = upload_files(uploaded_files)
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.success(
                    f"✅ Ingested {result.get('chunks_stored', 0)} chunks "
                    f"from {result.get('source', 'files')}"
                )

    # URL Ingestion
    url_input = st.text_input("Or enter a URL to ingest:", placeholder="https://example.com/docs")
    if url_input and st.button("🌐 Ingest URL", key="url_btn", use_container_width=True):
        with st.spinner("Fetching and ingesting URL..."):
            result = ingest_urls([url_input.strip()])
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.success(f"✅ Ingested {result.get('chunks_stored', 0)} chunks from URL")

    st.markdown("---")

    # ── Indexed Documents ────────────────────────────────────────
    st.markdown('<div class="sidebar-title">📂 Indexed Documents</div>', unsafe_allow_html=True)
    if st.button("🔄 Refresh", key="refresh_docs", use_container_width=True):
        docs_data = get_documents()
        if docs_data:
            st.session_state.indexed_docs = docs_data

    if "indexed_docs" in st.session_state and st.session_state.indexed_docs:
        docs_data = st.session_state.indexed_docs
        for doc in docs_data.get("documents", []):
            st.markdown(f"""
            <div class="source-card">
                <div class="source-name">📄 {doc['source']}</div>
                <div class="source-preview">{doc['chunk_count']} chunks</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown(f"""
        <div style="text-align:center; margin-top:0.5rem;">
            <span class="stat-badge">Total: {docs_data.get('total_chunks', 0)} chunks</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Session Management ───────────────────────────────────────
    st.markdown('<div class="sidebar-title">💬 Session</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="stat-badge">Session: {st.session_state.session_id}</div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🆕 New", key="new_session", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("🗑️ Clear", key="clear_chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────
# Main Chat Area
# ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>Adaptive RAG System</h1>
    <p>Self-corrective retrieval with document grading, hallucination checking & web search fallback</p>
</div>
""", unsafe_allow_html=True)

# Render chat history
if not st.session_state.messages:
    st.markdown("""
    <div class="empty-state">
        <div class="emoji">💬</div>
        <h3>Start a conversation</h3>
        <p>Ask a question about your ingested documents.<br>
        Upload documents in the sidebar first, or use the sample corpus.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        render_message(msg["role"], msg["content"], msg.get("metadata"))

        # Feedback buttons for assistant messages
        if msg["role"] == "assistant" and not msg.get("feedback_given"):
            col1, col2, col3 = st.columns([1, 1, 8])
            msg_idx = st.session_state.messages.index(msg)
            with col1:
                if st.button("👍", key=f"up_{msg_idx}"):
                    send_feedback(
                        msg.get("question", ""),
                        "up",
                    )
                    msg["feedback_given"] = True
                    st.toast("Thanks for the feedback! 👍")
                    st.rerun()
            with col2:
                if st.button("👎", key=f"down_{msg_idx}"):
                    send_feedback(
                        msg.get("question", ""),
                        "down",
                    )
                    msg["feedback_given"] = True
                    st.toast("Thanks for the feedback! We'll improve. 👎")
                    st.rerun()

# ─────────────────────────────────────────────────────────────────────
# Chat Input
# ─────────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    # Show user message immediately
    render_message("user", prompt)

    # Query the API
    with st.spinner("🧠 Processing through RAG pipeline..."):
        response = send_query(prompt, st.session_state.session_id)

    if "error" in response:
        error_msg = f"❌ {response['error']}"
        st.session_state.messages.append({
            "role": "assistant",
            "content": error_msg,
            "question": prompt,
        })
        render_message("assistant", error_msg)
    else:
        metadata = {
            "sources": response.get("sources", []),
            "pipeline_trace": response.get("pipeline_trace", []),
            "is_grounded": response.get("is_grounded", True),
            "query_type": response.get("query_type", ""),
            "rewritten_question": response.get("rewritten_question", ""),
        }

        st.session_state.messages.append({
            "role": "assistant",
            "content": response.get("answer", "No answer generated."),
            "metadata": metadata,
            "question": prompt,
        })

    st.rerun()
