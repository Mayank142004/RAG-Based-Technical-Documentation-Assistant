"""
Application configuration — loads environment variables and defines constants.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Central configuration for the Adaptive RAG system."""

    # ── LLM ──────────────────────────────────────────────────────────
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.5-flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))

    # ── Embeddings ───────────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")

    # ── Vector Store ─────────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "rag_documents")

    # ── Retrieval ────────────────────────────────────────────────────
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # ── Chunking ─────────────────────────────────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # ── Retry Limits ─────────────────────────────────────────────────
    MAX_QUERY_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))
    MAX_HALLUCINATION_RETRIES: int = int(os.getenv("MAX_HALLUCINATION_RETRIES", "2"))

    # ── Web Search ───────────────────────────────────────────────────
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # ── Conversation Memory ──────────────────────────────────────────
    MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))

    # ── API ──────────────────────────────────────────────────────────
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))


settings = Settings()
