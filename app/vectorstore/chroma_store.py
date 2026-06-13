"""
ChromaDB vector store wrapper — handles embedding storage and similarity search.
"""

import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from app.config import settings


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialise the Google embedding model."""
    return GoogleGenerativeAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        google_api_key=settings.GOOGLE_API_KEY,
    )


def get_vectorstore() -> Chroma:
    """Return (or create) the persistent Chroma vector store."""
    return Chroma(
        collection_name=settings.CHROMA_COLLECTION,
        embedding_function=_get_embeddings(),
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )


def add_documents(documents: List[Document]) -> int:
    """Add documents to the vector store. Returns the number added."""
    if not documents:
        return 0
    store = get_vectorstore()
    store.add_documents(documents)
    return len(documents)


def similarity_search(query: str, k: Optional[int] = None) -> List[Document]:
    """Perform similarity search and return top-k results."""
    k = k or settings.TOP_K
    store = get_vectorstore()
    return store.similarity_search(query, k=k)


def list_indexed_documents() -> List[dict]:
    """List all unique source documents currently in the collection.

    Returns a list of dicts with 'source' and 'chunk_count' keys.
    """
    store = get_vectorstore()

    try:
        # ChromaDB 1.x: use the underlying collection
        collection = store._collection
        result = collection.get(include=["metadatas"])
        metadatas = result.get("metadatas", [])
    except Exception:
        # Fallback: return empty if collection access fails
        return []

    # Aggregate by source
    source_counts: dict[str, int] = {}
    for meta in metadatas:
        if meta:
            source = meta.get("source", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1

    return [
        {"source": source, "chunk_count": count}
        for source, count in sorted(source_counts.items())
    ]


def get_collection_stats() -> dict:
    """Return basic stats about the vector store collection."""
    try:
        store = get_vectorstore()
        collection = store._collection
        total = collection.count()
    except Exception:
        total = 0

    return {
        "collection_name": settings.CHROMA_COLLECTION,
        "total_chunks": total,
        "persist_directory": settings.CHROMA_PERSIST_DIR,
    }


def delete_collection() -> None:
    """Delete the entire collection (useful for re-ingestion)."""
    store = get_vectorstore()
    store.delete_collection()

