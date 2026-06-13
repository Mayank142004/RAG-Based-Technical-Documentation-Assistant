"""
Document ingestion pipeline — orchestrates load → chunk → embed → store.
"""

from typing import List, Optional

from app.ingestion.loader import load_file, load_directory, load_urls, load_from_bytes
from app.ingestion.chunker import chunk_documents
from app.vectorstore.chroma_store import add_documents


def ingest_file(file_path: str) -> dict:
    """Ingest a single file into the vector store.

    Returns a summary dict with ingestion stats.
    """
    print(f"[FILE] Loading file: {file_path}")
    docs = load_file(file_path)
    print(f"  -> Loaded {len(docs)} document(s)")

    chunks = chunk_documents(docs)
    print(f"  -> Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  [OK] Stored {added} chunk(s) in vector store")

    return {
        "source": file_path,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }


def ingest_directory(directory_path: str) -> dict:
    """Ingest all supported files from a directory.

    Returns a summary dict with aggregated ingestion stats.
    """
    print(f"[DIR] Loading directory: {directory_path}")
    docs = load_directory(directory_path)
    print(f"  -> Loaded {len(docs)} document(s) total")

    if not docs:
        return {
            "source": directory_path,
            "documents_loaded": 0,
            "chunks_created": 0,
            "chunks_stored": 0,
        }

    chunks = chunk_documents(docs)
    print(f"  -> Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  [OK] Stored {added} chunk(s) in vector store")

    return {
        "source": directory_path,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }


def ingest_urls(urls: List[str]) -> dict:
    """Ingest documents from a list of URLs.

    Returns a summary dict with ingestion stats.
    """
    print(f"[URL] Loading {len(urls)} URL(s)")
    docs = load_urls(urls)
    print(f"  -> Loaded {len(docs)} document(s)")

    chunks = chunk_documents(docs)
    print(f"  -> Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  [OK] Stored {added} chunk(s) in vector store")

    return {
        "source": "urls",
        "urls": urls,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }


def ingest_uploaded_file(content: bytes, filename: str) -> dict:
    """Ingest a file from uploaded bytes (for FastAPI/Streamlit uploads).

    Returns a summary dict with ingestion stats.
    """
    print(f"[UPLOAD] Processing upload: {filename}")
    docs = load_from_bytes(content, filename)
    print(f"  -> Loaded {len(docs)} document(s)")

    chunks = chunk_documents(docs)
    print(f"  -> Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  [OK] Stored {added} chunk(s) in vector store")

    return {
        "source": filename,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }
