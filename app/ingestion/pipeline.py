from typing import List

from app.ingestion.loader import load_file, load_directory, load_urls, load_from_bytes
from app.ingestion.chunker import chunk_documents
from app.vectorstore.chroma_store import add_documents


def ingest_file(file_path: str) -> dict:
    print(f"Loading file: {file_path}")
    docs = load_file(file_path)
    print(f"  Loaded {len(docs)} document(s)")

    chunks = chunk_documents(docs)
    print(f"  Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  Stored {added} chunk(s)")

    return {
        "source": file_path,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }


def ingest_directory(directory_path: str) -> dict:
    print(f"Loading directory: {directory_path}")
    docs = load_directory(directory_path)
    print(f"  Loaded {len(docs)} document(s) total")

    if not docs:
        return {
            "source": directory_path,
            "documents_loaded": 0,
            "chunks_created": 0,
            "chunks_stored": 0,
        }

    chunks = chunk_documents(docs)
    print(f"  Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  Stored {added} chunk(s)")

    return {
        "source": directory_path,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }


def ingest_urls(urls: List[str]) -> dict:
    print(f"Loading {len(urls)} URL(s)")
    docs = load_urls(urls)
    print(f"  Loaded {len(docs)} document(s)")

    chunks = chunk_documents(docs)
    print(f"  Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  Stored {added} chunk(s)")

    return {
        "source": "urls",
        "urls": urls,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }


def ingest_uploaded_file(content: bytes, filename: str) -> dict:
    print(f"Processing upload: {filename}")
    docs = load_from_bytes(content, filename)
    print(f"  Loaded {len(docs)} document(s)")

    chunks = chunk_documents(docs)
    print(f"  Created {len(chunks)} chunk(s)")

    added = add_documents(chunks)
    print(f"  Stored {added} chunk(s)")

    return {
        "source": filename,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "chunks_stored": added,
    }
