"""
Document chunking strategy.

Uses RecursiveCharacterTextSplitter with settings tuned for technical documentation:
- Chunk size: 1000 chars — large enough to capture a complete concept/paragraph
- Overlap: 200 chars — prevents context loss at chunk boundaries
- Separators: splits on paragraphs first, then sentences, then words
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create a text splitter configured for technical documentation."""
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks suitable for embedding.

    Each chunk inherits the source metadata from its parent document.
    Additional metadata is added:
    - chunk_index: position of the chunk within its source document
    - total_chunks: total number of chunks from the same source

    Args:
        documents: List of Documents to chunk.

    Returns:
        List of chunked Documents with enriched metadata.
    """
    splitter = get_text_splitter()
    all_chunks: List[Document] = []

    for doc in documents:
        chunks = splitter.split_documents([doc])

        # Enrich metadata with chunk position info
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = len(chunks)

        all_chunks.extend(chunks)

    return all_chunks
