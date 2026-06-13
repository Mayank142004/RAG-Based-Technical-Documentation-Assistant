"""
Document loaders — supports Markdown, text, HTML files and URLs.
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredHTMLLoader,
    WebBaseLoader,
)


# Map file extensions to their loaders
_EXTENSION_LOADERS = {
    ".md": UnstructuredMarkdownLoader,
    ".markdown": UnstructuredMarkdownLoader,
    ".txt": TextLoader,
    ".html": UnstructuredHTMLLoader,
    ".htm": UnstructuredHTMLLoader,
}


def load_file(file_path: str) -> List[Document]:
    """Load a single file and return a list of Documents.

    Supports: .md, .txt, .html, .htm
    Each document's metadata includes the source file path.
    """
    ext = os.path.splitext(file_path)[1].lower()
    loader_cls = _EXTENSION_LOADERS.get(ext)

    if loader_cls is None:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(_EXTENSION_LOADERS.keys())}"
        )

    loader = loader_cls(file_path)
    docs = loader.load()

    # Ensure source metadata is set
    for doc in docs:
        doc.metadata["source"] = os.path.basename(file_path)

    return docs


def load_directory(directory_path: str) -> List[Document]:
    """Load all supported files from a directory (non-recursive).

    Returns a flat list of Documents from all loadable files.
    """
    all_docs: List[Document] = []

    for filename in sorted(os.listdir(directory_path)):
        ext = os.path.splitext(filename)[1].lower()
        if ext in _EXTENSION_LOADERS:
            file_path = os.path.join(directory_path, filename)
            try:
                docs = load_file(file_path)
                all_docs.extend(docs)
                print(f"  [OK] Loaded {filename} ({len(docs)} document(s))")
            except Exception as e:
                print(f"  [ERR] Failed to load {filename}: {e}")

    return all_docs


def load_urls(urls: List[str]) -> List[Document]:
    """Load documents from a list of URLs using web scraping.

    Each document's metadata includes the source URL.
    """
    if not urls:
        return []

    loader = WebBaseLoader(urls)
    docs = loader.load()

    # Ensure source metadata is set
    for doc in docs:
        if "source" not in doc.metadata:
            doc.metadata["source"] = doc.metadata.get("url", "web")

    return docs


def load_from_bytes(content: bytes, filename: str) -> List[Document]:
    """Load a document from raw bytes (for file upload support).

    Writes to a temp file, loads it, then cleans up.
    """
    import tempfile

    ext = os.path.splitext(filename)[1].lower()
    if ext not in _EXTENSION_LOADERS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(_EXTENSION_LOADERS.keys())}"
        )

    # Write bytes to a temp file with the correct extension
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        docs = load_file(tmp_path)
        # Override source with original filename
        for doc in docs:
            doc.metadata["source"] = filename
        return docs
    finally:
        os.unlink(tmp_path)
