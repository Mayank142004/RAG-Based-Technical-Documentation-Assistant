"""
FastAPI route handlers for the Adaptive RAG API.

Endpoints:
  POST /query       — Submit a question
  POST /ingest      — Ingest documents (file upload or URLs)
  GET  /documents   — List indexed documents
  POST /feedback    — Submit feedback on an answer
  GET  /health      — Health check
"""

import uuid
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.api.models import (
    QueryRequest,
    QueryResponse,
    SourceInfo,
    IngestURLRequest,
    IngestResponse,
    DocumentsResponse,
    DocumentInfo,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
)
from app.graph.workflow import run_query
from app.ingestion.pipeline import ingest_uploaded_file, ingest_urls
from app.vectorstore.chroma_store import list_indexed_documents, get_collection_stats

router = APIRouter()

# In-memory feedback store (for demo purposes)
_feedback_store: List[dict] = []


# ─────────────────────────────────────────────────────────────────────
# POST /query
# ─────────────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    """Submit a question to the RAG pipeline.

    Returns an answer with source citations, pipeline trace, and grounding status.
    """
    try:
        result = run_query(
            question=request.question,
            session_id=request.session_id or "default",
        )

        return QueryResponse(
            answer=result.get("generation", "No answer generated."),
            sources=[
                SourceInfo(**s) for s in result.get("sources", [])
            ],
            query_type=result.get("query_type", ""),
            rewritten_question=result.get("rewritten_question", ""),
            is_grounded=result.get("is_grounded", True),
            pipeline_trace=result.get("pipeline_trace", []),
            session_id=request.session_id or "default",
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────
# POST /ingest — File Upload
# ─────────────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse)
def ingest_files_endpoint(files: List[UploadFile] = File(...)):
    """Ingest uploaded files into the vector store.

    Accepts .md, .txt, .html files.
    """
    total_docs = 0
    total_chunks = 0
    filenames = []

    for file in files:
        try:
            content = file.file.read()
            result = ingest_uploaded_file(content, file.filename)
            total_docs += result["documents_loaded"]
            total_chunks += result["chunks_created"]
            filenames.append(file.filename)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Failed to ingest {file.filename}: {str(e)}",
            )

    return IngestResponse(
        message=f"Successfully ingested {len(filenames)} file(s)",
        source=", ".join(filenames),
        documents_loaded=total_docs,
        chunks_created=total_chunks,
        chunks_stored=total_chunks,
    )


# ─────────────────────────────────────────────────────────────────────
# POST /ingest/urls — URL Ingestion
# ─────────────────────────────────────────────────────────────────────

@router.post("/ingest/urls", response_model=IngestResponse)
def ingest_urls_endpoint(request: IngestURLRequest):
    """Ingest documents from URLs into the vector store."""
    try:
        result = ingest_urls(request.urls)
        return IngestResponse(
            message=f"Successfully ingested {len(request.urls)} URL(s)",
            source="urls",
            documents_loaded=result["documents_loaded"],
            chunks_created=result["chunks_created"],
            chunks_stored=result["chunks_stored"],
            urls=request.urls,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest URLs: {str(e)}",
        )


# ─────────────────────────────────────────────────────────────────────
# GET /documents
# ─────────────────────────────────────────────────────────────────────

@router.get("/documents", response_model=DocumentsResponse)
def documents_endpoint():
    """List all indexed documents in the vector store."""
    try:
        docs = list_indexed_documents()
        stats = get_collection_stats()

        return DocumentsResponse(
            documents=[DocumentInfo(**d) for d in docs],
            total_chunks=stats["total_chunks"],
            collection_name=stats["collection_name"],
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list documents: {str(e)}",
        )


# ─────────────────────────────────────────────────────────────────────
# POST /feedback
# ─────────────────────────────────────────────────────────────────────

@router.post("/feedback", response_model=FeedbackResponse)
def feedback_endpoint(request: FeedbackRequest):
    """Submit feedback on an answer (thumbs up/down + optional comment)."""
    feedback_id = str(uuid.uuid4())[:8]

    feedback_entry = {
        "feedback_id": feedback_id,
        "session_id": request.session_id,
        "question": request.question,
        "rating": request.rating,
        "comment": request.comment,
    }
    _feedback_store.append(feedback_entry)

    return FeedbackResponse(
        message=f"Feedback recorded: {request.rating}",
        feedback_id=feedback_id,
    )


# ─────────────────────────────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
def health_endpoint():
    """Health check endpoint."""
    try:
        stats = get_collection_stats()
        return HealthResponse(status="healthy", collection_stats=stats)
    except Exception as e:
        return HealthResponse(
            status="degraded",
            collection_stats={"error": str(e)},
        )
