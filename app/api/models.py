"""
Pydantic models for FastAPI request/response validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────
# Query
# ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""
    question: str = Field(..., description="The user's question", min_length=1)
    session_id: Optional[str] = Field(
        default="default",
        description="Session ID for conversation memory. "
        "Omit or use 'default' for a single-session experience.",
    )


class SourceInfo(BaseModel):
    """A source document referenced in the answer."""
    source: str
    chunk_index: Optional[int] = None
    preview: Optional[str] = None
    type: Optional[str] = None


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""
    answer: str
    sources: List[SourceInfo] = []
    query_type: str = ""
    rewritten_question: str = ""
    is_grounded: bool = True
    pipeline_trace: List[str] = []
    session_id: str = "default"


# ─────────────────────────────────────────────────────────────────────
# Document Ingestion
# ─────────────────────────────────────────────────────────────────────

class IngestURLRequest(BaseModel):
    """Request body for URL-based ingestion."""
    urls: List[str] = Field(..., description="List of URLs to ingest", min_length=1)


class IngestResponse(BaseModel):
    """Response body for the /ingest endpoint."""
    message: str
    source: str
    documents_loaded: int
    chunks_created: int
    chunks_stored: int
    urls: Optional[List[str]] = None


# ─────────────────────────────────────────────────────────────────────
# Documents
# ─────────────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    """Info about an indexed document."""
    source: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    """Response body for the /documents endpoint."""
    documents: List[DocumentInfo]
    total_chunks: int
    collection_name: str


# ─────────────────────────────────────────────────────────────────────
# Feedback
# ─────────────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    """Request body for the /feedback endpoint."""
    session_id: str = Field(default="default", description="Session this feedback belongs to")
    question: str = Field(..., description="The question that was asked")
    rating: str = Field(..., description="Thumbs up or down", pattern="^(up|down)$")
    comment: Optional[str] = Field(default=None, description="Optional comment")


class FeedbackResponse(BaseModel):
    """Response body for the /feedback endpoint."""
    message: str
    feedback_id: str


# ─────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""
    status: str
    collection_stats: dict
