from typing import List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: Optional[str] = Field(default="default")


class SourceInfo(BaseModel):
    source: str
    chunk_index: Optional[int] = None
    preview: Optional[str] = None
    type: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceInfo] = []
    query_type: str = ""
    rewritten_question: str = ""
    is_grounded: bool = True
    pipeline_trace: List[str] = []
    session_id: str = "default"


class IngestURLRequest(BaseModel):
    urls: List[str] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    message: str
    source: str
    documents_loaded: int
    chunks_created: int
    chunks_stored: int
    urls: Optional[List[str]] = None


class DocumentInfo(BaseModel):
    source: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    documents: List[DocumentInfo]
    total_chunks: int
    collection_name: str


class FeedbackRequest(BaseModel):
    session_id: str = Field(default="default")
    question: str = Field(...)
    rating: str = Field(..., pattern="^(up|down)$")
    comment: Optional[str] = Field(default=None)


class FeedbackResponse(BaseModel):
    message: str
    feedback_id: str


class HealthResponse(BaseModel):
    status: str
    collection_stats: dict
