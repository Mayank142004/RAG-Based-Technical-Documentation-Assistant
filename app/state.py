"""
LangGraph state schema — defines the data that flows between all nodes.
"""

from typing import List, Optional, TypedDict
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


class GraphState(TypedDict):
    """State object passed through the LangGraph workflow.

    Each key represents a piece of data produced or consumed by a node.
    LangGraph merges returned dicts into this state between node calls.
    """

    # ── User Input ───────────────────────────────────────────────────
    question: str                           # Original user question
    session_id: str                         # Session identifier for memory

    # ── Query Analysis Output ────────────────────────────────────────
    rewritten_question: str                 # Query after rewrite/expansion
    query_type: str                         # conceptual | how-to | troubleshooting | api-reference

    # ── Retrieval Output ─────────────────────────────────────────────
    documents: List[Document]               # Raw retrieved chunks from vector store

    # ── Grading Output ───────────────────────────────────────────────
    relevant_documents: List[Document]      # Chunks that passed relevance grading

    # ── Generation Output ────────────────────────────────────────────
    generation: str                         # LLM-generated answer
    sources: List[dict]                     # Source metadata for citations

    # ── Web Search Output ────────────────────────────────────────────
    web_results: List[Document]             # Results from web search fallback

    # ── Control Flow ─────────────────────────────────────────────────
    retry_count: int                        # Tracks query rewrite retries
    hallucination_retries: int              # Tracks hallucination check retries
    is_grounded: bool                       # Whether the answer passed hallucination check

    # ── Conversation Memory ──────────────────────────────────────────
    chat_history: List[BaseMessage]         # Prior conversation messages

    # ── Pipeline Trace ───────────────────────────────────────────────
    pipeline_trace: List[str]               # Ordered list of nodes visited (for UI display)
