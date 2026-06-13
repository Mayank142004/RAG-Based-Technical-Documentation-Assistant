"""
Conditional edge functions for the LangGraph workflow.

These functions inspect the current state and return the name of the
next node to visit, enabling self-corrective routing through the pipeline.
"""

from app.config import settings
from app.state import GraphState


def route_after_grading(state: GraphState) -> str:
    """Decide what to do after document grading.

    Routes:
      - "generation"          → if relevant documents were found
      - "query_rewrite"       → if no relevant docs AND retries remaining
      - "web_search_fallback" → if no relevant docs AND retries exhausted
    """
    relevant_docs = state.get("relevant_documents", [])
    retry_count = state.get("retry_count", 0)

    if relevant_docs:
        return "generation"

    if retry_count < settings.MAX_QUERY_RETRIES:
        return "query_rewrite"

    return "web_search_fallback"


def route_after_hallucination(state: GraphState) -> str:
    """Decide what to do after the hallucination check.

    Routes:
      - "end"        → if the answer is grounded (passes check)
      - "generation" → if not grounded AND retries remaining (re-generate)
      - "end"        → if not grounded AND retries exhausted (return with warning)
    """
    is_grounded = state.get("is_grounded", True)
    hallucination_retries = state.get("hallucination_retries", 0)

    if is_grounded:
        return "end"

    if hallucination_retries < settings.MAX_HALLUCINATION_RETRIES:
        return "generation"

    # Retries exhausted — return best-effort answer
    return "end"
