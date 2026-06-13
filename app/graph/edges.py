from app.config import settings
from app.state import GraphState


def route_after_grading(state: GraphState) -> str:
    relevant_docs = state.get("relevant_documents", [])
    retry_count = state.get("retry_count", 0)

    if relevant_docs:
        return "generation"
    if retry_count < settings.MAX_QUERY_RETRIES:
        return "query_rewrite"
    return "web_search_fallback"


def route_after_hallucination(state: GraphState) -> str:
    is_grounded = state.get("is_grounded", True)
    retries = state.get("hallucination_retries", 0)

    if is_grounded:
        return "end"
    if retries < settings.MAX_HALLUCINATION_RETRIES:
        return "generation"
    return "end"
