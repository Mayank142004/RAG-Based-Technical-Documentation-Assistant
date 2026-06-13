"""
LangGraph StateGraph assembly — compiles all nodes and edges into the final workflow.

Graph Structure:
  START → query_analysis → retrieval → document_grading
    → [conditional: route_after_grading]
        → generation (if relevant docs found)
        → query_rewrite → retrieval (retry loop)
        → web_search_fallback → generation (fallback)
    → hallucination_check
    → [conditional: route_after_hallucination]
        → END (if grounded)
        → generation (re-generate if not grounded)
"""

from langgraph.graph import StateGraph, END

from app.state import GraphState
from app.graph.nodes import (
    query_analysis,
    retrieval,
    document_grading,
    generation,
    hallucination_check,
    web_search_fallback,
    query_rewrite,
)
from app.graph.edges import route_after_grading, route_after_hallucination


def build_workflow() -> StateGraph:
    """Build and return the compiled LangGraph workflow."""

    workflow = StateGraph(GraphState)

    # ── Add Nodes ────────────────────────────────────────────────────
    workflow.add_node("query_analysis", query_analysis)
    workflow.add_node("retrieval", retrieval)
    workflow.add_node("document_grading", document_grading)
    workflow.add_node("generation", generation)
    workflow.add_node("hallucination_check", hallucination_check)
    workflow.add_node("web_search_fallback", web_search_fallback)
    workflow.add_node("query_rewrite", query_rewrite)

    # ── Entry Point ──────────────────────────────────────────────────
    workflow.set_entry_point("query_analysis")

    # ── Fixed Edges ──────────────────────────────────────────────────
    workflow.add_edge("query_analysis", "retrieval")
    workflow.add_edge("retrieval", "document_grading")

    # ── Conditional Edge: After Document Grading ─────────────────────
    workflow.add_conditional_edges(
        "document_grading",
        route_after_grading,
        {
            "generation": "generation",
            "query_rewrite": "query_rewrite",
            "web_search_fallback": "web_search_fallback",
        },
    )

    # Query rewrite loops back to retrieval
    workflow.add_edge("query_rewrite", "retrieval")

    # Web search fallback proceeds to generation
    workflow.add_edge("web_search_fallback", "generation")

    # Generation proceeds to hallucination check
    workflow.add_edge("generation", "hallucination_check")

    # ── Conditional Edge: After Hallucination Check ──────────────────
    workflow.add_conditional_edges(
        "hallucination_check",
        route_after_hallucination,
        {
            "end": END,
            "generation": "generation",
        },
    )

    return workflow.compile()


# Module-level compiled graph (singleton)
_compiled_graph = None


def get_graph():
    """Return the compiled graph (lazy singleton)."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_workflow()
    return _compiled_graph


def run_query(question: str, session_id: str = "default") -> dict:
    """Execute a query through the full RAG pipeline.

    Args:
        question: The user's question.
        session_id: Session ID for conversation memory.

    Returns:
        The final GraphState after pipeline execution.
    """
    from app.memory.conversation import add_exchange

    graph = get_graph()

    # Initial state
    initial_state: GraphState = {
        "question": question,
        "session_id": session_id,
        "rewritten_question": "",
        "query_type": "",
        "documents": [],
        "relevant_documents": [],
        "generation": "",
        "sources": [],
        "web_results": [],
        "retry_count": 0,
        "hallucination_retries": 0,
        "is_grounded": False,
        "chat_history": [],
        "pipeline_trace": [],
    }

    # Run the graph
    result = graph.invoke(initial_state)

    # Store in conversation memory
    if result.get("generation"):
        add_exchange(session_id, question, result["generation"])

    return result
