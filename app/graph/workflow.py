from langgraph.graph import StateGraph, END

from app.state import GraphState
from app.graph.nodes import (
    query_analysis, retrieval, document_grading,
    generation, hallucination_check,
    web_search_fallback, query_rewrite,
)
from app.graph.edges import route_after_grading, route_after_hallucination


def build_workflow() -> StateGraph:
    workflow = StateGraph(GraphState)

    workflow.add_node("query_analysis", query_analysis)
    workflow.add_node("retrieval", retrieval)
    workflow.add_node("document_grading", document_grading)
    workflow.add_node("generation", generation)
    workflow.add_node("hallucination_check", hallucination_check)
    workflow.add_node("web_search_fallback", web_search_fallback)
    workflow.add_node("query_rewrite", query_rewrite)

    workflow.set_entry_point("query_analysis")

    workflow.add_edge("query_analysis", "retrieval")
    workflow.add_edge("retrieval", "document_grading")

    workflow.add_conditional_edges(
        "document_grading",
        route_after_grading,
        {
            "generation": "generation",
            "query_rewrite": "query_rewrite",
            "web_search_fallback": "web_search_fallback",
        },
    )

    workflow.add_edge("query_rewrite", "retrieval")
    workflow.add_edge("web_search_fallback", "generation")
    workflow.add_edge("generation", "hallucination_check")

    workflow.add_conditional_edges(
        "hallucination_check",
        route_after_hallucination,
        {
            "end": END,
            "generation": "generation",
        },
    )

    return workflow.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_workflow()
    return _compiled_graph


def run_query(question: str, session_id: str = "default") -> dict:
    from app.memory.conversation import add_exchange

    graph = get_graph()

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

    result = graph.invoke(initial_state)

    if result.get("generation"):
        add_exchange(session_id, question, result["generation"])

    return result
