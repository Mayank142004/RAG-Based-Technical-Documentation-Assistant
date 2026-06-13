import sys
import os

if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from typing import Any, Dict

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings
from app.state import GraphState
from app.prompts.templates import (
    QUERY_REWRITE_PROMPT,
    DOCUMENT_GRADING_PROMPT,
    GENERATION_PROMPT,
    HALLUCINATION_CHECK_PROMPT,
    WEB_GENERATION_PROMPT,
)
from app.vectorstore.chroma_store import similarity_search
from app.memory.conversation import format_history_for_prompt


def _extract_text(response: Any) -> str:
    content = response.content
    if isinstance(content, list):
        return " ".join(
            c.get("text", "") if isinstance(c, dict) else str(c)
            for c in content
        ).strip()
    return str(content).strip()


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.LLM_MODEL,
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=settings.LLM_TEMPERATURE,
    )


def query_analysis(state: GraphState) -> Dict[str, Any]:
    question = state["question"]
    session_id = state.get("session_id", "")
    chat_history = format_history_for_prompt(session_id)

    llm = _get_llm()
    prompt = QUERY_REWRITE_PROMPT.format(
        question=question,
        chat_history=chat_history,
    )

    response = llm.invoke(prompt)
    content = _extract_text(response)

    rewritten = question
    query_type = "conceptual"

    for line in content.split("\n"):
        line = line.strip()
        if line.upper().startswith("REWRITTEN:"):
            rewritten = line.split(":", 1)[1].strip()
        elif line.upper().startswith("TYPE:"):
            query_type = line.split(":", 1)[1].strip().lower()

    trace = state.get("pipeline_trace", [])
    trace = list(trace) + [f"Query Analysis: '{question}' -> '{rewritten}' (type: {query_type})"]

    return {
        "rewritten_question": rewritten,
        "query_type": query_type,
        "pipeline_trace": trace,
    }


def retrieval(state: GraphState) -> Dict[str, Any]:
    query = state.get("rewritten_question", state["question"])
    documents = similarity_search(query, k=settings.TOP_K)

    trace = list(state.get("pipeline_trace", []))
    trace.append(f"Retrieval: Found {len(documents)} chunks for '{query}'")

    return {
        "documents": documents,
        "pipeline_trace": trace,
    }


def document_grading(state: GraphState) -> Dict[str, Any]:
    question = state.get("rewritten_question", state["question"])
    documents = state.get("documents", [])

    llm = _get_llm()
    relevant_docs = []

    for doc in documents:
        prompt = DOCUMENT_GRADING_PROMPT.format(
            question=question,
            document=doc.page_content,
        )
        response = llm.invoke(prompt)
        grade = _extract_text(response).lower()

        if grade == "yes":
            relevant_docs.append(doc)

    trace = list(state.get("pipeline_trace", []))
    trace.append(f"Document Grading: {len(relevant_docs)}/{len(documents)} chunks relevant")

    return {
        "relevant_documents": relevant_docs,
        "pipeline_trace": trace,
    }


def generation(state: GraphState) -> Dict[str, Any]:
    question = state.get("rewritten_question", state["question"])
    session_id = state.get("session_id", "")
    chat_history = format_history_for_prompt(session_id)

    relevant_docs = state.get("relevant_documents", [])
    web_results = state.get("web_results", [])

    llm = _get_llm()

    if relevant_docs:
        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in relevant_docs
        )
        prompt = GENERATION_PROMPT.format(
            context=context,
            chat_history=chat_history,
            question=question,
        )

        sources = []
        seen = set()
        for doc in relevant_docs:
            src = doc.metadata.get("source", "unknown")
            if src not in seen:
                seen.add(src)
                sources.append({
                    "source": src,
                    "chunk_index": doc.metadata.get("chunk_index", 0),
                    "preview": doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200 else doc.page_content,
                })

    elif web_results:
        web_context = "\n\n---\n\n".join(
            f"[URL: {doc.metadata.get('source', 'web')}]\n{doc.page_content}"
            for doc in web_results
        )
        prompt = WEB_GENERATION_PROMPT.format(
            web_results=web_context,
            chat_history=chat_history,
            question=question,
        )
        sources = [
            {
                "source": doc.metadata.get("source", "web"),
                "type": "web_search",
                "preview": doc.page_content[:200] + "..."
                if len(doc.page_content) > 200 else doc.page_content,
            }
            for doc in web_results
        ]
    else:
        prompt = (
            f"The user asked: {question}\n\n"
            "No relevant documents were found in the knowledge base "
            "and web search was not available. Let the user know."
        )
        sources = []

    response = llm.invoke(prompt)

    trace = list(state.get("pipeline_trace", []))
    source_type = "web" if web_results and not relevant_docs else "local"
    trace.append(f"Generation: Answer produced from {source_type} sources")

    return {
        "generation": _extract_text(response),
        "sources": sources,
        "pipeline_trace": trace,
    }


def hallucination_check(state: GraphState) -> Dict[str, Any]:
    gen_text = state.get("generation", "")
    relevant_docs = state.get("relevant_documents", [])
    web_results = state.get("web_results", [])
    retries = state.get("hallucination_retries", 0)

    context_docs = relevant_docs if relevant_docs else web_results

    if not context_docs:
        trace = list(state.get("pipeline_trace", []))
        trace.append("Hallucination Check: Skipped (no context)")
        return {"is_grounded": True, "pipeline_trace": trace}

    context = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in context_docs
    )

    llm = _get_llm()
    prompt = HALLUCINATION_CHECK_PROMPT.format(
        context=context,
        generation=gen_text,
    )

    response = llm.invoke(prompt)
    result = _extract_text(response).upper()
    is_grounded = "GROUNDED" in result and "NOT_GROUNDED" not in result

    trace = list(state.get("pipeline_trace", []))
    if is_grounded:
        trace.append("Hallucination Check: Grounded")
    else:
        trace.append(f"Hallucination Check: Not grounded (retry {retries + 1})")

    return {
        "is_grounded": is_grounded,
        "hallucination_retries": retries + 1,
        "pipeline_trace": trace,
    }


def web_search_fallback(state: GraphState) -> Dict[str, Any]:
    question = state.get("rewritten_question", state["question"])
    trace = list(state.get("pipeline_trace", []))
    web_results = []

    if settings.TAVILY_API_KEY:
        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=settings.TAVILY_API_KEY)
            search_resp = client.search(query=question, max_results=3)

            for r in search_resp.get("results", []):
                doc = Document(
                    page_content=r.get("content", ""),
                    metadata={
                        "source": r.get("url", "web"),
                        "title": r.get("title", ""),
                        "type": "web_search",
                    },
                )
                web_results.append(doc)

            trace.append(f"Web Search: Found {len(web_results)} results")
        except Exception as e:
            trace.append(f"Web Search: Failed - {str(e)}")
    else:
        trace.append("Web Search: Skipped (no TAVILY_API_KEY)")

    return {
        "web_results": web_results,
        "relevant_documents": web_results,
        "pipeline_trace": trace,
    }


def query_rewrite(state: GraphState) -> Dict[str, Any]:
    question = state["question"]
    retry_count = state.get("retry_count", 0)

    llm = _get_llm()
    prompt = (
        f"The following question did not return relevant results from a document search. "
        f"Rewrite it as a different search query that might find better results. "
        f"Use different keywords and phrasings.\n\n"
        f"Original question: {question}\n\n"
        f"This is retry attempt {retry_count + 1}. "
        f"Generate a single alternative search query (no explanation needed):"
    )

    response = llm.invoke(prompt)
    rewritten = _extract_text(response)

    trace = list(state.get("pipeline_trace", []))
    trace.append(f"Query Rewrite (retry {retry_count + 1}): '{rewritten}'")

    return {
        "rewritten_question": rewritten,
        "retry_count": retry_count + 1,
        "pipeline_trace": trace,
    }
