from typing import List, TypedDict
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


class GraphState(TypedDict):
    question: str
    session_id: str
    rewritten_question: str
    query_type: str
    documents: List[Document]
    relevant_documents: List[Document]
    generation: str
    sources: List[dict]
    web_results: List[Document]
    retry_count: int
    hallucination_retries: int
    is_grounded: bool
    chat_history: List[BaseMessage]
    pipeline_trace: List[str]
