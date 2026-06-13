"""
Session-based conversation memory.

Stores chat history per session in-memory. Each session maintains an ordered
list of HumanMessage / AIMessage pairs. History is trimmed to the most recent
N messages to keep context windows manageable.

Tradeoff: No persistence across server restarts. For production, swap the
in-memory dict with Redis or a database-backed store.
"""

from typing import Dict, List

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from app.config import settings


# In-memory session store
_sessions: Dict[str, List[BaseMessage]] = {}


def get_history(session_id: str) -> List[BaseMessage]:
    """Get the chat history for a session, trimmed to the last N messages."""
    history = _sessions.get(session_id, [])
    max_msgs = settings.MAX_HISTORY_MESSAGES
    return history[-max_msgs:] if len(history) > max_msgs else history


def add_exchange(session_id: str, question: str, answer: str) -> None:
    """Record a Q&A exchange in the session history."""
    if session_id not in _sessions:
        _sessions[session_id] = []

    _sessions[session_id].append(HumanMessage(content=question))
    _sessions[session_id].append(AIMessage(content=answer))


def clear_session(session_id: str) -> None:
    """Clear all history for a session."""
    _sessions.pop(session_id, None)


def list_sessions() -> List[str]:
    """Return all active session IDs."""
    return list(_sessions.keys())


def format_history_for_prompt(session_id: str) -> str:
    """Format chat history as a readable string for LLM prompts."""
    history = get_history(session_id)

    if not history:
        return "(No prior conversation)"

    lines = []
    for msg in history:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")

    return "\n".join(lines)
