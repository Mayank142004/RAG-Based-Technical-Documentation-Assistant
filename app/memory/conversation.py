from typing import Dict, List

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from app.config import settings

_sessions: Dict[str, List[BaseMessage]] = {}


def get_history(session_id: str) -> List[BaseMessage]:
    history = _sessions.get(session_id, [])
    max_msgs = settings.MAX_HISTORY_MESSAGES
    return history[-max_msgs:] if len(history) > max_msgs else history


def add_exchange(session_id: str, question: str, answer: str) -> None:
    if session_id not in _sessions:
        _sessions[session_id] = []
    _sessions[session_id].append(HumanMessage(content=question))
    _sessions[session_id].append(AIMessage(content=answer))


def clear_session(session_id: str) -> None:
    _sessions.pop(session_id, None)


def list_sessions() -> List[str]:
    return list(_sessions.keys())


def format_history_for_prompt(session_id: str) -> str:
    history = get_history(session_id)
    if not history:
        return "(No prior conversation)"

    lines = []
    for msg in history:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)
