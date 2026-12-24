"""Part 3: SupportAgent state (MessagesState + small tracking fields).

MessagesState stores the chat messages and appends new ones automatically.
tool_rounds counts how many tool results are already in the state (used by the stopping condition).
"""
from langgraph.graph import MessagesState


class SupportState(MessagesState):
    """Shared graph state for SupportAgent Part 3."""
    mode: str
    tool_rounds: int
