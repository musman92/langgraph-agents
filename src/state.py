"""Part 2: SupportAgent state using LangGraph's MessagesState.

MessagesState stores a list of chat messages (HumanMessage, AIMessage, ToolMessage)
and automatically appends new messages returned by each node using add_messages.
"""
from langgraph.graph import MessagesState


class SupportState(MessagesState):
    """Shared graph state for SupportAgent Part 2."""
    mode: str
