"""Part 1: build SupportAgent as a LangGraph StateGraph.

START -> classify -> respond -> END
"""
from langgraph.graph import END, START, StateGraph

from src.llm import classify_message, mode, write_reply
from src.state import SupportState


# NODES: plain Python functions. Each gets the state and returns the updates.
def classify(state: SupportState) -> dict:
    message = state.get("message", "")
    return {"category": classify_message(message), "mode": mode()}


def respond(state: SupportState) -> dict:
    return {"response": write_reply(state.get("message", ""), state.get("category", "general"))}


def build_graph():
    builder = StateGraph(SupportState)

    builder.add_node("classify", classify)
    builder.add_node("respond", respond)

    # EDGES: the order in which nodes run.
    builder.add_edge(START, "classify")
    builder.add_edge("classify", "respond")
    builder.add_edge("respond", END)

    return builder.compile()


graph = build_graph()
