r"""Part 3: Conditional Edges & Agent Loops in SupportAgent.

Graph flow:
    START -> agent -> route_after_agent -- "tools" --> tools -> agent -> ... (loop)
                                       \-- END -----> END   (no tool call, or MAX_TOOL_ROUNDS reached)

Concepts:
    1. add_conditional_edges("agent", route_after_agent)  -> our OWN router function decides the next node
    2. add_edge("tools", "agent")                        -> the agent loop: model -> tools -> model
    3. MAX_TOOL_ROUNDS (inside the router) + recursion_limit (on invoke) -> stopping conditions
"""
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.llm import SYSTEM_PROMPT, get_model_with_tools, mode
from src.state import SupportState
from src.tools import TOOLS

MAX_TOOL_ROUNDS = 3  # safety brake: at most 3 tool rounds per question


def agent_node(state: SupportState) -> dict:
    """Call the tool-bound LLM. It either requests tool_calls or returns the final reply."""
    model = get_model_with_tools(TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = model.invoke(messages)
    rounds = sum(isinstance(m, ToolMessage) for m in state["messages"])
    return {"messages": [response], "mode": mode(), "tool_rounds": rounds}


def route_after_agent(state: SupportState) -> str:
    """Custom conditional edge: return the NAME of the next node."""
    last = state["messages"][-1]
    tool_rounds = sum(isinstance(m, ToolMessage) for m in state["messages"])

    if getattr(last, "tool_calls", None) and tool_rounds < MAX_TOOL_ROUNDS:
        return "tools"   # model asked for a tool -> run it
    return END           # final answer (or safety brake) -> stop


def build_graph():
    builder = StateGraph(SupportState)

    # 1. Nodes
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))

    # 2. Conditional edge: agent decides tools OR END
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", END: END},
    )

    # 3. Loop back: after the tool runs, let the model read the result
    builder.add_edge("tools", "agent")

    return builder.compile()


graph = build_graph()
