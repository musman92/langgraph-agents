"""Part 2: Build SupportAgent with Tool Calling in LangGraph.

Graph flow:
    START -> agent -> (tools_condition) -> tools -> agent -> END
"""
from langchain_core.messages import SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.llm import SYSTEM_PROMPT, get_model_with_tools, mode
from src.state import SupportState
from src.tools import TOOLS


def agent_node(state: SupportState) -> dict:
    """Call the tool-bound LLM. It either requests tool_calls or returns the final reply."""
    model = get_model_with_tools(TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = model.invoke(messages)
    return {"messages": [response], "mode": mode()}


def build_graph():
    builder = StateGraph(SupportState)

    # 1. Nodes: the reasoning agent + LangGraph's built-in ToolNode
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))

    # 2. Edges: start at agent, route via tools_condition, loop back from tools -> agent
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile()


graph = build_graph()
