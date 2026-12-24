"""Part 3 tests - Conditional Edges, Agent Loop & Stopping Conditions (run OFFLINE, no API key)."""
import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from src.graph import END, MAX_TOOL_ROUNDS, build_graph, graph, route_after_agent
from src.main import ask, trace


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("DEMO_STUCK_LOOP", "")


def test_conditional_edges_from_agent():
    edges = {(e.source, e.target, e.conditional) for e in graph.get_graph().edges}
    assert ("agent", "tools", True) in edges
    assert ("agent", "__end__", True) in edges
    assert ("tools", "agent", False) in edges  # loop back


def test_router_returns_tools_or_end():
    tool_call = {"name": "lookup_order", "args": {"order_id": "1042"}, "id": "c1", "type": "tool_call"}
    from langchain_core.messages import AIMessage

    assert route_after_agent({"messages": [AIMessage(content="", tool_calls=[tool_call])]}) == "tools"
    assert route_after_agent({"messages": [AIMessage(content="Done!")]}) == END


def test_direct_answer_goes_straight_to_end():
    assert trace("Hi, what can you help me with?") == ["agent"]


def test_single_tool_loop():
    assert trace("Where is my order 1042?") == ["agent", "tools", "agent"]
    assert "TCS Express" in ask("Where is my order 1042?")["messages"][-1].content


def test_two_lap_agent_loop():
    q = "My order 1099 arrived damaged, what is your refund policy?"
    assert trace(q) == ["agent", "tools", "agent", "tools", "agent"]
    tool_msgs = [m for m in ask(q)["messages"] if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_msgs] == ["lookup_order", "search_refund_policy"]


def test_stopping_condition_breaks_stuck_loop(monkeypatch):
    monkeypatch.setenv("DEMO_STUCK_LOOP", "1")
    result = ask("Where is my order 1042?")
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == MAX_TOOL_ROUNDS


def test_recursion_limit_is_a_hard_stop():
    with pytest.raises(GraphRecursionError):
        build_graph().invoke(
            {"messages": [HumanMessage(content="Where is my order 1042?")]},
            config={"recursion_limit": 2},
        )
