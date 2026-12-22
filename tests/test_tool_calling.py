"""Part 2 tests — run completely OFFLINE (no API key required)."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph import build_graph, graph
from src.main import ask
from src.tools import lookup_order, search_refund_policy


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")


def test_graph_structure_and_loop_edges():
    g = graph.get_graph()
    assert {"agent", "tools"} <= set(g.nodes)
    edges = {(e.source, e.target) for e in g.edges}
    assert ("__start__", "agent") in edges
    assert ("agent", "tools") in edges
    assert ("agent", "__end__") in edges
    assert ("tools", "agent") in edges
    mermaid = g.draw_mermaid()
    assert "agent" in mermaid and "tools" in mermaid


def test_tools_run_directly():
    res = lookup_order.invoke({"order_id": "1042"})
    assert "TCS Express" in res
    pol = search_refund_policy.invoke({"topic": "damaged"})
    assert "replacement" in pol.lower()


def test_agent_calls_lookup_order_and_loops():
    steps = [
        list(s.keys())[0]
        for s in graph.stream({"messages": [HumanMessage(content="Where is order 1042?")]}, stream_mode="updates")
    ]
    assert steps == ["agent", "tools", "agent"]

    result = ask("Where is order 1042?")
    assert any(isinstance(m, ToolMessage) for m in result["messages"])
    assert "TCS Express" in result["messages"][-1].content


def test_agent_calls_multiple_tools_in_one_turn():
    result = ask("Order 1099 arrived damaged, what is your refund policy?")
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    final = result["messages"][-1].content
    assert "DHL" in final and "replacement" in final.lower()


def test_agent_exits_directly_when_no_tool_needed():
    steps = [
        list(s.keys())[0]
        for s in graph.stream({"messages": [HumanMessage(content="Hello!")]}, stream_mode="updates")
    ]
    assert steps == ["agent"]
    result = ask("Hello!")
    assert isinstance(result["messages"][-1], AIMessage)
    assert not any(isinstance(m, ToolMessage) for m in result["messages"])


def test_offline_determinism():
    a = build_graph().invoke({"messages": [HumanMessage(content="Check order 2005")]})
    b = build_graph().invoke({"messages": [HumanMessage(content="Check order 2005")]})
    assert a["messages"][-1].content == b["messages"][-1].content
    assert "Processing" in a["messages"][-1].content
