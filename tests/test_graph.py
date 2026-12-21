"""Part 1 tests. They run OFFLINE (no API key needed)."""
import pytest

from src.graph import build_graph, graph
from src.llm import CATEGORIES, classify_message
from src.main import run


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")


def test_graph_has_expected_nodes_and_edges():
    g = graph.get_graph()
    assert {"classify", "respond"} <= set(g.nodes)
    edges = {(e.source, e.target) for e in g.edges}
    assert ("__start__", "classify") in edges
    assert ("classify", "respond") in edges
    assert ("respond", "__end__") in edges


@pytest.mark.parametrize(
    "message, expected",
    [
        ("I was charged twice, I want a refund", "billing"),
        ("The app crashes with an error", "technical"),
        ("I forgot my password and cannot login", "account"),
        ("Where is my order? Delivery is late", "shipping"),
        ("Hello, I have a question", "general"),
    ],
)
def test_classify_offline(message, expected):
    assert classify_message(message) == expected


def test_invoke_returns_category_and_reply():
    result = graph.invoke({"message": "Please refund my last payment"})
    assert result["message"] == "Please refund my last payment"
    assert result["category"] == "billing"
    assert "billing" in result["response"].lower()
    assert result["mode"] == "offline"


def test_every_category_gets_a_reply():
    for message in ["invoice", "bug", "password", "package", "hi"]:
        result = run(message)
        assert result["category"] in CATEGORIES
        assert result["response"].strip()


def test_offline_mode_is_deterministic():
    a = build_graph().invoke({"message": "my order never arrived"})
    b = build_graph().invoke({"message": "my order never arrived"})
    assert a == b
    assert a["category"] == "shipping"


def test_stream_runs_nodes_in_order():
    steps = [list(s.keys())[0] for s in graph.stream({"message": "login error"}, stream_mode="updates")]
    assert steps == ["classify", "respond"]
