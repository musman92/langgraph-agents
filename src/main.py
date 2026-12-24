"""Run SupportAgent Part 3 (Conditional Edges & Agent Loops) from the terminal.

    python -m src.main "Where is my order 1042?"
    python -m src.main --graph
    python -m src.main --trace "My order 1099 arrived damaged, what is your refund policy?"
    DEMO_STUCK_LOOP=1 python -m src.main "Where is my order 1042?"
    python -m src.main
"""
import sys

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from src.graph import MAX_TOOL_ROUNDS, graph
from src.llm import mode

DEMO_QUERIES = [
    "Hi, what can you help me with?",
    "Where is my order 1042?",
    "My order 1099 arrived damaged, what is your refund policy?",
]
RECURSION_LIMIT = 25  # LangGraph's own hard stop for super-steps (default is 25)


def ask(query: str) -> dict:
    return graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"recursion_limit": RECURSION_LIMIT},
    )


def trace(query: str) -> list[str]:
    """Return the node path, e.g. ['agent', 'tools', 'agent', 'tools', 'agent']."""
    return [
        list(step.keys())[0]
        for step in graph.stream({"messages": [HumanMessage(content=query)]}, stream_mode="updates")
    ]


def main() -> None:
    args = sys.argv[1:]
    if "--graph" in args:
        print(graph.get_graph().draw_mermaid())
        return
    show_trace = "--trace" in args
    args = [a for a in args if a != "--trace"]

    queries = [" ".join(args)] if args else DEMO_QUERIES
    print(f"SupportAgent Part 3 - Conditional Edges & Agent Loops (mode: {mode()})\n")
    for q in queries:
        try:
            result = ask(q)
        except GraphRecursionError:
            print(f"Customer   : {q}")
            print("Stopped    : GraphRecursionError (recursion_limit reached)\n")
            continue
        msgs = result["messages"]
        tool_calls_used = [m.name for m in msgs if isinstance(m, ToolMessage)]  # tools that actually ran
        rounds = result.get("tool_rounds", 0)
        print(f"Customer   : {q}")
        if show_trace:
            print(f"Node Path  : {' -> '.join(trace(q))}")
        print(f"Tools Used : {tool_calls_used or ['None (direct reply)']}")
        if rounds >= MAX_TOOL_ROUNDS and getattr(msgs[-1], "tool_calls", None):
            print(f"Stopped    : MAX_TOOL_ROUNDS={MAX_TOOL_ROUNDS} reached, router sent the graph to END")
        print(f"Agent Reply: {msgs[-1].content if not getattr(msgs[-1], 'tool_calls', None) else '(stopped before a final answer)'}\n")


if __name__ == "__main__":
    main()
