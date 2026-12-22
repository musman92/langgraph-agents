"""Run SupportAgent Part 2 (Tool Calling) from the terminal.

    python -m src.main "Where is my order 1042?"
    python -m src.main --graph
    python -m src.main
"""
import sys
from langchain_core.messages import HumanMessage

from src.graph import graph
from src.llm import mode

DEMO_QUERIES = [
    "Where is my order 1042?",
    "My order 1099 arrived damaged, what is your refund policy?",
    "Hi, what can you help me with?",
]


def ask(query: str) -> dict:
    return graph.invoke({"messages": [HumanMessage(content=query)]})


def main() -> None:
    if "--graph" in sys.argv:
        print(graph.get_graph().draw_mermaid())
        return

    queries = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else DEMO_QUERIES
    print(f"SupportAgent Part 2 — Tool Calling (mode: {mode()})\n")
    for q in queries:
        result = ask(q)
        final_msg = result["messages"][-1]
        tool_calls_used = [
            tc["name"]
            for m in result["messages"]
            for tc in (getattr(m, "tool_calls", None) or [])
        ]
        print(f"Customer   : {q}")
        print(f"Tools Used : {tool_calls_used or ['None (direct reply)']}")
        print(f"Agent Reply: {final_msg.content}\n")


if __name__ == "__main__":
    main()
