"""Run SupportAgent from the terminal.

    python -m src.main "I was charged twice for my subscription"
    python -m src.main            # runs 3 demo messages
"""
import sys

from src.graph import graph
from src.llm import mode

DEMO_MESSAGES = [
    "I was charged twice for my subscription, I want a refund",
    "The app crashes with an error when I open it",
    "Where is my order? The delivery is late",
]


def run(message: str) -> dict:
    return graph.invoke({"message": message})


def main() -> None:
    messages = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else DEMO_MESSAGES
    print(f"SupportAgent (mode: {mode()})\n")
    for message in messages:
        result = run(message)
        print(f"Customer : {message}")
        print(f"Category : {result['category']}")
        print(f"Reply    : {result['response']}\n")


if __name__ == "__main__":
    main()
