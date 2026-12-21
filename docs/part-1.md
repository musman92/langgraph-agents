# Part 1: What is an AI Agent & First StateGraph

Blog post: https://usmannadeem.com/langgraph-ai-agents-python-tutorial-part-1/

## Concepts
1. **What is an AI Agent**: a plain LLM call takes one question, gives one answer and stops. An agent keeps **state**, works in **steps**, and decides what the next step is.
2. **StateGraph**: in LangGraph an agent is a graph. **State** is the shared data that moves through every step (`SupportState`, a `TypedDict`). **Nodes** are steps (`classify`, `respond`). **Edges** say which step comes next.
3. **Compile & Invoke**: build the graph, add nodes and edges (`START -> classify -> respond -> END`), call `compile()`, then `invoke({"message": ...})`.

## The graph
```
START -> classify -> respond -> END
```
- `classify` reads `message` and writes `category` (billing, technical, account, shipping, general) and `mode`.
- `respond` reads `message` and `category` and writes `response`.

## Files in this commit
| File | What it is |
|------|-----------|
| `src/state.py` | `SupportState` TypedDict: `message`, `category`, `response`, `mode` |
| `src/llm.py` | Offline rule-based mock, or a real chat model when `LLM_API_KEY` is set |
| `src/graph.py` | Nodes `classify` and `respond`, edges, `build_graph()` and compiled `graph` |
| `src/main.py` | Terminal runner: `python -m src.main "your message"` |
| `tests/test_graph.py` | Offline tests for nodes, edges, classification, invoke and streaming order |
| `requirements.txt`, `.env.example` | Pinned packages and settings template |

## Run it
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.main "I was charged twice for my subscription, I want a refund"
```
```
SupportAgent (mode: offline)

Customer : I was charged twice for my subscription, I want a refund
Category : billing
Reply    : Thanks for reaching out about billing. Please share your invoice number and our billing team will check the charge and any refund.
```

Watch each step with streaming:
```python
from src.graph import graph
for step in graph.stream({"message": "I cannot login"}, stream_mode="updates"):
    print(step)
# {'classify': {'category': 'account', 'mode': 'offline'}}
# {'respond': {'response': "We can help you get back into your account. ..."}}
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```

Next, Part 2: Tool Calling & Binding Functions.

## Cheat sheet
One-page LangGraph architecture cheat sheet: [docs/langgraph-cheat-sheet.md](langgraph-cheat-sheet.md). Comment **AGENT** on the video to get the starter code and cheat sheet.
