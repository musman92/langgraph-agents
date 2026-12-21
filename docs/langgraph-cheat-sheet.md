# LangGraph Architecture Cheat Sheet — Part 1
### What is an AI Agent & First StateGraph (SupportAgent)

*LangGraph & AI Agents in Python · Coding Solutions by Usman · usmannadeem.com*

---

## 1. AI Agent vs Plain LLM call

| | Plain LLM call | AI Agent (LangGraph) |
|---|---|---|
| Flow | One question → one answer → stops | Works in **steps** (nodes) |
| Memory of the task | None between calls | Keeps **state** that travels through every step |
| Next step | You decide in your code | The graph's **edges** decide what runs next (later: the agent itself, via tools and loops) |
| Think of it as | Chatbot: "baat karta hai" | Agent: "KAAM karta hai" |

---

## 2. StateGraph = State + Nodes + Edges

| Piece | What it is | In Part 1 |
|---|---|---|
| **State** | Shared data every step can read and update | `SupportState` (a `TypedDict`): `message`, `category`, `response`, `mode` |
| **Node** | One step: a plain Python function that gets the state and returns only the fields it changes | `classify`, `respond` |
| **Edge** | The link that says which step runs next | `START → classify`, `classify → respond`, `respond → END` |
| **START / END** | Built-in entry and exit points | `from langgraph.graph import END, START, StateGraph` |

---

## 3. The Part 1 graph

```
START ──▶ classify ──▶ respond ──▶ END
```

- `classify` reads `message`, writes `category` (billing, technical, account, shipping, general) and `mode`.
- `respond` reads `message` + `category`, writes `response`.

```python
from langgraph.graph import END, START, StateGraph
from src.state import SupportState

def classify(state: SupportState) -> dict:
    return {"category": classify_message(state.get("message", ""))}

def respond(state: SupportState) -> dict:
    return {"response": write_reply(state.get("message", ""), state.get("category", "general"))}

builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("respond", respond)

builder.add_edge(START, "classify")
builder.add_edge("classify", "respond")
builder.add_edge("respond", END)
```

---

## 4. compile() + invoke()

```python
graph = builder.compile()                      # checks the graph and makes it runnable
result = graph.invoke({"message": "I was charged twice, I want a refund"})
print(result["category"])   # billing
print(result["response"])   # Thanks for reaching out about billing. ...

# Watch each step:
for step in graph.stream({"message": "I cannot login"}, stream_mode="updates"):
    print(step)
# {'classify': {'category': 'account', 'mode': 'offline'}}
# {'respond':  {'response': "We can help you get back into your account. ..."}}
```

| Call | Does |
|---|---|
| `builder.compile()` | Turns the builder into a runnable graph |
| `graph.invoke({...})` | Runs the whole graph and returns the final state |
| `graph.stream({...}, stream_mode="updates")` | Yields each node's update in order |

Terminal: `python -m src.main "I was charged twice for my subscription"`
No `LLM_API_KEY`? SupportAgent runs **offline** with a rule-based mock. No key, no internet.

---

## 5. Quick recap
1. An agent keeps state and works in steps; a plain LLM call answers once and stops.
2. StateGraph joins **State**, **Nodes** and **Edges**.
3. `compile()` builds the graph, `invoke()` runs it.

**Next, Part 2:** Tool Calling & Binding Functions.
Code: https://github.com/musman92/langgraph-agents/tree/part-1 · Blog: https://usmannadeem.com/langgraph-ai-agents-python-tutorial-part-1/
