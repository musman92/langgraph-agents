# Part 3 — Conditional Edges & Agent Loops (`add_conditional_edges`, the agent loop, stopping conditions)

In Part 3 of the **LangGraph & AI Agents in Python** series, **SupportAgent** gets its own routing brain:
a custom conditional edge decides whether to answer directly or call a tool, the tool result loops back to the
model, and stopping conditions make sure the loop always ends.

## Graph Architecture

```mermaid
graph TD
    __start__([START]) --> agent[Agent Node]
    agent -. "route_after_agent -> tools" .-> tools[ToolNode]
    agent -. "route_after_agent -> END" .-> __end__([END])
    tools --> agent
```

## Key Concepts Covered
1. **`add_conditional_edges` + custom router (`src/graph.py`):** `route_after_agent(state)` returns the name of the next node: `"tools"` if the last AI message has `tool_calls`, otherwise `END`.
2. **The agent loop:** `add_edge("tools", "agent")` sends every tool result back to the model, so it can decide the next step (model -> tools -> model).
3. **Stopping conditions:** the router returns `END` when there is no tool call, or when `MAX_TOOL_ROUNDS = 3` tool results are already in the state; `recursion_limit` on `invoke` is LangGraph's own hard stop (`GraphRecursionError`).

## Quickstart (Offline Mode — No API Key Required)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.main --trace
python -m src.main --trace "My order 1099 arrived damaged, what is your refund policy?"
python -m src.main --graph

# Stopping-condition demo: the offline model keeps calling lookup_order, the router stops it after 3 rounds
DEMO_STUCK_LOOP=1 python -m src.main --trace "Where is my order 1042?"

pytest
```

Set `LLM_API_KEY` (and optionally `LLM_BASE_URL` / `LLM_MODEL`) in `.env` to switch to Gemini, OpenAI, or Groq.
