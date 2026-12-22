# Part 2: Tool Calling in LangGraph (`@tool`, `bind_tools`, `ToolNode`, `tools_condition`)

In Part 2 of the **LangGraph & AI Agents in Python** series, we upgrade **SupportAgent** from a plain text-reply graph into a real tool-calling AI agent that can look up live order status and search refund policies.

## The graph
```mermaid
graph TD
    __start__([START]) --> agent[Agent Node]
    agent -. tools_condition .-> tools[ToolNode]
    agent -. no tool call .-> __end__([END])
    tools --> agent
```

## Concepts
1. **`@tool` decorator (`src/tools.py`):** Turn any Python function into an LLM-callable tool using clear type hints and docstrings.
2. **`llm.bind_tools(tools)` (`src/llm.py`):** Attach your Python tools to the chat model so it outputs structured `tool_calls` instead of guessing.
3. **`ToolNode` & `tools_condition` (`src/graph.py`):** Execute requested tools automatically, append `ToolMessage` results to `MessagesState`, loop back to `agent`, and exit to `END` once the final answer is ready.

## Files in this commit
| File | What it is |
|------|-----------|
| `02_tool_calling.py` | Standalone single-file example shown in the video |
| `src/state.py` | `SupportState`, built on LangGraph's `MessagesState` |
| `src/tools.py` | `@tool` functions `lookup_order` and `search_refund_policy` |
| `src/llm.py` | `get_model_with_tools()`: real `ChatOpenAI(...).bind_tools(tools)`, or an offline mock that emits real `tool_calls` |
| `src/graph.py` | `agent` node, `ToolNode`, `tools_condition` routing and the `tools -> agent` loop |
| `src/main.py` | Terminal runner: `python -m src.main "Where is my order 1042?"` (add `--graph` for the Mermaid diagram) |
| `tests/test_tool_calling.py` | Offline tests for graph structure, tools, the agent loop and determinism |

Part 1 code stays available at the [`part-1`](https://github.com/musman92/langgraph-agents/tree/part-1) tag.

## Run it (offline mode, no API key required)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Standalone script
python 02_tool_calling.py

# Modular SupportAgent CLI
python -m src.main "Where is my order 1042?"
python -m src.main --graph
```

Set `LLM_API_KEY` (and optionally `LLM_BASE_URL` / `LLM_MODEL`) in `.env` to switch to Gemini, OpenAI, or Groq.

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```

Previous, Part 1: What is an AI Agent & First StateGraph ([notes](part-1.md)). Next, Part 3: Conditional Edges & Agent Loops.
