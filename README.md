# SupportAgent: LangGraph & AI Agents in Python (Urdu/Hindi)

Source code for the **LangGraph & AI Agents in Python** tutorial series by **Muhammad Usman Nadeem** (AI Full Stack Developer) on *Coding Solutions by Usman*.

Across 8 parts we build **SupportAgent**, a customer-support AI agent: first a small LangGraph graph, then tools, decision loops, memory, human approval, MCP tools, guardrails, and evals with a deploy.

Each video = one commit, tagged `part-1`, `part-2`, ... so you can check out the exact code for any part.

## Series
| Part | Topic | Tag |
|------|-------|-----|
| 1 | What is an AI Agent & first StateGraph · [notes](docs/part-1.md) · [cheat sheet](docs/langgraph-cheat-sheet.md) · [blog](https://usmannadeem.com/langgraph-ai-agents-python-tutorial-part-1/) | [`part-1`](https://github.com/musman92/langgraph-agents/tree/part-1) |
| 2 | Tool Calling & Binding Functions · [notes](docs/part-2.md) | [`part-2`](https://github.com/musman92/langgraph-agents/tree/part-2) |
| 3 | Conditional Edges & Agent Loops · [notes](docs/part-3.md) | [`part-3`](https://github.com/musman92/langgraph-agents/tree/part-3) |
| 4 | Memory & SQLite Checkpointing | `part-4` |
| 5 | Human-in-the-Loop Approvals | `part-5` |
| 6 | MCP Tool Integration | `part-6` |
| 7 | Guardrails & Structured Output | `part-7` |
| 8 | Langfuse Evals & Production Deploy | `part-8` |

## Run locally
```bash
git clone https://github.com/musman92/langgraph-agents.git
cd langgraph-agents
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # optional: add LLM_API_KEY for a real chat model
python -m src.main "Where is my order 1042?"
```

The command above runs the latest part on `main`. To run the exact code from an earlier part, check out its tag first, for example `git checkout part-1`.

Part 2 also includes a standalone single-file example: `python 02_tool_calling.py`.

Without an `LLM_API_KEY`, SupportAgent runs **offline** with a small rule-based mock model, so it works with no key and no internet.

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
Tests always run in offline mode, so no API key is needed.

## Follow
- YouTube: [Coding Solutions by Usman](https://www.youtube.com/@CodingSolutionsbyUsman)
- Instagram / TikTok: @codingsolutionsbyusman
- Website: https://usmannadeem.com

Comment **AGENT** on any video to get the starter code and notes.
