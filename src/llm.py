"""Part 3: Model wrapper for Conditional Edges & Agent Loops (offline mock + live LLM).

Same idea as Part 2, with ONE change: the offline model can now call tools ONE AT A TIME.
- No LLM_API_KEY  -> OfflineLoopModel. If a customer asks about an order AND the refund
                     policy, it first calls lookup_order, reads that result, THEN calls
                     search_refund_policy, and only then writes the final reply.
                     So the graph really loops: agent -> tools -> agent -> tools -> agent -> END.
- LLM_API_KEY set -> ChatOpenAI(...).bind_tools(tools) with Gemini, OpenAI, or Groq.
- DEMO_STUCK_LOOP=1 -> (demo only) the offline model keeps asking for lookup_order forever,
                     to show how the MAX_TOOL_ROUNDS stopping condition breaks the loop.
"""
import os
import re
from typing import Sequence

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

load_dotenv()

SYSTEM_PROMPT = (
    "You are SupportAgent, a helpful customer support AI agent. "
    "Use the provided tools to check order status or refund policies before answering. "
    "Call one tool at a time and use its result to decide the next step. "
    "Never guess order numbers or policies. Keep replies concise and polite."
)

POLICY_WORDS = ("damaged", "broken", "late", "delay", "cancel", "refund", "return")


def use_llm() -> bool:
    return bool(os.getenv("LLM_API_KEY", "").strip())


def mode() -> str:
    return "llm" if use_llm() else "offline"


def stuck_loop_demo() -> bool:
    return os.getenv("DEMO_STUCK_LOOP", "").strip() == "1"


def _policy_topic(text: str) -> str | None:
    lower = text.lower()
    for kw in POLICY_WORDS:
        if kw in lower:
            return "damaged" if kw == "broken" else ("late" if kw == "delay" else ("refund" if kw == "return" else kw))
    return None


class OfflineLoopModel:
    """Deterministic offline model that mimics llm.bind_tools(tools) and calls tools step by step."""

    def __init__(self, tools: Sequence):
        self.tool_names = {t.name for t in tools}

    def _call(self, name: str, args: dict, call_id: str) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        # The customer's question (latest HumanMessage)
        user_text = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_text = str(msg.content)
                break

        # Which tools have already answered since that question?
        done: dict[str, str] = {}
        for msg in messages:
            if isinstance(msg, HumanMessage):
                done = {}
            elif isinstance(msg, ToolMessage):
                done[msg.name] = str(msg.content)

        order_match = re.search(r"#?(\d{4})\b", user_text)
        topic = _policy_topic(user_text)

        if stuck_loop_demo():  # demo: never stops asking -> stopping condition must kick in
            return self._call("lookup_order", {"order_id": order_match.group(1) if order_match else "1042"}, "call_stuck")

        # Step 1: need the order first?
        if order_match and "lookup_order" not in done:
            oid = order_match.group(1)
            return self._call("lookup_order", {"order_id": oid}, f"call_order_{oid}")

        # Step 2: then the policy (this is the second lap of the agent loop)
        if topic and "search_refund_policy" not in done:
            return self._call("search_refund_policy", {"topic": topic}, f"call_policy_{topic}")

        # Step 3: everything needed is in -> final answer, no tool_calls
        if done:
            parts = [done[k] for k in ("lookup_order", "search_refund_policy") if k in done]
            return AIMessage(content="Here is what I found for you: " + " ".join(parts) + " Let me know if you need anything else!")

        return AIMessage(
            content="Hello! I am SupportAgent. Share your 4-digit order ID to track an order, or ask about our refund and return policy."
        )


def get_model_with_tools(tools: Sequence):
    """Return an LLM bound to the given tools (live if LLM_API_KEY is set, else offline)."""
    if use_llm():
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": os.getenv("LLM_MODEL") or "gpt-4o-mini",
            "api_key": os.getenv("LLM_API_KEY"),
            "temperature": 0,
        }
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs).bind_tools(list(tools))

    return OfflineLoopModel(tools)
