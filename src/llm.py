"""Part 2: Model wrapper with tool binding (offline mock + live OpenAI-compatible LLM).

- No LLM_API_KEY  -> OfflineToolModel emits real AIMessage(tool_calls=[...]) so ToolNode
                     and tools_condition run the exact same LangGraph loop offline!
- LLM_API_KEY set -> ChatOpenAI(...).bind_tools(tools) with Gemini, OpenAI, or Groq.
"""
import os
import re
from typing import Sequence

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

load_dotenv()

SYSTEM_PROMPT = (
    "You are SupportAgent, a helpful customer support AI agent. "
    "Use the provided tools to check order status or refund policies before answering. "
    "Never guess order numbers or policies. Keep replies concise and polite."
)


def use_llm() -> bool:
    return bool(os.getenv("LLM_API_KEY", "").strip())


def mode() -> str:
    return "llm" if use_llm() else "offline"


class OfflineToolModel:
    """Deterministic offline model that mimics llm.bind_tools(tools) for local testing."""

    def __init__(self, tools: Sequence):
        self.tool_names = {t.name for t in tools}

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        # If the latest message is a ToolMessage, synthesize the final customer reply
        if messages and isinstance(messages[-1], ToolMessage):
            tool_outputs = []
            for msg in reversed(messages):
                if isinstance(msg, ToolMessage):
                    tool_outputs.append(str(msg.content))
                elif isinstance(msg, AIMessage):
                    break
            tool_outputs.reverse()
            combined = " ".join(tool_outputs)
            return AIMessage(content=f"Here is what I found for you: {combined} Let me know if you need anything else!")

        # Inspect the latest HumanMessage to decide whether to emit tool_calls
        user_text = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                user_text = str(msg.content)
                break

        lower = user_text.lower()
        tool_calls = []

        # Detect order ID lookup request
        order_match = re.search(r"#?(\d{4})\b", user_text)
        if order_match and "lookup_order" in self.tool_names:
            tool_calls.append({
                "name": "lookup_order",
                "args": {"order_id": order_match.group(1)},
                "id": f"call_order_{order_match.group(1)}",
                "type": "tool_call",
            })

        # Detect refund / return / cancel / damaged / late policy request
        policy_topic = None
        for kw in ("damaged", "broken", "late", "delay", "cancel", "refund", "return"):
            if kw in lower:
                policy_topic = "damaged" if kw == "broken" else ("late" if kw == "delay" else ("refund" if kw == "return" else kw))
                break

        if policy_topic and "search_refund_policy" in self.tool_names:
            tool_calls.append({
                "name": "search_refund_policy",
                "args": {"topic": policy_topic},
                "id": f"call_policy_{policy_topic}",
                "type": "tool_call",
            })

        if tool_calls:
            return AIMessage(content="", tool_calls=tool_calls)

        # No tool needed -> answer directly (tools_condition routes straight to END)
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

    return OfflineToolModel(tools)
