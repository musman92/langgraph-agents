"""Part 1: the model behind SupportAgent.

- No LLM_API_KEY  -> offline mode: a small rule-based mock (no key, no internet).
- LLM_API_KEY set -> a real chat model through any OpenAI-compatible provider
  (Gemini, OpenAI, Groq). Settings come from .env or environment variables.
"""
import os
import re

from dotenv import load_dotenv

load_dotenv()

CATEGORIES = ("billing", "technical", "account", "shipping", "general")

# Offline classifier: first category whose keywords appear in the message wins.
KEYWORDS = {
    "billing": ("refund", "charged", "charge", "invoice", "payment", "bill", "price", "subscription", "card"),
    "technical": ("error", "bug", "crash", "not working", "broken", "slow", "500", "failed"),
    "account": ("password", "login", "log in", "sign in", "account", "email address", "locked"),
    "shipping": ("delivery", "deliver", "shipping", "shipped", "tracking", "order", "package"),
}

OFFLINE_REPLIES = {
    "billing": "Thanks for reaching out about billing. Please share your invoice number and our billing team will check the charge and any refund.",
    "technical": "Sorry for the trouble. Please tell us what you were doing when the error happened and which device or browser you use, and we will investigate.",
    "account": "We can help you get back into your account. Use 'Forgot password' on the login page, and if that fails our team will verify your identity.",
    "shipping": "Happy to check your order. Please share your order number and we will send you the latest delivery and tracking update.",
    "general": "Thanks for contacting support! Could you share a few more details so we can point you to the right team?",
}


def use_llm() -> bool:
    """True when a real model should be used."""
    return bool(os.getenv("LLM_API_KEY", "").strip())


def mode() -> str:
    return "llm" if use_llm() else "offline"


def _chat_model():
    from langchain_openai import ChatOpenAI

    kwargs = {"model": os.getenv("LLM_MODEL") or "gpt-4o-mini", "api_key": os.getenv("LLM_API_KEY"), "temperature": 0}
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def _ask(system: str, user: str) -> str:
    reply = _chat_model().invoke([("system", system), ("user", user)])
    return str(reply.content).strip()


def classify_message(message: str) -> str:
    """Return one of CATEGORIES for the customer's message."""
    if use_llm():
        answer = _ask(
            "You classify customer support messages. Reply with exactly one word: "
            + ", ".join(CATEGORIES) + ".",
            message,
        ).lower()
        for c in CATEGORIES:
            if c in answer:
                return c
        return "general"

    text = message.lower()
    for category, words in KEYWORDS.items():
        for w in words:
            if re.search(r"\b" + re.escape(w) + r"\b", text):
                return category
    return "general"


def write_reply(message: str, category: str) -> str:
    """Write a short, polite support reply for the message and its category."""
    if use_llm():
        return _ask(
            f"You are SupportAgent, a friendly customer support agent. The message is about {category}. "
            "Reply in 2-3 short sentences. Never invent order details, prices or policies.",
            message,
        )
    return OFFLINE_REPLIES.get(category, OFFLINE_REPLIES["general"])
