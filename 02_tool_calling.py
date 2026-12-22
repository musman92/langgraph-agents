"""LangGraph & AI Agents in Python — Part 2: Tool Calling (Standalone Example)

Run directly with zero API key needed (offline mode), or set LLM_API_KEY in .env:
    python 02_tool_calling.py
"""
import os
import re
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# 1. Define real Python tools with @tool
ORDERS = {
    "1042": "In Transit via TCS Express — ETA: Tomorrow by 5:00 PM (Wireless Mechanical Keyboard)",
    "1099": "Delivered via DHL on Dec 19 (USB-C Docking Station)",
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up live shipping status for a 4-digit customer order ID."""
    clean_id = order_id.strip().lstrip("#")
    return ORDERS.get(clean_id, f"Order #{clean_id} not found.")


@tool
def search_refund_policy(topic: str) -> str:
    """Search the store refund policy by topic (refund, damaged, late, cancel)."""
    if "damaged" in topic.lower():
        return "Damaged items qualify for a free instant replacement or 100% refund."
    return "Full refunds are available within 30 days of delivery in original packaging."


tools = [lookup_order, search_refund_policy]


# 2. Bind tools to your LLM (or use the built-in offline mock if no API key is set)
def call_model(messages):
    if os.getenv("LLM_API_KEY", "").strip():
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL") or "gpt-4o-mini",
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL") or None,
            temperature=0,
        ).bind_tools(tools)
        return llm.invoke(messages)

    # Offline mock: behaves just like llm.bind_tools(tools)
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content=f"Here is what I found: {messages[-1].content}")

    text = str(messages[-1].content)
    m = re.search(r"#?(\d{4})\b", text)
    if m:
        return AIMessage(
            content="",
            tool_calls=[{"name": "lookup_order", "args": {"order_id": m.group(1)}, "id": "call_1", "type": "tool_call"}],
        )
    if "refund" in text.lower() or "damaged" in text.lower():
        topic = "damaged" if "damaged" in text.lower() else "refund"
        return AIMessage(
            content="",
            tool_calls=[{"name": "search_refund_policy", "args": {"topic": topic}, "id": "call_2", "type": "tool_call"}],
        )
    return AIMessage(content="Hi! Share your 4-digit order ID or ask about our refund policy.")


# 3. Build the LangGraph StateGraph with ToolNode + tools_condition
def agent_node(state: MessagesState) -> dict:
    system = SystemMessage(content="You are SupportAgent. Use tools to check orders and refund policies.")
    return {"messages": [call_model([system, *state["messages"]])]}


builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
builder.add_edge("tools", "agent")                       # loop back to agent

graph = builder.compile()


if __name__ == "__main__":
    print("=== MERMAID GRAPH ===")
    print(graph.get_graph().draw_mermaid())

    for q in ["Where is my order 1042?", "What is your refund policy for damaged items?", "Hello!"]:
        out = graph.invoke({"messages": [HumanMessage(content=q)]})
        print(f"Q: {q}")
        print(f"A: {out['messages'][-1].content}\n")
