"""Part 3: Real Python tools for SupportAgent using @tool (unchanged from Part 2).

Each @tool function has a clear docstring and type hints.
The LLM reads the docstring and arguments to decide when and how to call it.
"""
from langchain_core.tools import tool

# Demo in-memory order database (replace with your DB or API in production)
ORDERS = {
    "1042": {
        "status": "In Transit",
        "carrier": "TCS Express",
        "eta": "Tomorrow by 5:00 PM",
        "item": "Wireless Mechanical Keyboard",
        "total": "$89.00",
    },
    "1099": {
        "status": "Delivered",
        "carrier": "DHL",
        "eta": "Delivered on Dec 19",
        "item": "USB-C Docking Station",
        "total": "$54.00",
    },
    "2005": {
        "status": "Processing",
        "carrier": "Pending Pickup",
        "eta": "Ships within 24 hours",
        "item": "Noise-Cancelling Headphones",
        "total": "$129.00",
    },
}

POLICIES = {
    "refund": "Full refunds are available within 30 days of delivery for unused items in original packaging. Refunds process in 3-5 business days.",
    "damaged": "Damaged or defective items qualify for a free instant replacement or 100% refund with a photo of the issue.",
    "late": "If an order is delayed more than 5 business days past its ETA, we waive shipping fees or issue a full refund.",
    "cancel": "Orders in 'Processing' status can be cancelled immediately for a full refund before carrier pickup.",
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up live shipping status, carrier, item, and ETA for a customer order ID (e.g. '1042')."""
    clean_id = order_id.strip().lstrip("#")
    order = ORDERS.get(clean_id)
    if not order:
        return f"Order #{clean_id} was not found. Please verify the 4-digit order ID."
    return (
        f"Order #{clean_id}: {order['item']} ({order['total']}) — "
        f"Status: {order['status']} via {order['carrier']}. ETA: {order['eta']}."
    )


@tool
def search_refund_policy(topic: str) -> str:
    """Search SupportAgent's refund and return policy by topic: refund, damaged, late, or cancel."""
    q = topic.lower().strip()
    for key, text in POLICIES.items():
        if key in q:
            return f"Policy ({key}): {text}"
    return f"Policy (general): {POLICIES['refund']}"


TOOLS = [lookup_order, search_refund_policy]
