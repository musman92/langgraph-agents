"""Part 1: the STATE of SupportAgent.

The state is the shared data that travels through the graph.
Every node reads the state and returns only the fields it wants to update.
"""
from typing import TypedDict


class SupportState(TypedDict, total=False):
    message: str    # input: what the customer wrote
    category: str   # set by the classify node: billing, technical, account, shipping, general
    response: str   # set by the respond node: the reply we send back
    mode: str       # "offline" (rule-based mock) or "llm" (real chat model)
