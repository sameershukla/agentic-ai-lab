"""
00_minimal_agent.py: the minimal agent printed in Chapter 26, no framework.

Three narrow tools and a bounded loop:
  - TOOL_FUNCTIONS    -> the dispatcher: tool name -> Python function
  - TOOL_DEFINITIONS  -> the JSON schemas sent to Claude so it knows what exists
  - run_tool          -> runs one call; bad arguments become an is_error result
  - run_agent         -> one branch per stop_reason, capped at MAX_STEPS

Differences from the printed listing: the model comes from CLAUDE_MODEL in .env
(default claude-sonnet-5-5), and the example runs sit under __main__.
Files 01-05 in this folder rebuild the same ideas with LangGraph (Chapter 28).

Run:  python agentic_ai/00_minimal_agent.py   (needs ANTHROPIC_API_KEY in .env)
"""
import os
from datetime import datetime

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

client = anthropic.Anthropic()

POLICIES = {
    "return":   "Return within 30 days of purchase, unused.",
    "shipping": "Free shipping on orders over $50; delivery in 5-7 days.",
    "damaged":  "Report within 48 hours; a replacement ships within 3 days.",
}
ALIASES = {"broken": "damaged", "cracked": "damaged", "refund": "return", "delivery": "shipping"}

def search_knowledge_base(query: str) -> str:
    """Keyword lookup over the store's policies (see the note after the listing)."""
    q = query.lower()
    for word, topic in ALIASES.items():
        if word in q:
            q += " " + topic
    for topic, text in POLICIES.items():
        if topic in q:
            return text
    return "No relevant policy found."

def calculate_total(quantity: int, unit_price_cents: int) -> int:
    """Order total in cents. A narrow tool: it does one calculation and checks its input."""
    if not 1 <= quantity <= 1000:
        raise ValueError("quantity must be between 1 and 1000")
    if not 0 <= unit_price_cents <= 1_000_000:
        raise ValueError("unit_price_cents must be between 0 and 1,000,000")
    return quantity * unit_price_cents

def get_current_time() -> str:
    """Current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")

TOOL_FUNCTIONS = {
    "search_knowledge_base": search_knowledge_base,
    "calculate_total":       calculate_total,
    "get_current_time":      get_current_time,
}

TOOL_DEFINITIONS = [
    {"name": "search_knowledge_base",
     "description": "Search the store's policies. Use for return, refund, shipping and damage questions.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "calculate_total",
     "description": "Order total in cents. Example: 3 items at $24.99 -> quantity=3, unit_price_cents=2499.",
     "input_schema": {"type": "object",
                      "properties": {"quantity": {"type": "integer"},
                                     "unit_price_cents": {"type": "integer"}},
                      "required": ["quantity", "unit_price_cents"]}},
    {"name": "get_current_time",
     "description": "Get the current date and time.",
     "input_schema": {"type": "object", "properties": {}}},
]

class AgentError(RuntimeError):
    """The loop ended without a usable answer."""

def run_tool(block) -> dict:
    """Run one tool call. Bad input becomes an error result the model can read and correct."""
    fn = TOOL_FUNCTIONS.get(block.name)
    try:
        if fn is None:
            raise ValueError(f"unknown tool {block.name}")
        content, is_error = str(fn(**block.input)), False
    except (TypeError, ValueError) as e:        # missing, extra or out-of-range arguments
        content, is_error = f"Error: {e}", True
    print(f"  Tool: {block.name}({block.input}) -> {content}")
    return {"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error}

MAX_STEPS = 10  # safety cap: a confused model can request tools forever

def run_agent(user_task: str) -> str:
    messages = [{"role": "user", "content": user_task}]
    print(f"\nTask: {user_task}")
    for _ in range(MAX_STEPS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1000,
            system="You are a helpful store assistant. Use tools to answer accurately.",
            tools=TOOL_DEFINITIONS,
            messages=messages
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "end_turn":       # finished: return the answer
            print(f"Answer: {text}")
            return text
        if response.stop_reason == "refusal":        # declined: say so, do not retry
            return "Sorry, I can't help with that request."
        if response.stop_reason == "max_tokens":     # cut off: never return half an answer
            raise AgentError("reply cut off at max_tokens; raise the limit or shorten the task")
        if response.stop_reason != "tool_use":       # anything else is unexpected here
            raise AgentError(f"unexpected stop_reason: {response.stop_reason}")
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user",
                         "content": [run_tool(b) for b in response.content if b.type == "tool_use"]})
    raise AgentError(f"no final answer after {MAX_STEPS} steps")


if __name__ == "__main__":
    run_agent("My package came broken. What do I do? What time is it now?")
    run_agent("If I purchase 3 items at $24.99 each, do I get free shipping?")
