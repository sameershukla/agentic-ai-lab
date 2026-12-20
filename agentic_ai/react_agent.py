"""
react_agent.py: the raw-SDK ReAct agent printed in Chapter 27.

Same three store tools as 00_minimal_agent.py. Each loop iteration is one
Thought -> Action -> Observation cycle: Claude's text is the thought, a tool_use
block is the action, and the tool_result we send back is the observation.
Failed calls (bad arguments, unknown tool, timeout) come back with is_error set.
04_tool_calling_react_agent.py builds the same pattern with LangGraph.

Differences from the printed listing: the model comes from CLAUDE_MODEL in .env
(default claude-sonnet-5-5), and the example runs sit under __main__.

Run:  python agentic_ai/react_agent.py   (needs ANTHROPIC_API_KEY in .env)
"""
import os
from datetime import datetime

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

client = anthropic.Anthropic()

POLICIES = {"return":   "Items can be returned within 30 days of receipt, unused and in original packaging.",
            "shipping": "Free shipping on orders over $50. Standard shipping is 5-7 days for $4.99.",
            "damaged":  "Report within 48 hours with a photo. Replacements ship within 3 days.",
            "cancel":   "Orders can be cancelled within one hour of being placed."}
ALIASES = {"broken": "damaged", "refund": "return", "delivery": "shipping"}

def search_knowledge_base(query: str) -> str:
    """Keyword lookup with a small alias table (Chapter 26 explains its limits)."""
    q = query.lower()
    for word, topic in ALIASES.items():
        if word in q:
            q += " " + topic
    for topic, text in POLICIES.items():
        if topic in q:
            return text
    return "No relevant policy found."

def calculate_total(quantity: int, unit_price_cents: int) -> int:
    """Order total in cents; rejects out-of-range input."""
    if not 1 <= quantity <= 1000:
        raise ValueError("quantity must be between 1 and 1000")
    if not 0 <= unit_price_cents <= 1_000_000:
        raise ValueError("unit_price_cents must be between 0 and 1,000,000")
    return quantity * unit_price_cents

def get_current_time() -> str:
    """Current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")

TOOL_FUNCTIONS   = {"search_knowledge_base": search_knowledge_base,
                    "calculate_total": calculate_total, "get_current_time": get_current_time}
TOOL_DEFINITIONS = [
    {"name": "search_knowledge_base",
     "description": "Search store policies for return, refund, shipping, damage and cancellation.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "calculate_total",
     "description": "Order total in cents. Always use for prices. 4 items at $15 -> quantity=4, unit_price_cents=1500.",
     "input_schema": {"type": "object",
                      "properties": {"quantity": {"type": "integer"}, "unit_price_cents": {"type": "integer"}},
                      "required": ["quantity", "unit_price_cents"]}},
    {"name": "get_current_time",
     "description": "Get current date and time.",
     "input_schema": {"type": "object", "properties": {}}},
]

# Thoughts are written as text; actions go through native tool calls, so the
# model never writes an "Observation" itself (that invites invented results).
REACT_SYSTEM = """
You are a helpful store assistant.

Use this format in your text:

Thought: Decide what information is needed.
(To act, call one of the provided tools. Never write an Action or an Observation yourself: tool results come back to you as tool_result messages.)
Thought: Reflect on the tool result before the next step.
Final Answer: Give the final answer to the customer.

Rules:
- Use tools only when needed. If a tool reports an error, correct the arguments or say the information is unavailable; never guess.
- Always write a Thought before calling a tool.
- Keep the final answer clear, short and concise.
"""

def run_tool(block) -> dict:
    fn = TOOL_FUNCTIONS.get(block.name)
    try:
        if fn is None:
            raise ValueError(f"unknown tool {block.name}")
        content, is_error = str(fn(**block.input)), False
    except (TypeError, ValueError) as e:          # invalid arguments: the model can correct them
        content, is_error = f"Error: {e}", True
    except TimeoutError:                          # a slow backend: report it, never guess
        content, is_error = "Error: the tool timed out; this information is unavailable.", True
    print(f"Action: {block.name}({block.input})\nObservation: {content}")
    return {"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error}

def run_react_agent(task: str, max_steps: int = 10) -> str:
    messages = [{"role": "user", "content": task}]
    for _ in range(max_steps):                    # safety limit: prevents endless loops
        response = client.messages.create(
            model=MODEL, max_tokens=1000,
            system=REACT_SYSTEM, tools=TOOL_DEFINITIONS, messages=messages)
        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "end_turn":
            return text
        if response.stop_reason == "refusal":
            return "Sorry, I can't help with that request."
        if response.stop_reason == "max_tokens":
            raise RuntimeError("reply cut off at max_tokens")
        if response.stop_reason != "tool_use":
            raise RuntimeError(f"unexpected stop_reason: {response.stop_reason}")
        if text.strip():
            print(f"\n{text.strip()}")  # the Thought
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user",
                         "content": [run_tool(b) for b in response.content if b.type == "tool_use"]})
    raise RuntimeError(f"no final answer after {max_steps} steps")


if __name__ == "__main__":
    run_react_agent("I want to buy 4 items at $15 each. Will I get free shipping? And if my order arrives damaged, what should I do?")
    run_react_agent("What time is it and can I still cancel an order I placed 2 hours ago?")
