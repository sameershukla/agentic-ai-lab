"""
Human-in-the-Loop Agent — LangGraph
=====================================
Book companion: "From Tokens to Agents" — Part 5, Chapter 30 (Human-in-the-Loop)

Pattern: The agent plans a tool call (e.g. book a flight), then PAUSES
and asks the human to approve or reject it before executing.

Key LangGraph concepts used:
  - StateGraph + TypedDict state
  - MemorySaver  → persists state across interrupt/resume
  - interrupt()  → suspends the graph mid-node for human input
  - Command(resume=answer) → resumes from the saved checkpoint, and interrupt()
                             returns `answer` inside the paused node

Flow:
    User Query
        ↓
    [agent] — LLM decides what tool to call
        ↓
    [human_review] — graph PAUSES here if the tool has side effects
        ↓  (approved)              (read-only tools skip straight to run_tool)
    [run_tool] — tool executes
        ↓
    [agent] — LLM composes final answer
        ↓
    END
"""

import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")


# ── 1. State ─────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation history
    pending_tool_calls: list[dict]            # tool calls approved and awaiting execution


# ── 2. Tools ─────────────────────────────────────────────────────────────────

@tool
def book_flight(origin: str, destination: str, date: str) -> str:
    """Book a flight ticket between two cities on a given date."""
    # In production this calls an airline API.
    return f" Flight booked: {origin} → {destination} on {date}. Ref: FL-{hash(destination) % 9999:04d}"


@tool
def check_weather(city: str) -> str:
    """Check current weather for a city."""
    # Stub — replace with a real weather API call.
    return f" {city}: 22°C, partly cloudy"


tools = [book_flight, check_weather]
tools_by_name = {t.name: t for t in tools}

# Only side-effecting tools need a human in the loop.
# Read-only tools (weather lookup) run straight through.
REQUIRES_APPROVAL = {"book_flight"}

# ── 3. LLM ───────────────────────────────────────────────────────────────────

llm = ChatAnthropic(model=MODEL).bind_tools(tools)


# ── 4. Nodes ─────────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> dict:
    """Call the LLM and let it decide the next action (tool or final answer)."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def human_review_node(state: AgentState) -> dict:
    """
    Pause here and surface the proposed tool call(s) to the human.
    `interrupt()` serialises state into the checkpointer and raises an
    exception that LangGraph catches — the graph stays suspended until
    the caller resumes it by passing a Command(resume=...).
    """
    last_message: AIMessage = state["messages"][-1]
    gated  = [tc for tc in last_message.tool_calls if tc["name"] in REQUIRES_APPROVAL]
    others = [tc for tc in last_message.tool_calls if tc["name"] not in REQUIRES_APPROVAL]

    # interrupt() pauses execution and returns whatever value the
    # human sends back when they resume (True = approved, False = rejected).
    approved = interrupt({
        "actions": [{"name": tc["name"], "args": tc["args"]} for tc in gated],
        "message": "Approve these actions? (y/n)",
    })

    if approved:
        return {"pending_tool_calls": gated + others}

    # Rejected: every tool_call still needs a matching ToolMessage, otherwise the
    # next model call is rejected by the API. Un-gated tools still run.
    rejections = [
        ToolMessage(content="Action rejected by user.", tool_call_id=tc["id"])
        for tc in gated
    ]
    return {"messages": rejections, "pending_tool_calls": others}


def run_tool_node(state: AgentState) -> dict:
    """Execute every approved / un-gated tool call and return the results."""
    # After review, the approved calls are in pending_tool_calls. A read-only call
    # comes straight from the agent, so take it from the agent's last message;
    # otherwise its tool_use would get no tool_result and the next call would fail.
    calls = state.get("pending_tool_calls") or state["messages"][-1].tool_calls
    tool_msgs = []
    for tool_call in calls:
        result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        tool_msgs.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": tool_msgs, "pending_tool_calls": []}


# ── 5. Routing ────────────────────────────────────────────────────────────────

def route_after_agent(state: AgentState) -> Literal["human_review", "run_tool", "__end__"]:
    """
    Tool call that needs approval → pause for review.
    Read-only tool call           → run it directly.
    Plain answer                  → finish.
    """
    last = state["messages"][-1]
    if not (isinstance(last, AIMessage) and last.tool_calls):
        return END
    if any(tc["name"] in REQUIRES_APPROVAL for tc in last.tool_calls):
        return "human_review"
    return "run_tool"


def route_after_review(state: AgentState) -> Literal["run_tool", "agent"]:
    """After human review: run whatever is still pending, else re-prompt the agent."""
    if state.get("pending_tool_calls"):
        return "run_tool"
    return "agent"          # LLM will now compose an apology / alternative


# ── 6. Graph ──────────────────────────────────────────────────────────────────

checkpointer = MemorySaver()  # in-memory; swap for SqliteSaver in production

builder = StateGraph(AgentState)

builder.add_node("agent",        agent_node)
builder.add_node("human_review", human_review_node)
builder.add_node("run_tool",     run_tool_node)

builder.add_edge(START,        "agent")
builder.add_conditional_edges("agent",        route_after_agent)
builder.add_conditional_edges("human_review", route_after_review)
builder.add_edge("run_tool",   "agent")   # after tools run, LLM composes final reply

graph = builder.compile(checkpointer=checkpointer)


# ── 7. Runner ─────────────────────────────────────────────────────────────────

def run(user_input: str, thread_id: str = "thread-1") -> None:
    """
    Drive the graph through a full interrupt → human approval → resume cycle.
    In a real app, the interrupt pause would be a UI prompt, Slack message,
    email approval, etc.  Here we simulate with a console input().
    """
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n{'─'*55}")
    print(f"User: {user_input}")
    print(f"{'─'*55}")

    # ── First run: graph runs until it hits interrupt() ────────────────────
    events = graph.stream(
        {"messages": [HumanMessage(content=user_input)], "pending_tool_calls": []},
        config,
        stream_mode="values"
    )

    interrupt_payload = None
    for event in events:
        last = event["messages"][-1]
        # Print intermediate AI thoughts (text before tool call)
        if isinstance(last, AIMessage) and last.text:
            print(f"\nAgent (thinking): {last.text}")

    # After streaming, check graph state — did it pause at an interrupt?
    state = graph.get_state(config)

    if state.next:  # graph is suspended — there's a pending interrupt
        # Extract the interrupt payload surfaced by human_review_node
        for task in state.tasks:
            if task.interrupts:
                interrupt_payload = task.interrupts[0].value
                break

    if interrupt_payload:
        # ── Human decision ─────────────────────────────────────────────────
        print("\n⚠  Approval required")
        for action in interrupt_payload["actions"]:
            print(f"   Action : {action['name']}")
            print(f"   Args   : {action['args']}")
        decision = input("   Approve? (y/n): ").strip().lower()
        approved = decision == "y"

        # ── Resume the graph with the human's decision ─────────────────────
        resume_events = graph.stream(
            Command(resume=approved),
            config,
            stream_mode="values"
        )
        for event in resume_events:
            pass   # consume stream to completion

    # ── Final answer ───────────────────────────────────────────────────────
    final_state = graph.get_state(config)
    final_msg   = final_state.values["messages"][-1]
    if isinstance(final_msg, AIMessage) and final_msg.text:
        print(f"\nAgent (final): {final_msg.text}")


# ── 8. Demo ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Scenario 1 — user approves the booking
    run("Book me a flight from New York to London on 2025-06-15", thread_id="demo-1")

    # Scenario 2 — user checks weather (no approval needed for read-only tool)
    run("What's the weather like in Tokyo right now?", thread_id="demo-2")
