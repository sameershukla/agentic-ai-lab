"""
Supervisor Multi-Agent — LangGraph
=====================================
Book companion: "From Tokens to Agents" — Part 5 (Multi-Agent Systems)

Pattern: A Supervisor LLM reads the user's request and delegates sub-tasks
to specialised Worker agents.  Workers report back; the Supervisor decides
whether to call another worker or compose the final answer.

Agents in this example (travel planning domain):
  ┌─────────────────────────────────────────────┐
  │              SUPERVISOR                     │
  │  "Which agent should handle this next?"     │
  └──────┬──────────────┬───────────────┬───────┘
         │              │               │
    [flight_agent] [hotel_agent] [weather_agent]
    searches &     finds hotels   checks weather
    books flights  and prices     for destination

Flow:
    User query
        ↓
    [supervisor] ── picks worker ──► [worker]
        ▲                                 │
        └──── worker result sent back ────┘
        ↓ (when supervisor says FINISH)
       END
"""

import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
CHEAP_MODEL = os.getenv("CLAUDE_CHEAP_MODEL", "claude-haiku-5-5")


# ── 1. State ─────────────────────────────────────────────────────────────────
#  Shared across every node in the graph.

class MultiAgentState(TypedDict):
    messages:   Annotated[list, add_messages]  # full conversation history
    next_agent: str                            # supervisor's routing decision


# ── 2. Tools  (one focused toolset per worker) ───────────────────────────────

@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Search available flights between two cities."""
    return (
        f"Flights found for {origin}→{destination} on {date}:\n"
        f"  • AI-101  08:00  $320  (non-stop)\n"
        f"  • AI-205  14:30  $275  (1 stop, +3h)"
    )

@tool
def book_flight(flight_id: str) -> str:
    """Book a specific flight by its ID."""
    return f"Flight {flight_id} booked successfully. PNR: {abs(hash(flight_id)) % 99999:05d}"

@tool
def search_hotels(city: str, check_in: str, check_out: str) -> str:
    """Search hotels in a city for given dates."""
    return (
        f"Hotels in {city} ({check_in} → {check_out}):\n"
        f"  • Grand Plaza    ★★★★   $180/night  (city centre)\n"
        f"  • Harbour Inn    ★★★    $110/night  (2km from centre)"
    )

@tool
def book_hotel(hotel_name: str, city: str) -> str:
    """Book a hotel by name."""
    return f"{hotel_name} in {city} confirmed. Booking ref: HTL-{abs(hash(hotel_name)) % 9999:04d}"

@tool
def get_weather(city: str, date: str) -> str:
    """Get the weather forecast for a city on a specific date."""
    return f"{city} on {date}: 24°C, light breeze, no rain expected — great travel weather!"


# ── 3. Structured output: how the supervisor signals routing ─────────────────

WORKERS = ["flight_agent", "hotel_agent", "weather_agent"]

class SupervisorDecision(BaseModel):
    """Supervisor's routing decision at each step."""
    next: Literal["flight_agent", "hotel_agent", "weather_agent", "FINISH"]
    reason: str   # short explanation — useful for tracing / book demos


# ── 4. LLMs ──────────────────────────────────────────────────────────────────

base_llm = ChatAnthropic(model=CHEAP_MODEL)

# Supervisor uses structured output so we can reliably extract .next.
# method="json_schema" uses Claude's native structured outputs: the reply is
# guaranteed to match the schema, even on models that can't force a tool call.
supervisor_llm = base_llm.with_structured_output(SupervisorDecision, method="json_schema")

# Each worker gets only its own tools (principle of least privilege).
# The worker factory below binds them to the LLM.
FLIGHT_TOOLS  = [search_flights, book_flight]
HOTEL_TOOLS   = [search_hotels,  book_hotel]
WEATHER_TOOLS = [get_weather]


# ── 5. Supervisor node ───────────────────────────────────────────────────────

SUPERVISOR_SYSTEM = """You are a travel planning coordinator managing a team of specialist agents.

Your team:
  - flight_agent  : searches and books flights
  - hotel_agent   : searches and books hotels
  - weather_agent : retrieves weather forecasts

Worker results appear in the conversation as messages that start with
"[<agent_name> report]".

Given the conversation so far, decide:
  1. Which agent should act next (if any work remains), OR
  2. "FINISH" if all requested tasks are complete and you can summarise.

Always delegate before finishing. Only say FINISH when every sub-task is done."""

def supervisor_node(state: MultiAgentState) -> dict:
    """
    The supervisor reads the full conversation and decides what happens next.
    It uses structured output so the routing is always machine-readable.
    """
    messages = [SystemMessage(content=SUPERVISOR_SYSTEM)] + state["messages"]
    decision: SupervisorDecision = supervisor_llm.invoke(messages)

    print(f"\n[Supervisor] → {decision.next}  |  reason: {decision.reason}")

    return {"next_agent": decision.next}


# ── 6. Worker node factory ───────────────────────────────────────────────────

def make_worker(name: str, system_prompt: str, tools: list) -> callable:
    """
    Returns a node function for a worker agent.
    Each worker: reads the conversation, acts with its tools, reports back.
    """
    llm_with_tools = base_llm.bind_tools(tools)
    tools_by_name  = {t.name: t for t in tools}

    def worker_node(state: MultiAgentState) -> dict:
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = llm_with_tools.invoke(messages)

        # Tool-use loop: execute every requested tool, feed results back,
        # and let the LLM continue until it answers in plain text.
        while isinstance(response, AIMessage) and response.tool_calls:
            tool_messages = [
                ToolMessage(
                    content=str(tools_by_name[tc["name"]].invoke(tc["args"])),
                    tool_call_id=tc["id"],
                )
                for tc in response.tool_calls
            ]
            messages = messages + [response] + tool_messages
            response = llm_with_tools.invoke(messages)

        final_content = response.text
        # Hand the report back as a *user* turn, tagged with the worker's name.
        # If it were an AIMessage, the next supervisor or worker call would end
        # on an assistant turn (a "prefill"), which current Claude models reject
        # with HTTP 400. Ending every request on a user turn keeps the graph valid.
        tagged = HumanMessage(content=f"[{name} report]: {final_content}")
        print(f"\n[{name}]: {final_content[:120]}{'…' if len(final_content) > 120 else ''}")
        return {"messages": [tagged]}

    worker_node.__name__ = name
    return worker_node


# Build the three workers
flight_agent = make_worker(
    "flight_agent",
    "You are a flight specialist. Search and book flights as requested. "
    "Always confirm the booking reference when done.",
    FLIGHT_TOOLS
)

hotel_agent = make_worker(
    "hotel_agent",
    "You are a hotel specialist. Search and book hotels as requested. "
    "Always confirm the booking reference when done.",
    HOTEL_TOOLS
)

weather_agent = make_worker(
    "weather_agent",
    "You are a weather specialist. Retrieve and report weather forecasts clearly.",
    WEATHER_TOOLS
)


# ── 7. Graph ──────────────────────────────────────────────────────────────────

def route_from_supervisor(state: MultiAgentState) -> str:
    """Map the supervisor's decision string to the next graph node."""
    return state["next_agent"]   # "flight_agent" | "hotel_agent" | "weather_agent" | "FINISH"


builder = StateGraph(MultiAgentState)

# Add all nodes
builder.add_node("supervisor",    supervisor_node)
builder.add_node("flight_agent",  flight_agent)
builder.add_node("hotel_agent",   hotel_agent)
builder.add_node("weather_agent", weather_agent)

# Entry point → supervisor always goes first
builder.add_edge(START, "supervisor")

# Supervisor routes to a worker OR ends
builder.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    {
        "flight_agent":  "flight_agent",
        "hotel_agent":   "hotel_agent",
        "weather_agent": "weather_agent",
        "FINISH":        END,
    }
)

# Every worker reports back to the supervisor after acting
builder.add_edge("flight_agent",  "supervisor")
builder.add_edge("hotel_agent",   "supervisor")
builder.add_edge("weather_agent", "supervisor")

graph = builder.compile()

# Hard cap on graph steps (each supervisor or worker turn is one step). LangGraph 1.x
# defaults to 10,007 steps, so a supervisor that never answers FINISH could make
# thousands of paid calls. 25 steps is plenty for three workers.
MAX_STEPS = 25


# ── 8. Runner ─────────────────────────────────────────────────────────────────

def run(query: str) -> str:
    """Invoke the multi-agent graph and return the final supervisor summary."""
    print(f"\n{'═'*60}")
    print(f"User: {query}")
    print(f"{'═'*60}")

    try:
        final_state = graph.invoke(
            {"messages": [HumanMessage(content=query)], "next_agent": ""},
            config={"recursion_limit": MAX_STEPS},
        )
    except GraphRecursionError:
        print(f"\nStopped: the supervisor did not FINISH within {MAX_STEPS} steps.")
        return "Stopped: step limit reached."

    # The supervisor only routes; it never writes a summary. When it says FINISH,
    # the last message in state is the most recent worker's report.
    last_report = final_state["messages"][-1]
    answer = last_report.text if len(final_state["messages"]) > 1 else "No response."
    print(f"\n{'─'*60}")
    print(f"Last worker report:\n{answer}")
    return answer


# ── 9. Demo ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Requires flight_agent + hotel_agent + weather_agent
    run(
        "I need to fly from Mumbai to Paris on 2025-08-10, "
        "book a hotel for 5 nights, and check what the weather will be like."
    )
