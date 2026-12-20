"""
Offline regression tests for agent control flow.

Each test swaps the Claude client for a tiny fake, so nothing touches the
network, no API key is needed, and no tokens are billed. They pin down
behavior the book depends on: agents handle every stop_reason (a cut-off
reply raises, never returns half an answer), loops are capped, and multi-agent requests never end on an assistant turn.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def fake_api_key(monkeypatch):
    # Client constructors want a key; the fakes below make sure it is never used.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")


def load(relative_path: str):
    """Import a script by path (the numbered file names aren't valid module names)."""
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Raw-SDK agents (Chapters 26-27) ─────────────────────────────────────────

def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(name, block_id="toolu_1", tool_input=None):
    return SimpleNamespace(type="tool_use", name=name, id=block_id, input=tool_input or {})


def fake_client(responses):
    """A client whose messages.create returns the given responses in order (last one repeats)."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return responses[min(len(calls), len(responses)) - 1]

    return SimpleNamespace(messages=SimpleNamespace(create=create)), calls


@pytest.mark.parametrize("script, run", [
    ("agentic_ai/00_minimal_agent.py", "run_agent"),
    ("agentic_ai/react_agent.py", "run_react_agent"),
])
def test_agent_never_returns_a_cut_off_reply(script, run):
    module = load(script)
    module.client, calls = fake_client([
        SimpleNamespace(stop_reason="max_tokens", content=[text_block("partial answer")]),
    ])
    with pytest.raises(RuntimeError, match="max_tokens"):   # AgentError subclasses RuntimeError
        getattr(module, run)("What time is it?")
    assert len(calls) == 1, "the loop must not send another request after max_tokens"


def test_minimal_agent_returns_a_refusal_message():
    module = load("agentic_ai/00_minimal_agent.py")
    module.client, calls = fake_client([SimpleNamespace(stop_reason="refusal", content=[])])
    answer = module.run_agent("something it declines")
    assert len(calls) == 1 and answer


def test_minimal_agent_is_capped():
    module = load("agentic_ai/00_minimal_agent.py")
    module.client, calls = fake_client([
        SimpleNamespace(stop_reason="tool_use", content=[tool_block("get_current_time")]),
    ])
    with pytest.raises(module.AgentError, match="no final answer"):
        module.run_agent("loop forever")
    assert len(calls) == module.MAX_STEPS


def test_minimal_agent_pairs_tool_results():
    module = load("agentic_ai/00_minimal_agent.py")
    module.client, calls = fake_client([
        SimpleNamespace(stop_reason="tool_use", content=[
            tool_block("calculate_total", "toolu_9", {"quantity": 3, "unit_price_cents": 2499})]),
        SimpleNamespace(stop_reason="end_turn", content=[text_block("$74.97, so no free shipping.")]),
    ])
    module.run_agent("3 items at $24.99?")
    second_request = calls[1]["messages"]
    assert second_request[-1]["role"] == "user"
    result = second_request[-1]["content"][0]
    assert result["tool_use_id"] == "toolu_9"
    assert result["content"] == "7497" and result["is_error"] is False


# ── Multi-agent supervisor (Chapter 31) ─────────────────────────────────────

class RecordingLLM:
    """Stands in for ChatAnthropic: records each request and returns a fixed reply."""

    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.requests.append(messages)
        return self.reply


def test_supervisor_and_workers_never_end_on_an_assistant_turn():
    from langchain_core.messages import AIMessage, HumanMessage

    module = load("agentic_ai/07_supervisor_multi_agent.py")

    # A worker's report must come back as a user turn...
    module.base_llm = RecordingLLM(AIMessage(content="Flight AI-205 booked."))
    worker = module.make_worker("flight_agent", "You book flights.", module.FLIGHT_TOOLS)
    state = {"messages": [HumanMessage(content="Book a flight")], "next_agent": ""}
    report = worker(state)["messages"][0]
    assert isinstance(report, HumanMessage)
    assert report.content.startswith("[flight_agent report]")

    # ...so the supervisor's next request ends on a user turn, not a prefill.
    supervisor = RecordingLLM(module.SupervisorDecision(next="FINISH", reason="done"))
    module.supervisor_llm = supervisor
    module.supervisor_node({"messages": state["messages"] + [report], "next_agent": ""})
    assert not isinstance(supervisor.requests[-1][-1], AIMessage)


# ── Reflection (Chapter 32) and routing (Chapter 28) ────────────────────────

@pytest.mark.parametrize("critique, expected", [
    ("APPROVED", True),
    ("  approved.\n", True),
    ("NOT APPROVED: the answer lacks a root cause.", False),
    ("Mostly fine, but add the exit code. Otherwise APPROVED", False),
])
def test_reflection_approval_is_an_exact_match(critique, expected):
    module = load("agentic_ai/09_reflection_agent.py")
    assert module.is_approved(critique) is expected


@pytest.mark.parametrize("script", ["agentic_ai/02_two_node_workflow.py", "agentic_ai/03_conditional_routing.py"])
@pytest.mark.parametrize("text, expected", [
    ("Hi there!", "greeting"),
    ("hello", "greeting"),
    ("What is this?", "question"),      # "this" contains "hi"
    ("Which shard is hot?", "question"),  # "which" contains "hi"
])
def test_greeting_classifier_matches_whole_words(script, text, expected):
    module = load(script)
    assert module.classifier_node({"user_input": text})["message_type"] == expected


# ── Human approval (Chapter 30) ─────────────────────────────────────────────

def test_read_only_tool_runs_without_review_and_gets_a_result():
    """A read-only call skips review, so its tool_use must still get a tool_result."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    module = load("agentic_ai/06_human_approval_agent.py")
    replies = iter([
        AIMessage(content="", tool_calls=[{"name": "check_weather", "args": {"city": "Tokyo"}, "id": "toolu_w"}]),
        AIMessage(content="22°C and partly cloudy."),
    ])
    module.llm = SimpleNamespace(invoke=lambda messages: next(replies))
    config = {"configurable": {"thread_id": "test-read-only"}}
    final = module.graph.invoke({"messages": [HumanMessage(content="Weather in Tokyo?")],
                                 "pending_tool_calls": []}, config)
    results = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["toolu_w"]
    assert "Tokyo" in results[0].content
    assert final["messages"][-1].content == "22°C and partly cloudy."
