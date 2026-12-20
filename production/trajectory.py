"""
Chapter 37: check the path an agent took, not only its final answer.

check_trajectory reads the tool calls from a LangGraph result's messages.
Run: python production/trajectory.py   (uses a hand-built message list; no API key)
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def check_trajectory(messages: list, expected_tools: list[str], max_tool_calls: int = 6) -> dict:
    calls = [c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    remaining = iter(calls)
    return {
        "tool_calls":     calls,
        "expected_order": all(tool in remaining for tool in expected_tools),  # in order, gaps allowed
        "within_budget":  len(calls) <= max_tool_calls,
        "repeated_calls": len(calls) - len(set(calls)),
    }


if __name__ == "__main__":
    # In the chapter this list comes from app.invoke(...)["messages"].
    messages = [
        HumanMessage(content="Why did jr_abc123 fail?"),
        AIMessage(content="", tool_calls=[{"name": "get_glue_job_status", "args": {"job_run_id": "jr_abc123"},
                                           "id": "t1"}]),
        ToolMessage(content="FAILED: OutOfMemoryError at 14:32", tool_call_id="t1"),
        AIMessage(content="", tool_calls=[{"name": "search_runbook", "args": {"query": "Glue OOM"}, "id": "t2"}]),
        ToolMessage(content="Increase DPUs or repartition the input.", tool_call_id="t2"),
        AIMessage(content="The job ran out of executor memory; increase DPUs."),
    ]
    print(check_trajectory(messages, ["get_glue_job_status", "search_runbook"]))
