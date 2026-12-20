# agentic_ai: Agents (Part 5, Chapters 26–33)

A numbered progression: first an agent loop in plain Python, then the same ideas in
LangGraph, then the production patterns built on top. Each file runs on its own.

**Prerequisites:**
- The setup from the [root README](../README.md).
- `ANTHROPIC_API_KEY` in `.env`. Files `01`–`03` need no key.

**Run any file from the repository root:**

```bash
python agentic_ai/00_minimal_agent.py
```

| File | Chapter | What it teaches | Key needed |
|---|---|---|---|
| `00_minimal_agent.py` | 26 | The whole agent loop in about 60 lines: tool registry, schemas, a loop that stops when Claude stops asking for tools, and a step cap | yes |
| `react_agent.py` | 27 | The raw-SDK ReAct agent printed in the chapter: thought, action, observation | yes |
| `04_tool_calling_react_agent.py` | 27–28 | The same ReAct loop as a LangGraph graph (`llm` node ↔ `ToolNode`) | yes |
| `01_minimal_langgraph_chatbot.py` | 28 | State, one node, `START → node → END` | no |
| `02_two_node_workflow.py` | 28 | Two nodes sharing state; nodes return only the keys they change | no |
| `03_conditional_routing.py` | 28 | A conditional edge: the router function picks the next node | no |
| `05_memory_with_message_history.py` | 28 | Checkpointer + `thread_id`: the graph remembers earlier turns | yes |
| `08_multi_tool_agent.py` | 29 | Several tools; Claude picks which to call and chains them | yes |
| `06_human_approval_agent.py` | 30 | `interrupt()` pauses before a side-effecting tool; `Command(resume=...)` continues | yes (interactive) |
| `07_supervisor_multi_agent.py` | 31 | A routing-only supervisor delegating to specialist workers, each with its own tools | yes |
| `09_reflection_agent.py` | 32 | Generate → critique → revise, stopping on `APPROVED` or after `MAX_ITERATIONS` | yes |

The RAG agent for Chapter 33 is in [`advance-rag/agentic_rag/04_agentic_rag_full.py`](../advance-rag/agentic_rag/04_agentic_rag_full.py).

## Expected behaviour

- **`00` and `react_agent.py`** print each tool call and its result, then the answer. For example, `calculate("3*24.99") -> 74.97`, followed by an answer about the $50 free-shipping threshold.
- **`06`** pauses at `Approve? (y/n)` for the flight booking. The weather question runs straight through, because read-only tools are not gated.
- **`07`**:
  - prints `[Supervisor] → flight_agent | reason: …` for each routing decision;
  - prints each worker's report, then `Last worker report:`;
  - stops with a message if the supervisor has not answered `FINISH` within 25 steps.
- **`09`** prints each draft and critique, then either `Critic approved the draft` or `Reached MAX_ITERATIONS`.

## Common issues

- **HTTP 400 mentioning a final assistant message, or prefill.** Current Claude models need every request to end on a user turn. `07` returns each worker's report as a user message for exactly this reason.
- **`06` seems to hang.** It is waiting for you to type `y` or `n`.
- **A LangGraph run stops with `GraphRecursionError`.** The step cap was hit. LangGraph's own default is 10,007 steps, so these examples set a much lower `recursion_limit` on purpose.

## Suggested experiments

1. **`00`.** Add a `check_order_status(order_id)` tool, then ask about an order. Watch Claude chain it with `search_knowledge_base`.
2. **`00`.** Set `MAX_STEPS = 1` and ask a two-tool question. What does the reader of your app see?
3. **`06`.** Add `cancel_booking` to `REQUIRES_APPROVAL`, and reject it. Read the rejection `ToolMessage` the model receives.
4. **`07`.** Remove `weather_agent` from the supervisor's `Literal` options and ask for weather. How does the supervisor cope?
5. **`09`.** Set `MAX_ITERATIONS = 4` and compare drafts 2 and 4 for length and hedging. That drift is the over-reflection failure mode from Chapter 32.
