# llm-api-interaction: Talking to the Claude API (Part 4, Chapters 20–23)

The raw Anthropic SDK, with no framework, so you see exactly what goes over the wire.

**Prerequisites:**
- The setup from the [root README](../README.md).
- `ANTHROPIC_API_KEY` in `.env`.

**Run any file from the repository root:** `python llm-api-interaction/<folder>/<file>.py`

| File | Chapter | What it shows |
|---|---|---|
| `basic/llm_interaction.py` | 20 | System prompt for rules, user message for retrieved context and the question, and a streamed answer |
| `prompt_template/sample_template.txt` | 21 | A reusable prompt skeleton: role, task, context, examples, format |
| `llm_tools/llm_tool_demo.py` | 22 | One complete tool round trip: Claude asks for `get_current_weather`, *you* run it, and the result goes back with the matching `tool_use_id` |
| `memory/short_term_memory.py` | 23 | The `messages` list **is** the memory: the whole history is resent on every call |
| `memory/long_term_memory.py` | 23 | Extract facts with structured outputs (`messages.parse`), save them, and inject them into the next session's system prompt |

## Expected behaviour

- **`llm_interaction.py`** streams a 2–4 sentence paracetamol answer with `[Doc 1]` citations.
- **`llm_tool_demo.py`** prints `Claude wants to call: get_current_weather({'city': 'London'})`, then a sentence about 18 °C and partly cloudy weather.
- **`short_term_memory.py`.** The third reply refers to data pipelines, which was mentioned only in turn 1.
- **`long_term_memory.py`** prints the extracted facts as JSON and writes `memory_sameer.json` (git-ignored) in the directory you ran it from. It then prints the system prompt for the next session.

## Common issues

- **Text extraction.** Responses can contain `thinking` blocks before the text, so these scripts join every block whose `type == "text"` rather than reading `content[0].text`. Do the same in your own code.
- **`memory_*.json` files appear in the repository root.** They are demo output and are git-ignored. Delete them freely.

## Suggested experiments

1. **`llm_interaction.py`.** Ask a question the guideline doesn't cover, such as ibuprofen. Does the fallback sentence appear?
2. **`llm_tool_demo.py`.** Ask about the weather in two cities in one message. How many `tool_use` blocks come back, and does the script handle them all? Compare it with `agentic_ai/00_minimal_agent.py`.
3. **`short_term_memory.py`.** Keep only the last two messages before each call. Which reply breaks first?
