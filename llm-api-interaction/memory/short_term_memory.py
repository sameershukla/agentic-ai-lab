# Short-term memory — the messages list IS the memory
import os

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

messages = []
client = anthropic.Anthropic()

def chat(user_input: str) -> str:
    # Add user message to history
    messages.append({
        "role": "user",
        "content": user_input
    })

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=messages  # ← entire history sent every call
    )

    reply = "".join(b.text for b in response.content if b.type == "text")

    # Add assistant response to history
    messages.append({
        "role": "assistant",
        "content": reply
    })

    return reply


# The model remembers everything said in THIS session

for turn in [
    "My name is Sameer and I work on data pipelines.",
    "What is RAG? Two sentences.",
    "Give me an example relevant to my background.",
]:
    print(f"\nYou : {turn}")
    print(f"Bot : {chat(turn)}")

# ↑ Model knows "my background" = Sameer's context from turn 1
