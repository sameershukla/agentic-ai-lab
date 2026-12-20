# Long-term memory — extract, store, and inject

import json
import os
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

client = anthropic.Anthropic()


class UserFacts(BaseModel):
    """Schema for the facts we want to remember across sessions."""
    name: str | None = None
    preferences: list[str] = Field(default_factory=list)
    expertise_level: Literal["beginner", "intermediate", "expert"] | None = None
    topics_discussed: list[str] = Field(default_factory=list)
    decisions_made: list[str] = Field(default_factory=list)


def extract_facts(conversation: list) -> dict:
    prompt = f"""
    Extract key facts about the user from this conversation.

    Conversation:
    {json.dumps(conversation)}
    """

    # Structured outputs: the API guarantees the reply matches UserFacts,
    # so there is no JSON to parse by hand (and no code fences to strip).
    response = client.messages.parse(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
        output_format=UserFacts,
    )
    return response.parsed_output.model_dump()


def save_user_memory(user_id: str, facts: dict):
    # In production: write to DynamoDB, Postgres, Redis, etc.
    # user_id goes into a file name here, so it must come from your auth system,
    # never from user or model text (Chapter 39 explains why).
    with open(f"memory_{user_id}.json", "w") as f:
        json.dump(facts, f)


def load_user_memory(user_id: str) -> dict:
    try:
        with open(f"memory_{user_id}.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def build_system_with_memory(user_id: str) -> str:
    memory = load_user_memory(user_id)

    if not memory:
        return "You are a helpful AI assistant."

    return f"""
You are a helpful AI assistant.

What you know about this user:
- Name: {memory.get('name', 'Unknown')}
- Expertise: {memory.get('expertise_level', 'Unknown')}
- Preferences: {', '.join(memory.get('preferences', []))}
- Previously discussed: {', '.join(memory.get('topics_discussed', []))}

Use this context to personalise your responses.
"""


if __name__ == "__main__":
    # Turn 1 of a session: extract what we learned and persist it
    conversation = [
        {"role": "user", "content": "Hi, I'm Sameer. I build Spark pipelines on AWS Glue."},
        {"role": "assistant", "content": "Nice to meet you, Sameer! How can I help with Glue today?"},
        {"role": "user", "content": "Keep answers short. I'm senior; skip the basics."},
    ]
    facts = extract_facts(conversation)
    save_user_memory("sameer", facts)
    print("Extracted facts:", json.dumps(facts, indent=2))

    # A later session: inject the stored memory into the system prompt
    print("\nSystem prompt for next session:")
    print(build_system_with_memory("sameer"))
