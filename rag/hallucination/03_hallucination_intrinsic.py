import os

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
CHEAP_MODEL = os.getenv("CLAUDE_CHEAP_MODEL", "claude-haiku-5-5")

client = anthropic.Anthropic()
SEP = "=" * 65

def ask(system: str, user: str) -> str:
    r = client.messages.create(
        model=CHEAP_MODEL, max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user}]
    )
    return "".join(b.text for b in r.content if b.type == "text").strip()


print(f"\n{SEP}")
print("EXAMPLE 2 — INTRINSIC  (contradicts the provided context)")
print(SEP)

# The context is an internal platform note, so it is true by definition for this
# company even though stock Airflow 2.x defaults to SequentialExecutor. That gap
# is the point: a model that trusts its training data over the context will
# contradict the document it was given.
CONTEXT_2 = """
[Data Platform Team — Airflow 2.9 rollout notes]
On our platform, the default executor for Airflow 2.9 has been changed from
SequentialExecutor to LocalExecutor.
SequentialExecutor is now only allowed for local development and testing.
LocalExecutor supports parallel task execution using multiple processes.
"""

QUESTION_2 = "What is the default executor on our Airflow 2.9 platform?"

print("\nContext says: default executor = LocalExecutor")
print(f"Question: {QUESTION_2}\n")

# Intrinsic hallucination = the answer CONTRADICTS context the model was given.
# So the context is supplied in both calls; the difference is whether the
# prompt lets the model override it with (stale) training knowledge.
print("--- Context supplied, but prompt invites prior knowledge (intrinsic risk) ---")
print(ask(
    "You are an Airflow expert. Answer confidently from your own knowledge; "
    "the reference notes below may be out of date.",
    f"Reference notes:\n{CONTEXT_2}\n\nQuestion: {QUESTION_2}"
))
print(
    "\n  INTRINSIC: If the model answers 'SequentialExecutor' it directly"
    "\n   contradicts the provided context, which clearly states LocalExecutor."
)

print("\n--- With grounding ---")
print(ask(
    "Answer ONLY from the context below. Do not add outside knowledge.",
    f"Context:\n{CONTEXT_2}\n\nQuestion: {QUESTION_2}"
))
print("\n  Grounded: model correctly returns LocalExecutor as stated in the context.")
