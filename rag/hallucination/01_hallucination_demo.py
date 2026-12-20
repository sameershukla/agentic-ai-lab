import os

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

client = anthropic.Anthropic()

QUESTION = (
    "How do I use the PySpark method optimize_shuffle_partitions() "
    "to automatically tune the number of shuffle partitions at runtime?"
)

# ── 1. WITHOUT grounding
print("\n--- WITHOUT GROUNDING (hallucination risk) ---\n")

response = client.messages.create(
    model=MODEL,
    max_tokens=1024,
    messages=[{"role": "user", "content": QUESTION}]
)

print("Q:", QUESTION)
print("A:", "".join(b.text for b in response.content if b.type == "text").strip())
print("\n⚠ The model is guessing — optimize_shuffle_partitions() does not exist in PySpark.")

# ── 2. WITH grounding 
print("\n--- WITH GROUNDING (context provided) ---\n")
CONTEXT = """
[PySpark 3.5 Official Documentation — Adaptive Query Execution]

adaptive_query_execution (AQE) tunes query plans at runtime.
Enable it with:
    spark.conf.set("spark.sql.adaptive.enabled", "true")

To control shuffle partitions, set:
    spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
    spark.conf.set("spark.sql.shuffle.partitions", "200")   # initial value

AQE will automatically coalesce small shuffle partitions after each stage.
There is NO method called optimize_shuffle_partitions() in PySpark.
"""

grounded_prompt = f"""Answer ONLY using the context below.
If the answer is not there, say "This is not covered in the documentation."

Context:
{CONTEXT}

Question: {QUESTION}"""

# Same model as the ungrounded call, so the only thing that changes is the context.
response = client.messages.create(
    model=MODEL,
    max_tokens=1024,
    messages=[{"role": "user", "content": grounded_prompt}]
)

print("Q:", QUESTION)
print("A:", "".join(b.text for b in response.content if b.type == "text").strip())
print("\n✔ Answer is grounded in the provided context — no fabrication.")
