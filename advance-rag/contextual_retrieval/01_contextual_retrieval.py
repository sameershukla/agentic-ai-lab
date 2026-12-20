"""
01_contextual_retrieval.py: contextual retrieval from Chapter 17.

Each chunk of a runbook is sent to Claude together with the whole runbook, and
Claude writes one or two sentences that situate the chunk. The sentences are
prepended to the chunk before it is embedded (contextual embeddings) and before
it goes into the keyword index (contextual BM25, Chapter 14).

The whole document sits in a cached system block, so after the first chunk it is
read from the prompt cache at a fraction of the input price. Documents shorter
than the model's minimum cacheable length (512 tokens on the 5.5 models) are
simply not cached; the code still works.

Run:
  python advance-rag/contextual_retrieval/01_contextual_retrieval.py            # needs ANTHROPIC_API_KEY
  python advance-rag/contextual_retrieval/01_contextual_retrieval.py --offline  # no key: uses pre-written contexts
"""
import os
import sys

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
CHEAP_MODEL = os.getenv("CLAUDE_CHEAP_MODEL", "claude-haiku-5-5")

RUNBOOK = """AWS Glue OOM recovery runbook (team: data-platform)

Symptoms: the Glue job fails with java.lang.OutOfMemoryError or the executor is
killed with exit code 137. Spark UI shows executor memory near its limit.

Step 1. Check whether one partition is much larger than the others (data skew).
Step 2. If the data is skewed, repartition on a better key before the join.
Step 3. Increase DPU from 4 to 8, or move from G.1X to G.2X workers.
Step 4. Avoid collect() and toPandas() on large DataFrames; write to S3 instead.
"""

# The chunks a recursive splitter would produce. Several of them never say
# "Glue" or "memory", which is exactly the problem contextual retrieval solves.
CHUNKS = [
    "Step 1. Check whether one partition is much larger than the others (data skew).",
    "Step 3. Increase DPU from 4 to 8, or move from G.1X to G.2X workers.",
    "Step 4. Avoid collect() and toPandas() on large DataFrames; write to S3 instead.",
    "Snowflake warehouse sizing: scale up for complex queries, scale out for concurrency.",
]

# What a model typically writes for each chunk; used with --offline.
OFFLINE_CONTEXTS = [
    "From the AWS Glue OOM recovery runbook: first diagnostic step for out-of-memory failures.",
    "From the AWS Glue OOM recovery runbook: giving executors more memory to fix out-of-memory errors.",
    "From the AWS Glue OOM recovery runbook: avoiding driver memory exhaustion.",
    "From the Snowflake performance guide: warehouse sizing, unrelated to Glue.",
]

CONTEXT_PROMPT = """<chunk>
{chunk}
</chunk>
Write 1-2 sentences that situate this chunk within the document above, to
improve search retrieval of the chunk. Answer with the sentences only."""


def contextualize(document: str, chunks: list[str]) -> list[str]:
    import anthropic

    client = anthropic.Anthropic()
    enriched = []
    for chunk in chunks:
        response = client.messages.create(
            model=CHEAP_MODEL,
            max_tokens=200,
            thinking={"type": "disabled"},  # a one-sentence label needs no thinking
            # The document is cached after the first chunk of this document.
            system=[{"type": "text", "text": f"<document>\n{document}\n</document>",
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": CONTEXT_PROMPT.format(chunk=chunk)}],
        )
        context = "".join(b.text for b in response.content if b.type == "text").strip()
        enriched.append(f"{context}\n{chunk}")
    return enriched


def rank(embedder, texts: list[str], query: str) -> list[tuple[float, int]]:
    vectors = embedder.encode(texts, normalize_embeddings=True)
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q
    return sorted(((float(s), i) for i, s in enumerate(scores)), reverse=True)


def main() -> None:
    if "--offline" in sys.argv:
        enriched = [f"{c}\n{chunk}" for c, chunk in zip(OFFLINE_CONTEXTS, CHUNKS)]
    else:
        enriched = contextualize(RUNBOOK, CHUNKS)

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    query = "How do I fix a Glue out of memory error?"
    print(f"Query: {query}\n")
    for label, texts in (("Raw chunks", CHUNKS), ("Contextual chunks", enriched)):
        print(label)
        for score, i in rank(embedder, texts, query):
            print(f"  {score:.2f}  {CHUNKS[i]}")
        print()
    print("The same enriched text should also go into your keyword (BM25) index: see Chapter 14.")


if __name__ == "__main__":
    main()
