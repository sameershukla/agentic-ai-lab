"""
Hand-rolled versions of the four core RAGAS metrics.

These use simple token overlap so you can see what each metric *measures*
without an LLM judge. Real RAGAS (see 02_rag_pipeline_test.py) uses an LLM
to extract and verify individual claims, which is far more robust.
"""

import re
from typing import List

# -----------------------------------
# Sample Data (Simulated RAG Output)
# -----------------------------------
query = "What is the maximum DPU limit for an AWS Glue job?"

generated_answer = "The maximum DPU limit for an AWS Glue job is 100."

retrieved_docs = [
    "AWS Glue allows a maximum of 100 DPUs per job.",
    "Glue pricing depends on DPU usage.",
    "AWS Lambda has concurrency limits."
]

ground_truth_answer = "The maximum DPU limit for an AWS Glue job is 100."


# -----------------------------------
# Helper: content-word tokens
# -----------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "of", "for", "to", "in", "on", "and",
    "or", "per", "what", "has", "with", "by", "it",
}


def tokens(text: str) -> set[str]:
    """Lowercase content words, with light stemming so 'dpus' matches 'dpu'."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w.rstrip("s") if len(w) > 3 else w for w in words if w not in STOPWORDS}


def overlap(a: str, b: str) -> float:
    """Fraction of a's content words that also appear in b."""
    ta = tokens(a)
    return len(ta & tokens(b)) / len(ta) if ta else 0.0


RELEVANT_THRESHOLD = 0.5   # a doc "supports" a statement if it covers >= 50% of its words


# -----------------------------------
# 1. Faithfulness
# -----------------------------------
def faithfulness(answer: str, context_docs: List[str]) -> float:
    """
    How much of the answer is supported by the retrieved context?
    (Real RAGAS: split the answer into claims, verify each one.)
    """
    return overlap(answer, " ".join(context_docs))


# -----------------------------------
# 2. Answer Relevance
# -----------------------------------
def answer_relevance(query: str, answer: str) -> float:
    """
    Does the answer address the query?
    """
    return overlap(query, answer)


# -----------------------------------
# 3. Context Precision
# -----------------------------------
def context_precision(retrieved_docs: List[str], ground_truth: str) -> float:
    """
    Fraction of retrieved docs that are actually relevant.
    """
    relevant = sum(overlap(ground_truth, doc) >= RELEVANT_THRESHOLD for doc in retrieved_docs)
    return relevant / len(retrieved_docs)


# -----------------------------------
# 4. Context Recall
# -----------------------------------
def context_recall(retrieved_docs: List[str], ground_truth: str) -> float:
    """
    Did we retrieve the information needed to produce the ground truth?
    """
    return overlap(ground_truth, " ".join(retrieved_docs))


# -----------------------------------
# Run Evaluation
# -----------------------------------
if __name__ == "__main__":
    f = faithfulness(generated_answer, retrieved_docs)
    r = answer_relevance(query, generated_answer)
    p = context_precision(retrieved_docs, ground_truth_answer)
    rc = context_recall(retrieved_docs, ground_truth_answer)

    print("\nRAG Evaluation Metrics:\n")
    print(f"Faithfulness       : {f:.2f}")
    print(f"Answer Relevance   : {r:.2f}")
    print(f"Context Precision  : {p:.2f}")
    print(f"Context Recall     : {rc:.2f}")
