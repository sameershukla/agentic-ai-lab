# advance-rag: Advanced Retrieval (Part 3, Chapters 14–19 and 33)

Techniques that fix the specific failures of basic RAG:
- keyword blindness (hybrid search);
- imprecise ranking (re-ranking);
- vague queries (query transformation);
- not knowing whether retrieval works (evaluation);
- retrieving when it shouldn't (agentic RAG).

**Prerequisites:**
- The setup from the [root README](../README.md).
- The embedding demos download `all-MiniLM-L6-v2` (and the cross-encoder for re-ranking) on first run.

**Run any file from the repository root:** `python advance-rag/<folder>/<file>.py`

| Folder / file | Chapter | What it shows | Key needed |
|---|---|---|---|
| `hybrid_search/02_rrf_demo.py` | 14 | Reciprocal Rank Fusion on two ranked lists, by hand | no |
| `hybrid_search/01_hybrid_search.py` | 14 | Semantic (Chroma) + keyword search with the **same** metadata filter, fused with RRF | no |
| `reranking/01_reranking.py` | 15 | Bi-encoder retrieval, then cross-encoder re-scoring of each (query, document) pair | no |
| `query_transformation/00_…overview.py` | 16 | Rule-based rewrite, expansion and multi-query, to see the shapes | no |
| `query_transformation/01_query_expansion_demo.py` | 16 | Synonym expansion | no |
| `query_transformation/02_multi_query_demo.py` | 16 | Claude writes query variants; results are merged and de-duplicated | yes |
| `query_transformation/03_hyde_demo.py` | 16 | HyDE: embed a hypothetical answer instead of the question, compared with plain retrieval | yes |
| `contextual_retrieval/01_contextual_retrieval.py` | 17 | Claude writes a one-sentence context for each chunk; contextual chunks outrank raw ones (0.55 vs 0.22 offline) | yes, or `--offline` for canned contexts |
| `ragas/01_ragas_demo.py` | 18 | Toy versions of the four RAGAS metrics, to build intuition offline | no |
| `ragas/02_ragas_evaluation.py` | 18 | A real RAGAS run with a Claude judge | yes (about 25–55 calls) |
| `agentic_rag/01_agentic_tool_calling_rag.py` | 19 | Retrieval as a tool Claude decides whether to call | yes |
| `agentic_rag/02_query_rewriting_agent.py` | 19 | Rewriting vague questions into search queries | yes |
| `agentic_rag/03_grade_relevance.py` | 19 | Structured relevance grading | yes |
| `agentic_rag/04_agentic_rag_full.py` | 19, 33 | Route → rewrite → retrieve → grade, with at most 2 attempts and an honest "not found" | yes (about 20 calls) |

## Expected behaviour

- **`02_rrf_demo.py`.** "Fluent Python" ranks first: it is near the top of both lists.
- **`01_hybrid_search.py`.** The high-severity "heap space" incident comes first with RRF 0.0325, the same number as the book's worked example. The other incident comes second with 0.0164, because it appears in only one list.
- **`01_reranking.py`.** The bi-encoder already ranks "To fix GlueException 0042…" first (0.74 against 0.70 for the description of the error). The cross-encoder keeps it first but separates it clearly (about 7.4 against 3.3), and pushes off-topic documents far below zero. Experiment 2 below builds a case where the two disagree.
- **`04_agentic_rag_full.py`.**
  - "What is Python?" is answered directly, with no retrieval.
  - The Glue, Snowflake and Airflow questions retrieve.
  - The Kafka question ends with "could not find relevant information".

## Common issues

- **The first run is slow.** Models are downloading; later runs use the cache.
- **The RAGAS run takes a few minutes**, makes many small calls, and may hit rate limits (HTTP 429). Rerun after a short wait.
- **Structured outputs.** The graders use `with_structured_output(..., method="json_schema")`. That is Claude's native structured output, so the grade always parses.

## Suggested experiments

1. **`02_rrf_demo.py`.** Try `k=1` and `k=1000`. Which documents move, and why does Chapter 14 settle on 60?
2. **`01_reranking.py`.** Add a misleading document that repeats "GlueException 0042" without a fix. Does the bi-encoder or the cross-encoder fall for it?
3. **`03_hyde_demo.py`.** Ask about a topic that is *not* in the documents. HyDE still retrieves something; what would stop it from hallucinating?
4. **`04_agentic_rag_full.py`.** Set `MAX_RETRIES = 1`, and ask a vaguely worded Glue question. Is the first rewrite enough?
