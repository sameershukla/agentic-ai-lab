# rag: RAG Fundamentals (Part 2, Chapters 9–13) and LangChain (Part 4, Chapters 24–25)

Build retrieval-augmented generation from the ground up:
1. embed and search;
2. chunk well;
3. store with metadata;
4. split indexing from querying;
5. detect when the answer isn't grounded.

**Prerequisites:**
- The setup from the [root README](../README.md).
- Embedding demos download a sentence-transformers model on first run.

**Run any file from the repository root:** `python rag/<folder>/<file>.py`

| Folder / file | Chapter | What it shows | Key needed |
|---|---|---|---|
| `semantic-search/01_semantic_search.py` | 9 | Normalised embeddings + FAISS inner product = cosine similarity; a relevance threshold | no |
| `chunking/01_chunking_demo.py` | 10 | Three chunking failure modes on one paragraph | no |
| `chunking/02_recursive_char_text_splitter_demo.py` | 10 | `RecursiveCharacterTextSplitter`: separator hierarchy and overlap | no |
| `chunking/03_chunk_with_metadata.py` | 10 | Every chunk carries source, type, team, date and position | no |
| `vector/01_vector_db_demo.py` | 11 | Chroma with a metadata filter (`price < 30`) applied alongside similarity | no |
| `rag-pipeline/indexer.py` → `app.py` | 12 | **Phase A** (run once): embed and save the index. **Phase B** (every question): retrieve, augment, generate, with a fallback below the score threshold | indexer: no, app: yes |
| `enterprise-rag-system/01_enterprise_rag_system_demo.py` | 12 | Private runbooks, logs and catalog → grounded answers that name their sources | yes |
| `hallucination/01`–`05` | 13 | Ungrounded vs grounded answers for each hallucination type: fabrication, intrinsic, extrinsic, partial | yes |
| `hallucination/l1_manual_spot_check.py` | 13 | Level 1: print context next to the answer and flag unsupported sentences | yes |
| `hallucination/l2_spot_check.py` | 13 | Level 2: retrieval-score monitoring (below threshold = risk), single and batch | no |
| `hallucination/l3_llm_as_judge.py` | 13 | Level 3: a structured LLM judge returning PASS / PARTIAL / FAIL with claims listed | yes |
| `langchain-basics/basic/01`–`03` | 24 | Prompt → model, adding a parser, a reusable chain | yes |
| `langchain-basics/intermediate/04`–`06` | 24 | Structured output, grounded answers, tool calling | yes |
| `langchain-basics/advanced/07_memory_basic_chat.py` | 24 | Chat memory: store both sides of every turn | yes (interactive) |
| `langchain-basics/advanced/08_basic_rag_pipeline.py` | 25 | Split → embed → in-memory store → retriever → prompt → Claude | yes |

## Expected behaviour

**`01_semantic_search.py`:**
- "Glue job ran out of memory" finds the heap-exhaustion and worker-type documents, although they share no keywords with the query.
- The sourdough query falls below the threshold.
- The job-bookmarks document also clears 0.40 for the memory query. That is a reminder to tune thresholds on your own data.

**`rag-pipeline/app.py`:**
- Answers the broken-package and shipping questions from the policies.
- Says it doesn't have the information if nothing clears the threshold.

**`l3_llm_as_judge.py`:** expect PASS for the grounded case, FAIL or PARTIAL for the ungrounded case, and PARTIAL for the hand-written case. The judge is itself an LLM, so read its reasoning.

## Common issues

- **`Index not found … Run Phase A first`.** Run `python rag/rag-pipeline/indexer.py`, then `app.py`. The index files are git-ignored, so each reader builds their own.
- **The hallucination demos vary.** A model may *not* hallucinate on a given run. The point is the comparison, and the grounded version should always stay inside the context.
- **`07_memory_basic_chat.py` waits for input.** Type `exit` to quit.

## Suggested experiments

1. **`01_semantic_search.py`.** Raise `SIMILARITY_THRESHOLD` to 0.55. Which relevant result do you lose?
2. **`02_recursive_char_text_splitter_demo.py`.** Set `chunk_overlap=0` and look at the boundary between chunks 1 and 2.
3. **`rag-pipeline`.** Add a "price match" policy to `indexer.py`, rerun Phase A only, and ask about it in `app.py`.
4. **`l1_manual_spot_check.py`.** Change the threshold from 3 overlapping words to 5. How many grounded sentences are now flagged? That is the cost of a crude detector.
